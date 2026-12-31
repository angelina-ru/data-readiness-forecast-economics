"""The model units of the study and the fit of one unit.

A unit is one combination of scheme, information stage, ablation arm, covariate context,
model, held-out year, seed and variant. Units are grouped in named blocks, each covering one
question of the design.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import pandas as pd

from . import config, folds, models, stages, store

# Every block runs in the context without the covariates that take one value per calendar
# year: when whole years are held out, such a covariate can only act as a label for the
# year. Unless a block says otherwise, each study year is held out in turn ("loyo").
BLOCKS = {
    # The information ladder, every model except SVR, allocation available.
    "primary": dict(stages=(1, 2), ablations=("with",),
                    models=("LR", "kNN", "DT", "RF", "LGBM", "XGB", "DNN")),
    # The allocation removed (without), and everything derived from it removed (strict),
    # for one bagged, one boosted and one neural model.
    "ablation": dict(stages=(2,), ablations=("without", "strict"),
                     models=("RF", "LGBM", "DNN")),
    "ablation_core": dict(stages=(1,), ablations=("without", "strict"),
                          models=("RF", "LGBM", "DNN")),
    # SVR, on the reduced training share its candidate declares.
    "svr_check": dict(stages=(1, 2), ablations=("with",), models=("SVR",)),
    # Training only on years before the held-out one. The last study year is left out: its
    # earlier years are all other years, so the leave-one-year-out unit is the same fit.
    "chronological": dict(scheme="expanding", years=config.YEARS[1:-1], stages=(1, 2),
                          ablations=("with", "without", "strict"),
                          models=("RF", "LGBM", "DNN")),
    # The target in kWh instead of its log, with a search of its own.
    "raw_target": dict(variant="raw_target", stages=(1,), ablations=("with",),
                       models=("RF", "LGBM", "DNN")),
    # The log target fitted on the absolute error, the measure of the evaluation, with a
    # search of its own. A control outside the default blocks.
    "absolute_error": dict(variant="absolute_error", stages=(1,),
                           ablations=("with", "without", "strict"), models=("LGBM",)),
    # Stage 1 with heating degree days, from the weather that occurred in the period.
    "degree_days": dict(variant="degree_days", stages=(1,),
                        ablations=("with", "without", "strict"),
                        models=("RF", "LGBM", "DNN")),
    # The same fits on the features over the whole settlement period, without the profile
    # share: what the choice of the period changes.
    "full_period": dict(variant="full_period", stages=(1, 2),
                        ablations=("with", "without", "strict"),
                        models=("RF", "LGBM", "DNN")),
    # Repeats at further seeds. A repeat takes the configuration chosen at the base seed.
    "repeat_strict": dict(stages=(1, 2), ablations=("strict",), models=("DNN", "LGBM", "RF")),
    "repeat_primary": dict(stages=(1, 2), ablations=("with",), models=("DNN", "LGBM", "RF")),
    "repeat_ablation": dict(stages=(1, 2), ablations=("without", "strict"),
                            models=("DNN", "LGBM", "RF")),
    "repeat_absolute_error": dict(variant="absolute_error", stages=(1,), ablations=("with",),
                                  models=("LGBM",)),
}
CONTEXT = "no_annual"
REPEAT_SEEDS = (18, 19)

# What runs unless asked otherwise. The main tables come from the first four blocks.
DEFAULT_BLOCKS = ("primary", "ablation", "ablation_core", "svr_check", "chronological",
                  "raw_target", "degree_days", "full_period")


def plan(blocks: list[str], model_names: list[str]) -> list[store.Unit]:
    """Every unit of the given blocks for the given models, without repeats."""
    units = []
    for block in blocks:
        spec = BLOCKS[block]
        seeds = REPEAT_SEEDS if block.startswith("repeat_") else (config.RANDOM_SEED,)
        names = [n for n in spec["models"] if n in model_names]
        for stage, ablation, name, seed, year in product(
                spec["stages"], spec["ablations"], names, seeds,
                spec.get("years", config.YEARS)):
            units.append(store.Unit(
                scheme=spec.get("scheme", "loyo"), stage=stage, ablation=ablation,
                model=name, fold=year, context=CONTEXT, seed=seed,
                variant=spec.get("variant", "main")))
    return list(dict.fromkeys(units))


def base_hyperparameters(unit: store.Unit) -> dict | None:
    """For a repeat, the configuration chosen at the base seed; None at the base seed."""
    if unit.seed == config.RANDOM_SEED:
        return None
    chosen = store.load_hyperparameters(replace(unit, seed=config.RANDOM_SEED))
    if chosen is None:
        raise RuntimeError(f"repeat requested before its base fit exists: {unit.key}")
    return chosen


def run_unit(unit: store.Unit, df: pd.DataFrame, fold: folds.Fold) -> None:
    """Search, fit and predict one unit on its feature table, and store the result. The dates
    and the period length stored with the predictions are the recorded ones."""
    candidate = models.CANDIDATES[unit.model]
    train, test = fold.split(df)

    extra = stages.DEGREE_DAY_NUMERIC if unit.variant == "degree_days" else ()
    X_train, X_test = stages.fold_matrices(train, test, unit.stage, unit.ablation,
                                           unit.context, extra)
    y_train, y_test = train[config.METERED], test[config.METERED]
    locations = train[config.LOCATION_NUMBER].to_numpy()

    if candidate.train_fraction < 1.0:
        keep_rows = folds.stratified_sample(y_train, candidate.train_fraction, unit.seed)
        position = train.index.get_indexer(keep_rows)
        X_train, y_train = X_train.iloc[position], y_train.iloc[position]
        locations = locations[position]

    search_rows = folds.stratified_sample(y_train, candidate.search_fraction, unit.seed)
    inherited = base_hyperparameters(unit)
    result = models.fit_fold(
        candidate, X_train, y_train, X_test, y_test, locations,
        search_index=y_train.index.get_indexer(search_rows), hyperparameters=inherited,
        seed=unit.seed, search_seed=unit.seed * 1000 + unit.fold,
        log_target=unit.variant != "raw_target",
        absolute_error=unit.variant == "absolute_error",
    )

    for column in ("Start Date", "End Date", config.ALLOCATED, config.LOCATION_NUMBER):
        result.predictions[column] = test[column].to_numpy()
    result.predictions["Periodlength (days)"] = (
        test["End Date"] - test["Start Date"]).dt.days.to_numpy()
    record = {**result.record, "inherited_hyperparameters": inherited is not None,
              "notes": candidate.notes}
    store.save(unit, record, result.predictions)
