"""What the return from the log target to kWh does to accuracy, volume and cost.

The models are fitted on log1p of the metered quantity. The plain return estimates about the
median, which suits the absolute error and leaves volume missing. Smearing (Duan 1983)
multiplies by the mean of the exponentiated residuals and aims at the mean. The factor is
estimated in two ways, neither of which uses the residuals of the year it is applied to:

    training years      residuals of the rows the model was fitted on, stored with each unit.
                        Too small for models that reproduce their training rows, and one for
                        nearest neighbours weighted by distance.
    other test years    residuals of the same model in the years held out in the other folds.
                        The fits of those folds have the year in their training data.

The fits on the target in kWh aim at the mean without a correction. The fit on the absolute
error of the log target aims at the median whatever the shape of the residuals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, economics, evaluation, models, store

LOG = "Log target"
SMEARED_TRAINING = "Log target, smearing from the training years"
SMEARED_OTHER = "Log target, smearing from the other test years"
RAW = "Target in kWh"
ABSOLUTE = "Log target, absolute error"
STAGE, ARM = 1, "with"


def smearing_factors(predictions: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """Both factors per model and held-out year. `records` are the stored records of the
    same units."""
    own = pd.Series({
        unit: models.smearing_factor(np.log1p(part[economics.ACTUAL]),
                                     np.log1p(part[economics.PREDICTED]))
        for unit, part in predictions.groupby(["Model", "Fold"])})
    own.index.names = ["Model", "Fold"]
    by_model = own.groupby("Model")
    return pd.DataFrame({
        SMEARED_TRAINING: records.set_index(["model", "fold"])["smearing_factor"]
                                 .astype(float).reindex(own.index),
        SMEARED_OTHER: (by_model.transform("sum") - own) / (by_model.transform("size") - 1),
        "Residuals of the year itself": own,
    })


def smeared(predictions: pd.DataFrame, factor: pd.Series) -> pd.DataFrame:
    """The predictions times the factor of their model and year. The offset of one belongs
    to log1p and is taken off afterwards."""
    values = factor.reindex(pd.MultiIndex.from_frame(predictions[["Model", "Fold"]])).to_numpy()
    out = predictions.copy()
    out[economics.PREDICTED] = np.maximum(
        values * (predictions[economics.PREDICTED].to_numpy(float) + 1) - 1, 0)
    return out


def forecasts(context: str) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """The predictions under each return to kWh at the base seed, and the factors."""
    def stored(variant: str) -> pd.DataFrame:
        predictions = store.collect_predictions("loyo", STAGE, ARM, context, variant)
        return (predictions if predictions.empty
                else predictions[predictions["Seed"] == config.RANDOM_SEED])

    log = stored("main")
    records = store.all_records()
    records = records[(records["scheme"] == "loyo") & (records["stage"] == STAGE)
                      & (records["ablation"] == ARM) & (records["context"] == context)
                      & (records["seed"] == config.RANDOM_SEED)]
    factors = smearing_factors(log, records)
    out = {LOG: log, SMEARED_TRAINING: smeared(log, factors[SMEARED_TRAINING]),
           SMEARED_OTHER: smeared(log, factors[SMEARED_OTHER])}
    for name, variant in [(RAW, "raw_target"), (ABSOLUTE, "absolute_error")]:
        predictions = stored(variant)
        if not predictions.empty:
            out[name] = predictions
    return out, factors.reset_index()


def compare(by_return: dict[str, pd.DataFrame], factors: pd.DataFrame) -> pd.DataFrame:
    """Accuracy (median across years), volume and cost of every model under each return,
    with its rank by total cost among the models of that return and the allocation."""
    tables = []
    for name, predictions in by_return.items():
        frame = economics.forecasts_by_record(predictions)
        scenarios = economics.scenarios(frame)
        costs = economics.cost_by_scenario(frame, scenarios).set_index("Scenario")
        metered = frame[economics.ACTUAL].sum()
        mean_factor = factors.groupby("Model")[name].mean() if name in factors else {}
        rows = []
        for scenario in scenarios:
            accuracy = evaluation.fold_medians(frame, economics.ACTUAL, scenario)
            cost = costs.loc[scenario]
            rows.append({
                "Return to kWh": name, "Model": scenario,
                "Mean factor": mean_factor.get(scenario, np.nan),
                "sMAPE": accuracy["sMAPE"], "SkillMAE": accuracy["SkillMAE"],
                "Volume Deviation [kWh]": cost["Volume Deviation [kWh]"],
                "Volume Deviation [%]": 100 * cost["Volume Deviation [kWh]"] / metered,
                "Total Cost [EUR]": cost["Total Cost [EUR]"],
                "Signed Regret [EUR]": cost["Signed Regret [EUR]"],
                "Mis-procurement Cost [EUR]": cost["Mis-procurement Cost [EUR]"],
            })
        table = pd.DataFrame(rows)
        table["Rank by total cost"] = table["Total Cost [EUR]"].rank(method="min").astype(int)
        tables.append(table.sort_values("Model", key=evaluation.order_models))
    return pd.concat(tables, ignore_index=True)
