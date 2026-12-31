"""Accuracy of the stored predictions, per unit and fold and across folds."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import benchmarks, config, metrics, store

STAGES = (1, 2)
MODEL_ORDER = ["Baseline", *benchmarks.NAMES, "RF", "LGBM", "DNN", "XGB", "kNN", "DT", "LR",
               "SVR"]
ARM_ORDER = ["with", "without", "strict"]


def order_models(series: pd.Series) -> pd.Series:
    rank = {name: i for i, name in enumerate(MODEL_ORDER)}
    return series.map(lambda v: rank.get(v, len(rank)))


def collect(scheme: str, stage: int, arm: str, context: str,
            variant: str = "main") -> pd.DataFrame:
    """The stored predictions of one configuration.

    The expanding window ends with the last study year, for which all other years are
    earlier ones. Its fit is the leave-one-year-out fit of that year and is taken from there.
    """
    predictions = store.collect_predictions(scheme, stage, arm, context, variant)
    if scheme != "expanding" or predictions.empty:
        return predictions
    last = store.collect_predictions("loyo", stage, arm, context, variant)
    last = last[(last["Fold"] == config.YEARS[-1])
                & (last["Seed"] == config.RANDOM_SEED)
                & last["Model"].isin(predictions["Model"].unique())]
    return pd.concat([predictions, last], ignore_index=True)


def per_fold(scheme: str, context: str,
             simple_forecasts: pd.DataFrame | None = None, variant: str = "main") -> pd.DataFrame:
    """Metrics for every finished unit of a variant and for the `simple_forecasts`, with the
    incumbent allocation as its own row."""
    rows, baseline_seen = [], set()
    for stage, arm in itertools.product(STAGES, ARM_ORDER):
        predictions = collect(scheme, stage, arm, context, variant)
        if not predictions.empty:
            rows += unit_rows(predictions, stage, arm, baseline_seen)
    if simple_forecasts is not None:
        rows += unit_rows(simple_forecasts, 0, "benchmark", baseline_seen)
    return pd.DataFrame(rows)


def unit_rows(predictions: pd.DataFrame, stage: int, arm: str, baseline_seen: set) -> list:
    """One row per model, fold and seed; after the first of a fold not yet in
    `baseline_seen`, the allocation's row for that fold."""
    rows = []
    for (model, fold, seed), part in predictions.groupby(["Model", "Fold", "Seed"]):
        actual = part["Actual [kWh]"]
        allocation = part[config.ALLOCATED]
        rows.append({
            "Stage": stage, "Arm": arm, "Model": model, "Fold": fold, "Seed": seed,
            **metrics.evaluate(actual, part["Predicted [kWh]"], allocation),
            "Metered [kWh]": actual.sum(), "Forecast [kWh]": part["Predicted [kWh]"].sum(),
            "N": len(part),
        })
        if fold not in baseline_seen:
            baseline_seen.add(fold)
            rows.append({
                "Stage": 0, "Arm": "baseline", "Model": "Baseline",
                "Fold": fold, "Seed": config.RANDOM_SEED,
                **metrics.evaluate(actual, allocation, allocation),
                "Metered [kWh]": actual.sum(), "Forecast [kWh]": allocation.sum(),
                "N": len(part),
            })
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Median across folds at the base seed. The volume deviation is that of all folds
    together, in per cent."""
    if df.empty:
        return df
    out = df[df["Seed"] == config.RANDOM_SEED].groupby(["Stage", "Arm", "Model"]).agg(
        sMAPE=("sMAPE", "median"), MAE=("MAE", "median"), MBE=("MBE", "median"),
        R2=("R2", "median"), SkillMAE=("SkillMAE", "median"), WAPE=("WAPE", "median"),
        RMSE=("RMSE", "median"), SkillRMSE=("SkillRMSE", "median"),
        metered=("Metered [kWh]", "sum"), forecast=("Forecast [kWh]", "sum"),
        Folds=("Fold", "nunique"),
    ).reset_index()
    metered, forecast = out.pop("metered"), out.pop("forecast")
    out.insert(out.columns.get_loc("Folds"), "VolumeDeviation", 100 * (forecast / metered - 1))
    return out.sort_values(["Stage", "Arm", "Model"],
                           key=lambda s: order_models(s) if s.name == "Model" else s)


def seed_spread(df: pd.DataFrame) -> pd.DataFrame:
    """Skill and sMAPE of the models fitted at several seeds: the value at the base seed and
    the lowest and the highest over the seeds, for each fold and for the median and the mean
    across folds, where a seed without every fold does not count."""
    units = ["Stage", "Arm", "Model"]
    repeated = df[df.groupby(units)["Seed"].transform("nunique") > 1]
    rows = []
    for unit, part in repeated.groupby(units):
        for metric in ("SkillMAE", "sMAPE"):
            by_seed = part.pivot(index="Seed", columns="Fold", values=metric)
            folds = by_seed.columns
            by_seed["Median"] = by_seed[folds].median(axis=1, skipna=False)
            by_seed["Mean"] = by_seed[folds].mean(axis=1, skipna=False)
            for fold, values in by_seed.items():
                rows.append({**dict(zip(units, unit)), "Metric": metric, "Fold": fold,
                             "Seeds": values.count(), "Base seed": values[config.RANDOM_SEED],
                             "Lowest": values.min(), "Highest": values.max(),
                             "Range": values.max() - values.min()})
    return pd.DataFrame(rows)


def clip_binding(scheme: str, context: str) -> pd.DataFrame:
    """How often the clip of the log prediction to the training range bound, per unit at the
    base seed and overall.

    The count is the stored share (six decimals) applied to the held-out records.
    """
    records = store.all_records()
    if records.empty:
        return pd.DataFrame()
    part = records[(records["scheme"] == scheme) & (records["context"] == context)
                   & (records["seed"] == config.RANDOM_SEED) & records["stage"].isin(STAGES)]
    if part.empty:
        return pd.DataFrame()

    rows = []
    for _, unit in part.sort_values(["stage", "ablation", "model", "fold"]).iterrows():
        share = float(unit["bound_share"])
        held = int(unit["test_rows"])
        rows.append({
            "Stage": int(unit["stage"]), "Arm": unit["ablation"], "Model": unit["model"],
            "Fold": int(unit["fold"]),
            "Held-out records": held,
            "Bound share [%]": 100 * share,
            "Records at the bound": int(round(share * held)),
        })
    table = pd.DataFrame(rows)
    held = table["Held-out records"].sum()
    bound = table["Records at the bound"].sum()
    table.loc[len(table)] = {
        "Stage": "All", "Arm": "all", "Model": "all", "Fold": "all",
        "Held-out records": held,
        "Bound share [%]": 100 * bound / held,
        "Records at the bound": bound,
    }
    return table


def fold_medians(frame: pd.DataFrame, actual: str, forecast: str) -> dict[str, float]:
    """Every metric of `metrics.evaluate` per fold, against the allocation, then the median
    across folds."""
    per_fold = [metrics.evaluate(part[actual], part[forecast], part[config.ALLOCATED])
                for _, part in frame.groupby("Fold")]
    return {key: float(np.median([f[key] for f in per_fold])) for key in per_fold[0]}
