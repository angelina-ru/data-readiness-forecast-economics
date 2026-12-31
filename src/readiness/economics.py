"""Cost of a forecast under the excess and shortfall quantity settlement.

The supplier buys its forecast volume at the procurement price p_proc and settles the
difference to the metered volume at the settlement price p_set, per record:

    total cost        V_pred * p_proc + (V_act - V_pred) * p_set
                    = V_act * p_proc + (V_pred - V_act) * (p_proc - p_set)
    mis-procurement   |V_pred - V_act| * |p_proc - p_set|

Total cost is what was paid; it is linear in the signed error, so it ranks scenarios by the
volume they procured. Mis-procurement prices only the size of the error and is zero for a
perfect forecast. The spread is formed per record before it is multiplied by the error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, evaluation, prices

ACTUAL, PREDICTED = "Actual [kWh]", "Predicted [kWh]"


def forecasts_by_record(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per held-out record, one column per model's forecast at the base seed, and
    the allocation as the column "Allocation". `predictions` are stacked as in the store."""
    if predictions.empty:
        return predictions

    base, columns = None, {}
    predictions = predictions[predictions["Seed"] == config.RANDOM_SEED]
    for model, part in predictions.groupby("Model"):
        part = part.sort_values(["Fold", "End Date"]).reset_index(drop=True)
        if base is None:
            base = part[["Fold", "Start Date", "End Date", ACTUAL, config.ALLOCATED]].copy()
        elif len(part) != len(base):
            print(f"  skipping {model}: {len(part):,} records against {len(base):,}")
            continue
        columns[model] = part[PREDICTED].to_numpy()

    if base is None:
        return pd.DataFrame()
    for model, values in columns.items():
        base[model] = values
    base["Allocation"] = base[config.ALLOCATED]
    return base


def scenarios(frame: pd.DataFrame) -> list[str]:
    """The forecast columns of `forecasts_by_record`: every model and the allocation."""
    fixed = {"Fold", "Start Date", "End Date", ACTUAL, config.ALLOCATED}
    return [c for c in frame.columns if c not in fixed]


def cost_by_scenario(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Both cost figures and their parts per scenario, summed over the records, in EUR.

    `names` are the columns of the forecast volumes; the perfect forecast ("Ideal") is added.
    """
    priced = prices.attach_prices(df)
    v_act = priced[ACTUAL].to_numpy(float)
    p_fwd = priced["Forward Price [EUR/kWh]"].to_numpy(float)
    p_set = priced["Settlement Price [EUR/kWh]"].to_numpy(float)
    spread = p_fwd - p_set

    volumes = {"Ideal": v_act}
    for name in names:
        volumes[name] = priced[name].to_numpy(float)

    rows = []
    for name, v_pred in volumes.items():
        error = v_pred - v_act
        procurement = v_pred * p_fwd
        settlement = -error * p_set    # a forecast above the metered volume earns a credit
        rows.append({
            "Scenario": name,
            "Volume Forecast [kWh]": float(np.nansum(v_pred)),
            "Volume Deviation [kWh]": float(np.nansum(error)),
            "Procurement Cost [EUR]": float(np.nansum(procurement)),
            "Settlement Amount [EUR]": float(np.nansum(settlement)),
            "Total Cost [EUR]": float(np.nansum(procurement + settlement)),
            "Mis-procurement Cost [EUR]": float(np.nansum(np.abs(error) * np.abs(spread))),
            "Mis-procurement Over [EUR]":
                float(np.nansum(np.where(error > 0, error * np.abs(spread), 0.0))),
            "Mis-procurement Under [EUR]":
                float(np.nansum(np.where(error < 0, -error * np.abs(spread), 0.0))),
            "Settlement Exposure [EUR]": float(np.nansum(np.abs(error) * p_set)),
            "Signed Regret [EUR]": float(np.nansum(error * spread)),
        })
    out = pd.DataFrame(rows)
    out["Reference Procurement [EUR]"] = float(np.nansum(v_act * p_fwd))
    return out


def misprocurement_by_year(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Mis-procurement cost per scenario and settlement year, each year's share, and the
    volume deviation with the difference in total cost to a perfect forecast that follows
    from it."""
    priced = prices.attach_prices(df)
    signed_spread = (priced["Forward Price [EUR/kWh]"].to_numpy(float)
                     - priced["Settlement Price [EUR/kWh]"].to_numpy(float))
    spread = np.abs(signed_spread)
    truth = priced[ACTUAL].to_numpy(float)
    year = priced["End Date"].dt.year.to_numpy()

    rows = []
    for name in ["Ideal", *names]:
        predicted = truth if name == "Ideal" else priced[name].to_numpy(float)
        error = predicted - truth
        cost = np.abs(error) * spread
        for value in np.unique(year):
            inside = year == value
            rows.append({
                "Scenario": name, "Year": int(value),
                "Mis-procurement cost [EUR]": float(np.nansum(cost[inside])),
                "Absolute error [kWh]": float(np.nansum(np.abs(error)[inside])),
                "Volume Deviation [kWh]": float(np.nansum(error[inside])),
                "Signed Regret [EUR]": float(np.nansum((error * signed_spread)[inside])),
                "Mean absolute spread [EUR/kWh]": float(np.nanmean(spread[inside])),
                "Records": int(inside.sum()),
            })
    out = pd.DataFrame(rows)
    total = out.groupby("Scenario")["Mis-procurement cost [EUR]"].transform("sum")
    out["Share of the scenario total [%]"] = np.where(
        total > 0, 100 * out["Mis-procurement cost [EUR]"] / total, 0.0)
    return out


def rank_against_accuracy(frame: pd.DataFrame, costs: pd.DataFrame,
                          names: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    """The scenarios ranked by accuracy, total cost and mis-procurement, and the Spearman
    correlations between the orderings over the models (allocation and ideal left out).

    Accuracy is the median across folds, as in the accuracy tables.
    """
    rows = []
    for label in names:
        scored = evaluation.fold_medians(frame, ACTUAL, label)
        economic = costs[costs["Scenario"] == label]
        if economic.empty:
            continue
        rows.append({
            "Scenario": label,
            "sMAPE": scored["sMAPE"],
            "MAE": scored["MAE"],
            "Total cost [EUR]": float(economic["Total Cost [EUR]"].iloc[0]),
            "Mis-procurement cost [EUR]": float(
                economic["Mis-procurement Cost [EUR]"].iloc[0]),
            "Forecast volume [kWh]": float(economic["Volume Forecast [kWh]"].iloc[0]),
        })

    table = pd.DataFrame(rows)
    models = table[~table["Scenario"].isin(["Ideal", "Allocation"])]
    for column, name in [("sMAPE", "Rank by accuracy"),
                         ("Total cost [EUR]", "Rank by total cost"),
                         ("Mis-procurement cost [EUR]", "Rank by mis-procurement")]:
        table[name] = table[column].rank(method="min").astype(int)

    def agreement(left: str, right: str) -> float:
        return float(models[left].corr(models[right], method="spearman"))

    correlations = {
        "accuracy vs total cost": agreement("sMAPE", "Total cost [EUR]"),
        "accuracy vs mis-procurement": agreement("sMAPE", "Mis-procurement cost [EUR]"),
        "total cost vs forecast volume": agreement("Total cost [EUR]",
                                                   "Forecast volume [kWh]"),
    }
    return table.sort_values("sMAPE").reset_index(drop=True), correlations
