"""Accuracy against the amount of training data, with one year held out.

The training pool is drawn down to the shares of `config.SUBSAMPLE_FRACTIONS`, by market
location and stratified on consumption, so a smaller sample stands for a smaller utility
with the full history of each customer. The configuration is the one chosen at full size
and is not searched again. Each fit is stored as it finishes and skipped on a rerun.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, folds, io, metrics, models, stages, store

CURVE_DIR = config.RESULTS_DIR / "curve"
CURVE_MODELS = ("LGBM", "RF", "DNN")
CONTEXT = "no_annual"


def result_path(arm: str, stage: int, model: str, fraction: float, seed: int,
                fold: int) -> Path:
    return (CURVE_DIR /
            f"{arm}_s{stage}_{model}_{int(round(fraction * 10000))}_{seed}_{fold}.json")


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")


def run_fold(df: pd.DataFrame, fold: folds.Fold, arm: str, stage: int,
             names: tuple[str, ...] = CURVE_MODELS) -> None:
    """Fit every share and seed of the named models not yet stored, for one held-out year."""
    CURVE_DIR.mkdir(parents=True, exist_ok=True)
    train, test = fold.split(df)
    X_train, X_test = stages.fold_matrices(train, test, stage, arm, CONTEXT)
    y_train, y_test = train[config.METERED], test[config.METERED]
    allocation = test[config.ALLOCATED]
    io.log(f"held-out year {fold.year}: {len(test):,} records, "
           f"training pool {len(train):,}, {X_train.shape[1]} columns")

    # The allocation does not depend on the amount of training data: the curve's baseline.
    reference = metrics.evaluate(y_test, allocation, allocation)
    write_json(CURVE_DIR / f"baseline_{arm}_s{stage}_{fold.year}.json",
               {"fold": fold.year, "arm": arm, "stage": stage,
                **{k: float(v) for k, v in reference.items()}})

    for name in names:
        chosen = store.load_hyperparameters(store.Unit(
            "loyo", stage, arm, name, fold.year, CONTEXT, config.RANDOM_SEED))
        if chosen is None:
            io.log(f"{name}: no configuration chosen at full size yet, skipped")
            continue
        for fraction, seed in itertools.product(config.SUBSAMPLE_FRACTIONS, config.SEEDS):
            path = result_path(arm, stage, name, fraction, seed, fold.year)
            if path.exists():
                continue
            index = folds.stratified_sample(
                y_train, fraction, seed, groups=train[config.LOCATION_NUMBER])
            position = train.index.get_indexer(index)
            started = time.perf_counter()
            result = models.fit_fold(
                models.CANDIDATES[name], X_train.iloc[position], y_train.iloc[position],
                X_test, y_test, train[config.LOCATION_NUMBER].to_numpy()[position],
                hyperparameters=chosen, seed=seed)
            scored = metrics.evaluate(result.predictions["Actual [kWh]"],
                                      result.predictions["Predicted [kWh]"], allocation)
            write_json(path, {
                "arm": arm, "stage": stage, "model": name, "fold": fold.year,
                "fraction": fraction, "seed": seed,
                "rows": int(len(position)),
                "locations": int(train[config.LOCATION_NUMBER].iloc[position].nunique()),
                "seconds": round(time.perf_counter() - started, 1),
                **{k: float(v) for k, v in scored.items()},
            })
            io.log(f"  {name} {fraction:>6.0%} seed {seed}: {len(position):>7,} rows, "
                   f"sMAPE {scored['sMAPE']:.2f}")


def stored(arm: str, stage: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every stored fit, and the baseline of every held-out year."""
    rows = [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(CURVE_DIR.glob(f"{arm}_s{stage}_*.json"))]
    if not rows:
        raise SystemExit("nothing computed yet")
    baselines = pd.DataFrame([
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(CURVE_DIR.glob(f"baseline_{arm}_s{stage}_*.json"))])
    return pd.DataFrame(rows), baselines


def summary(curve: pd.DataFrame) -> pd.DataFrame:
    """Median and quartiles across seeds, per held-out year, model and share."""
    return curve.groupby(["fold", "model", "fraction"]).agg(
        rows=("rows", "median"), locations=("locations", "median"),
        sMAPE_median=("sMAPE", "median"),
        sMAPE_low=("sMAPE", lambda s: s.quantile(0.25)),
        sMAPE_high=("sMAPE", lambda s: s.quantile(0.75)),
        MAE_median=("MAE", "median"), SkillMAE_median=("SkillMAE", "median"),
        seeds=("seed", "nunique"),
    ).reset_index()


def marginal_return(table: pd.DataFrame, baselines: pd.DataFrame, arm: str,
                    stage: int) -> pd.DataFrame:
    """Gain in sMAPE per doubling of the training set between the two largest shares, and
    the doublings that gain would need to reach the allocation.

    The data multiplier is that count as a power of ten: an extrapolation of a local slope,
    meaningful as an order of magnitude only.
    """
    reference = baselines.set_index("fold")["sMAPE"]
    rates = []
    for (fold, name), part in table.groupby(["fold", "model"]):
        part = part.sort_values("fraction")
        last, previous = part.iloc[-1], part.iloc[-2]
        doublings = np.log2(last["rows"] / previous["rows"])
        gained = (previous["sMAPE_median"] - last["sMAPE_median"]) / doublings
        gap = last["sMAPE_median"] - reference.get(fold, np.nan)
        needed = gap / gained if gained > 0 and gap > 0 else np.nan
        rates.append({
            "Arm": arm, "Stage": stage, "Fold": fold, "Model": name,
            "sMAPE at full size": last["sMAPE_median"],
            "Baseline sMAPE": reference.get(fold, np.nan),
            "Gap to the baseline": gap,
            "Gain per doubling at full size": gained,
            "Doublings to close the gap": needed,
            "Data multiplier, log10": needed * np.log10(2) if np.isfinite(needed) else np.nan,
            "Records at full size": last["rows"],
            "Locations at full size": last["locations"],
        })
    return pd.DataFrame(rates)


def across_folds(marginal: pd.DataFrame, curve: pd.DataFrame, baselines: pd.DataFrame,
                 arm: str, stage: int) -> pd.DataFrame:
    """Medians across held-out years, and the range of the gap and the gain over the years
    and seeds; the multiplier only over years with a gap left."""
    single = pd.concat([marginal_return(summary(part), baselines, arm, stage)
                        for _, part in curve.groupby("seed")])
    rows = []
    for name, part in marginal.groupby("Model"):
        repeats = single[single["Model"] == name]
        gap, gain = repeats["Gap to the baseline"], repeats["Gain per doubling at full size"]
        reached = part["Gap to the baseline"] <= 0
        multiplier = part.loc[~reached, "Data multiplier, log10"]
        rows.append({
            "Arm": arm, "Stage": stage, "Model": name,
            "Folds": len(part),
            "Folds already at the baseline": int(reached.sum()),
            "Median gap to the baseline": float(part["Gap to the baseline"].median()),
            "Lowest gap to the baseline": float(gap.min()),
            "Highest gap to the baseline": float(gap.max()),
            "Median gain per doubling": float(part["Gain per doubling at full size"].median()),
            "Lowest gain per doubling": float(gain.min()),
            "Highest gain per doubling": float(gain.max()),
            "Median data multiplier, log10": float(multiplier.median()),
            "Lowest data multiplier, log10": float(multiplier.min()),
            "Highest data multiplier, log10": float(multiplier.max()),
        })
    return pd.DataFrame(rows)
