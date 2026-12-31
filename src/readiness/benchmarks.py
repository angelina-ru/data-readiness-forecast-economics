"""Simple forecasts to set beside the models and the allocation.

Persistence repeats the metered quantity of the preceding period, once as it is and once as
its daily rate over the length of the current period. The recalibrated allocation is a
straight line in the allocation, fitted by least squares in kWh on the training years, so
that it meets their mean. All lengths are those of the effective periods; the unadjusted
persistence therefore compares quantities of periods that differ in length.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, folds

PERSISTENCE = "Persistence"
PERSISTENCE_BY_LENGTH = "Persistence by length"
RECALIBRATED = "Recalibrated allocation"
NAMES = (PERSISTENCE, PERSISTENCE_BY_LENGTH, RECALIBRATED)


def recalibrate(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """The allocation of `test` on the line fitted to `train`, not below zero."""
    slope, intercept = np.polyfit(train[config.ALLOCATED], train[config.METERED], 1)
    return np.maximum(intercept + slope * test[config.ALLOCATED].to_numpy(float), 0.0)


def predictions(df: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """The benchmarks for every held-out record, with the columns of the stored predictions.

    Only the recalibration learns from other years, so the expanding window holds it alone.
    """
    split = folds.expanding_window if scheme == "expanding" else folds.leave_one_year_out
    frames = []
    for fold in split(df):
        train, test = fold.split(df)
        forecasts = {RECALIBRATED: recalibrate(train, test)}
        if scheme == "loyo":
            forecasts[PERSISTENCE] = test[f"Prev_{config.METERED}"].to_numpy(float)
            forecasts[PERSISTENCE_BY_LENGTH] = (
                test["prev_billing_per_day"] * test["Periodlength (days)"]).to_numpy(float)
        for name, values in forecasts.items():
            frame = test[["Start Date", "End Date", config.ALLOCATED,
                          config.LOCATION_NUMBER]].copy()
            frame["Actual [kWh]"] = test[config.METERED]
            frame["Predicted [kWh]"] = values
            frame["Model"], frame["Fold"], frame["Seed"] = name, fold.year, config.RANDOM_SEED
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)
