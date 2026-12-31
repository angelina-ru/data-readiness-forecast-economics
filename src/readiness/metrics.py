"""Error metrics, on the kWh scale.

Skill scores compare with the allocation of the standard load profile: 0 means a model
matches it, below 0 is worse. The mean bias error and the volume deviation carry the sign,
which the settlement cost responds to.
"""

from __future__ import annotations

import numpy as np

EPS = np.finfo(float).eps


def _as_array(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def r2(y_true, y_pred) -> float:
    y_true, y_pred = _as_array(y_true), _as_array(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(_as_array(y_true) - _as_array(y_pred))))


def mbe(y_true, y_pred) -> float:
    """Mean bias error. Positive means the forecast runs high."""
    return float(np.mean(_as_array(y_pred) - _as_array(y_true)))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((_as_array(y_true) - _as_array(y_pred)) ** 2)))


def wape(y_true, y_pred) -> float:
    """Sum of the absolute errors as a share of the metered volume, in per cent."""
    y_true, y_pred = _as_array(y_true), _as_array(y_pred)
    return float(100 * np.sum(np.abs(y_true - y_pred)) / np.sum(y_true))


def volume_deviation(y_true, y_pred) -> float:
    """Forecast volume against the metered volume, in per cent."""
    y_true, y_pred = _as_array(y_true), _as_array(y_pred)
    return float(100 * (np.sum(y_pred) - np.sum(y_true)) / np.sum(y_true))


def mape(y_true, y_pred) -> float:
    y_true, y_pred = _as_array(y_true), _as_array(y_pred)
    denom = np.where(y_true == 0, EPS, y_true)
    return float(100 * np.mean(np.abs((y_true - y_pred) / denom)))


def symmetric_errors(y_true, y_pred) -> np.ndarray:
    """2|e| / (|y| + |yhat|) of every record, between 0 and 2."""
    y_true, y_pred = _as_array(y_true), _as_array(y_pred)
    denom = np.abs(y_true) + np.abs(y_pred)
    return 2.0 * np.abs(y_true - y_pred) / np.where(denom == 0, EPS, denom)


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE on the 0-200 % convention."""
    return float(100 * np.mean(symmetric_errors(y_true, y_pred)))


def skill(y_true, y_pred, y_reference, statistic: str = "mse") -> float:
    """Improvement over a reference forecast. 1 is perfect, 0 matches, below 0 is worse."""
    y_true, y_pred = _as_array(y_true), _as_array(y_pred)
    y_reference = _as_array(y_reference)
    if statistic == "mse":
        num = np.mean((y_true - y_pred) ** 2)
        den = np.mean((y_true - y_reference) ** 2)
    elif statistic == "mae":
        num = np.mean(np.abs(y_true - y_pred))
        den = np.mean(np.abs(y_true - y_reference))
    elif statistic == "rmse":
        num, den = rmse(y_true, y_pred), rmse(y_true, y_reference)
    else:
        raise ValueError("statistic must be 'mse', 'rmse' or 'mae'")
    return float(1.0 - num / den)


def evaluate(y_true, y_pred, y_reference=None) -> dict[str, float]:
    """All metrics for one set of predictions."""
    out = {
        "R2": r2(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "MBE": mbe(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "WAPE": wape(y_true, y_pred),
        "VolumeDeviation": volume_deviation(y_true, y_pred),
    }
    if y_reference is not None:
        out["SkillMSE"] = skill(y_true, y_pred, y_reference, "mse")
        out["SkillRMSE"] = skill(y_true, y_pred, y_reference, "rmse")
        out["SkillMAE"] = skill(y_true, y_pred, y_reference, "mae")
    return out
