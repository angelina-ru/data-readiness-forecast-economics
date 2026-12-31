"""What a fit stores besides its predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterSampler

from readiness import config, models


@pytest.fixture
def data() -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"level": rng.normal(6, 1, 2000)})
    y = pd.Series(np.exp(X["level"] + rng.normal(0, 0.5, 2000)))
    return X, y, np.arange(2000)


def fit(data, **kwargs) -> models.FoldResult:
    X, y, locations = data
    # One extreme row, so that a linear prediction leaves the training range.
    X_test = pd.concat([X.head(50), pd.DataFrame({"level": [30.0]})], ignore_index=True)
    return models.fit_fold(models.CANDIDATES["LR"], X, y, X_test, X_test["level"], locations,
                           hyperparameters={"alpha": 1e-3}, **kwargs)


def test_smearing_factor_by_hand():
    # Residuals of log 2 and log 0.5: the mean of 2 and 0.5.
    actual, predicted = np.log([2.0, 1.0]), np.log([1.0, 2.0])
    assert models.smearing_factor(actual, predicted) == pytest.approx(1.25)


def test_log_fit_stores_the_factor_and_the_prediction_before_the_bounds(data):
    result = fit(data)
    # Log-normal residuals with a standard deviation of 0.5: exp(0.5 ** 2 / 2) = 1.133.
    assert result.record["smearing_factor"] == pytest.approx(1.133, abs=0.03)
    unbounded = result.predictions[models.UNBOUNDED_LOG]
    np.testing.assert_allclose(np.expm1(unbounded[:50]), result.predictions["Predicted [kWh]"][:50])
    assert np.expm1(unbounded[50]) > result.predictions["Predicted [kWh]"][50]
    assert result.predictions["Predicted [kWh]"][50] == pytest.approx(data[1].max())


def test_raw_fit_has_no_factor(data):
    result = fit(data, log_target=False)
    assert result.record["smearing_factor"] is None
    assert models.UNBOUNDED in result.predictions


def test_svr_leaves_only_small_errors_out_of_the_loss():
    # The scaled target spans 1. A tolerance near that span fits a constant.
    draws = ParameterSampler(models.CANDIDATES["SVR"].space, config.SEARCH_N_ITER, random_state=0)
    assert max(draw["epsilon"] for draw in draws) <= 0.1


def test_the_absolute_error_reaches_the_median_of_skewed_residuals():
    # A quarter of the records fall far below the rest: the mean of the logs lies below the median.
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"level": rng.normal(6, 1, 6000)})
    low = rng.random(6000) < 0.25
    y = pd.Series(np.exp(X["level"] + rng.normal(0, 0.1, 6000) - 3 * low))
    share_above = {}
    for absolute_error in (False, True):
        result = models.fit_fold(
            models.CANDIDATES["LGBM"], X, y, X, y, np.arange(6000),
            hyperparameters={"learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 200},
            absolute_error=absolute_error)
        predicted = result.predictions["Predicted [kWh]"].to_numpy()
        share_above[absolute_error] = float(np.mean(y.to_numpy() > predicted))
    assert share_above[True] == pytest.approx(0.5, abs=0.04)
    assert share_above[False] > 0.65


def test_only_lgbm_is_fitted_on_the_absolute_error(data):
    with pytest.raises(ValueError):
        fit(data, absolute_error=True)
