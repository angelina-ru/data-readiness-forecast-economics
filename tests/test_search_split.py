"""The inner folds of the search and the rows held out for early stopping."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from readiness import config, folds, models

LOCATIONS = 3000


@pytest.fixture
def pool() -> pd.DataFrame:
    """Four records per location, their consumption close to the location's level."""
    rng = np.random.default_rng(1)
    location = np.repeat(np.arange(LOCATIONS), 4)
    level = rng.normal(6, 1, LOCATIONS)[location]
    y = np.exp(level + rng.normal(0, 0.1, len(location)))
    return pd.DataFrame({"location": location, "level": level, "y": y,
                         "noise": rng.normal(size=len(y))})


def test_inner_folds_hold_every_decile_and_split_no_location(pool):
    # The sample arrives ordered by decile, as the search receives it.
    sample = pool.loc[folds.stratified_sample(pool["y"], 0.2, config.RANDOM_SEED)]
    decile = pd.qcut(sample["y"], 10, labels=False).to_numpy()
    location = sample["location"].to_numpy()
    splits = list(models.inner_folds(config.RANDOM_SEED).split(sample, groups=location))
    assert len(splits) == config.SEARCH_CV_FOLDS
    for fit, score in splits:
        assert set(decile[score]) == set(decile[fit]) == set(range(10))
        assert not set(location[fit]) & set(location[score])


def test_stopping_rows_are_whole_locations_of_every_decile(pool):
    location = pool["location"].to_numpy()
    fit, stop = folds.stopping_split(location, config.RANDOM_SEED)
    assert not set(location[fit]) & set(location[stop])
    assert len(fit) + len(stop) == len(pool)
    assert len(stop) / len(pool) == pytest.approx(config.EARLY_STOPPING_FRACTION, abs=0.01)
    assert set(pd.qcut(pool["y"], 10, labels=False).iloc[stop]) == set(range(10))


@pytest.mark.parametrize("name", ["LGBM", "XGB", "DNN", "DT"])
def test_two_fits_give_the_same_result(pool, name, monkeypatch):
    monkeypatch.setattr(config, "SEARCH_N_ITER", 2)
    monkeypatch.setattr(config, "BOOSTING_MAX_ROUNDS", 30)
    part = pool.head(2000)
    X, y = part[["level", "noise"]], part["y"]
    candidate = models.CANDIDATES[name]
    candidate = models.Candidate(name, candidate.build, candidate.space,
                                 stops_early=candidate.stops_early)
    if name == "DNN":
        candidate.search_overrides = candidate.final_overrides = {"epochs": 2}
    first, second = (models.fit_fold(candidate, X, y, X.head(200), y.head(200),
                                     part["location"].to_numpy()) for _ in range(2))
    pd.testing.assert_frame_equal(first.predictions, second.predictions)
    assert first.record["hyperparameters"] == second.record["hyperparameters"]
