"""The smearing factors and the forecasts corrected with them."""

import numpy as np
import pandas as pd
import pytest

from readiness import config, economics, models, retransformation

SPREAD = 0.6        # of the log residuals


@pytest.fixture
def predictions() -> pd.DataFrame:
    """Forecasts of the median in three years, with normal residuals on the log scale."""
    rng = np.random.default_rng(1)
    year = np.repeat([2019, 2020, 2021], 40_000)
    median = rng.uniform(500, 5000, len(year))
    return pd.DataFrame({
        "Model": "LGBM", "Fold": year, "Seed": config.RANDOM_SEED,
        economics.PREDICTED: median,
        economics.ACTUAL: np.expm1(np.log1p(median) + rng.normal(0, SPREAD, len(year)))})


@pytest.fixture
def records() -> pd.DataFrame:
    return pd.DataFrame({"model": "LGBM", "fold": [2019, 2020, 2021],
                         "smearing_factor": [1.0, 1.1, 1.2]})


def test_smearing_recovers_the_volume(predictions, records):
    factors = retransformation.smearing_factors(predictions, records)
    corrected = retransformation.smeared(predictions,
                                         factors[retransformation.SMEARED_OTHER])
    metered = predictions[economics.ACTUAL].sum()
    assert predictions[economics.PREDICTED].sum() / metered < 0.86
    assert corrected[economics.PREDICTED].sum() / metered == pytest.approx(1, abs=0.02)
    assert factors[retransformation.SMEARED_OTHER].to_numpy() == pytest.approx(
        np.exp(SPREAD ** 2 / 2), rel=0.02)


def test_the_factor_of_a_year_does_not_see_that_year(predictions, records):
    before = retransformation.smearing_factors(predictions, records)
    changed = predictions.copy()
    changed.loc[changed["Fold"] == 2020, economics.ACTUAL] *= 3
    after = retransformation.smearing_factors(changed, records)
    name = retransformation.SMEARED_OTHER
    assert after.loc[("LGBM", 2020), name] == pytest.approx(before.loc[("LGBM", 2020), name])
    assert after.loc[("LGBM", 2019), name] > before.loc[("LGBM", 2019), name]


def test_factors_by_year_and_offset(predictions, records):
    factors = retransformation.smearing_factors(predictions, records)
    training = factors[retransformation.SMEARED_TRAINING]
    assert training.tolist() == [1.0, 1.1, 1.2]
    corrected = retransformation.smeared(predictions, training)
    for year, factor in zip([2019, 2020, 2021], [1.0, 1.1, 1.2]):
        inside = predictions["Fold"] == year
        assert corrected.loc[inside, economics.PREDICTED].to_numpy() == pytest.approx(
            factor * (predictions.loc[inside, economics.PREDICTED].to_numpy() + 1) - 1)


def test_neighbours_weighted_by_distance_have_no_training_residuals():
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"x": rng.uniform(0, 1, 300)})
    y = rng.normal(7, 0.5, 300)
    model = models.CANDIDATES["kNN"].build(1)
    model.set_params(n_neighbors=5, weights="distance")
    model.fit(X, y)
    assert models.smearing_factor(y, model.predict(X)) == pytest.approx(1)


def test_only_the_base_seed_is_compared(predictions, records, monkeypatch):
    repeat = predictions.assign(Seed=config.RANDOM_SEED + 1)
    stored = records.assign(scheme="loyo", stage=retransformation.STAGE,
                            ablation=retransformation.ARM, context="no_annual",
                            seed=config.RANDOM_SEED)
    monkeypatch.setattr(retransformation.store, "collect_predictions",
                        lambda *_: pd.concat([predictions, repeat]))
    monkeypatch.setattr(retransformation.store, "all_records", lambda: pd.concat(
        [stored, stored.assign(seed=config.RANDOM_SEED + 1, smearing_factor=9.0)]))
    by_return, factors = retransformation.forecasts("no_annual")
    assert all(len(frame) == len(predictions) for frame in by_return.values())
    assert factors[retransformation.SMEARED_TRAINING].tolist() == [1.0, 1.1, 1.2]
