"""The range of the gap and of the gain over held-out years and seeds."""

import pandas as pd
import pytest

from readiness import learning_curve

# sMAPE at half and at the full training set, per held-out year and seed.
CURVE = {(2022, 17): (31.0, 30.0), (2022, 18): (33.0, 30.5),
         (2023, 17): (28.0, 27.5), (2023, 18): (28.0, 28.5)}
BASELINE = {2022: 29.0, 2023: 28.0}


@pytest.fixture
def curve() -> pd.DataFrame:
    rows = [{"fold": fold, "model": "LGBM", "seed": seed, "fraction": fraction,
             "rows": 1000 * fraction, "locations": 500 * fraction, "sMAPE": value,
             "MAE": 1.0, "SkillMAE": 0.0}
            for (fold, seed), values in CURVE.items()
            for fraction, value in zip((0.5, 1.0), values)]
    return pd.DataFrame(rows)


def test_range_over_years_and_seeds(curve):
    baselines = pd.DataFrame({"fold": list(BASELINE), "sMAPE": list(BASELINE.values())})
    marginal = learning_curve.marginal_return(learning_curve.summary(curve), baselines,
                                              "with", 1)
    out = learning_curve.across_folds(marginal, curve, baselines, "with", 1).iloc[0]
    # Gaps by year and seed: 1.0, 1.5, -0.5, 0.5. Gains: 1.0, 2.5, 0.5, -0.5.
    assert out["Lowest gap to the baseline"] == pytest.approx(-0.5)
    assert out["Highest gap to the baseline"] == pytest.approx(1.5)
    assert out["Lowest gain per doubling"] == pytest.approx(-0.5)
    assert out["Highest gain per doubling"] == pytest.approx(2.5)
    # The medians are taken over the seeds first: 1.25 and 0.0, 1.75 and 0.0.
    assert out["Median gap to the baseline"] == pytest.approx(0.625)
    assert out["Median gain per doubling"] == pytest.approx(0.875)
