"""The bootstrap over market locations and the intervals across years."""

import numpy as np
import pandas as pd
import pytest

from readiness import config, inference

UNIT = ("main", "loyo", 1, "with", "LGBM")
STAGE_2 = ("main", "loyo", 2, "with", "LGBM")


def records(rng, locations: int = 200, factor: float = 1.0, per_location: int = 2
            ) -> pd.DataFrame:
    """Records whose allocation error has a part shared by all records of a location, and
    whose forecast error is an independent one of the same kind, times `factor`."""
    number = np.repeat(np.arange(locations), per_location)

    def error():
        shared = rng.normal(0, 100, locations)[number]
        return shared + rng.normal(0, 20, len(number))

    actual = np.full(len(number), 5000.0)
    return pd.DataFrame({
        config.LOCATION_NUMBER: number, "Actual [kWh]": actual,
        "Predicted [kWh]": actual + factor * error(),
        config.ALLOCATED: actual + error()})


def interval(frame: pd.DataFrame, draws: int = 400) -> tuple[float, float, float]:
    skill, _ = inference.bootstrap([inference.location_errors(frame)], draws)
    low, high = inference.limits(skill)
    return skill[0, 0], low[0], high[0]


def test_the_sample_itself_comes_first():
    frame = records(np.random.default_rng(1))
    skill, smape = inference.bootstrap([inference.location_errors(frame)], draws=10)
    actual, forecast = frame["Actual [kWh]"], frame["Predicted [kWh]"]
    assert skill.shape == smape.shape == (11, 1)
    assert skill[0, 0] == pytest.approx(
        inference.metrics.skill(actual, forecast, frame[config.ALLOCATED], "mae"))
    assert smape[0, 0] == pytest.approx(
        inference.metrics.smape(actual, forecast)
        - inference.metrics.smape(actual, frame[config.ALLOCATED]))


def test_a_known_effect_is_found():
    skill, low, high = interval(records(np.random.default_rng(2), 1000, factor=0.7))
    assert low < 0.3 < high
    assert low > 0


def test_without_an_effect_the_interval_covers_zero():
    rng = np.random.default_rng(3)
    covered = [low <= 0 <= high for _, low, high in
               (interval(records(rng)) for _ in range(400))]
    assert 0.92 <= np.mean(covered) <= 0.98


def test_locations_are_drawn_with_all_their_records():
    frame = records(np.random.default_rng(4))
    # Ten copies of every record add no location, so they must not narrow the interval.
    copies = pd.concat([frame] * 10, ignore_index=True)
    assert interval(copies) == pytest.approx(interval(frame))
    apart = copies.assign(**{config.LOCATION_NUMBER: np.arange(len(copies))})
    _, low, high = interval(apart)
    _, low_whole, high_whole = interval(copies)
    assert high - low < 0.5 * (high_whole - low_whole)


def test_two_forecasts_are_compared_on_the_same_draws():
    frame = records(np.random.default_rng(5))
    better = frame.assign(**{"Predicted [kWh]": frame["Actual [kWh]"] + 0.9 * (
        frame["Predicted [kWh]"] - frame["Actual [kWh]"])})
    skills, differences = inference.compare(
        {UNIT: inference.location_errors(frame), STAGE_2: inference.location_errors(better)},
        "2020")
    assert len(skills) == 2 and len(differences) == 1
    row = differences.iloc[0]
    assert row["Difference"] == pytest.approx(row["SkillMAE"] - row["SkillMAE compared with"])
    # The gain is a tenth of the error in every draw, so its interval is above zero and far
    # narrower than those of the two skills.
    width = skills["SkillMAE high"] - skills["SkillMAE low"]
    assert row["Difference low"] > 0
    assert row["Difference high"] - row["Difference low"] < 0.2 * width.min()


def test_forecasts_of_other_records_are_refused():
    rng = np.random.default_rng(6)
    errors = [inference.location_errors(records(rng)) for _ in range(2)]
    with pytest.raises(ValueError, match="same records"):
        inference.bootstrap(errors, draws=10)


def test_years_added_up_per_location():
    frame = records(np.random.default_rng(7), locations=5)
    first, second = frame.iloc[:6], frame.iloc[4:]
    total = inference.over_years([inference.location_errors(first),
                                  inference.location_errors(second)])
    whole = inference.location_errors(pd.concat([first, second]))
    pd.testing.assert_frame_equal(total, whole)
    assert total["Records"].sum() == 12


def test_interval_across_years():
    out = inference.year_level([-0.1, 0.0, 0.1, 0.2, 0.3])
    # t quantile 2.776 with 4 degrees of freedom, standard deviation 0.15811
    assert out["Mean"] == pytest.approx(0.1)
    assert out["High"] - out["Mean"] == pytest.approx(2.7764 * 0.158114 / np.sqrt(5), rel=1e-4)
    assert out["Years above zero"] == 3 and out["Number of years"] == 5


def test_upper_limit_as_quantity_and_amount():
    missed = pd.DataFrame({"Absolute error [kWh]": [1000.0, 3000.0],
                           "Mis-procurement [EUR]": [100.0, 500.0],
                           "Locations": [10, 10]}, index=[2019, 2020])
    across = pd.DataFrame({"Years": ["2019 to 2020", "2020 to 2020"], "High": [0.1, 0.2]})
    out = inference.upper_limit_in_quantities(across, missed)
    assert out["High [kWh per location and year]"].tolist() == pytest.approx([20.0, 60.0])
    assert out["High [EUR per location and year]"].tolist() == pytest.approx([3.0, 10.0])
    assert out["High [EUR per year]"].tolist() == pytest.approx([30.0, 100.0])


def test_counterparts():
    assert inference.counterpart(UNIT) is None
    assert inference.counterpart(STAGE_2) == UNIT
    assert inference.counterpart(("main", "expanding", 1, "with", "LGBM")) == UNIT
    assert inference.counterpart(("full_period", "loyo", 2, "with", "LGBM")) == STAGE_2
