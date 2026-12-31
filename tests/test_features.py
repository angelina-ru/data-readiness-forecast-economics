"""The features against values worked out by hand, on invented records."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from readiness import config, features, periods, sources

DAYS = pd.Series(pd.date_range("2018-01-01", "2022-12-31"))
DAY_OF_YEAR = DAYS.dt.dayofyear.astype(float)

# start, end, start and end of the previous period
RECORDS = [
    ("2020-07-01", "2021-03-31", "2019-07-01", "2020-06-30"),    # begins in the year before
    ("2021-03-01", "2021-06-30", "2020-03-01", "2021-02-28"),    # within one year
    ("2021-01-02", "2022-01-01", "2020-01-02", "2021-01-01"),    # read on 1 January
]


@pytest.fixture
def inputs() -> dict:
    columns = ["Start Date", "End Date", "previous start", "End Date_prev"]
    df = pd.DataFrame(RECORDS, columns=columns).apply(pd.to_datetime)
    df["Periodlength (days)"] = (df["End Date"] - df["Start Date"]).dt.days
    df["Prev_Periodlength (days)"] = (df["End Date_prev"] - df["previous start"]).dt.days
    df[config.LOCATION] = ["b", "a", "b"]
    df[config.ALLOCATED] = 900.0
    for name in ("Balanced Amount", "Billing/Consumed Amount", "Computed ESQ Amount"):
        df[f"Prev_{name} [kWh]"] = 364.0

    # The temperature is the day of the year, so its mean over a range is known.
    weather = pd.DataFrame({"DateTime": DAYS, features.SUNSHINE_SOURCE: 60.0,
                            **{f"{features.TEMPERATURE}_{s}": DAY_OF_YEAR
                               for s in ("mean", "min", "max")}})
    months = pd.date_range("2018-01-01", "2022-12-01", freq="MS")
    prices = pd.DataFrame({"Month": months.strftime("%b %y"),
                           "Day Ahead Price [EUR/kWh]": np.arange(len(months), dtype=float)})
    statistics = pd.DataFrame({"Year": range(2018, 2023),
                               "Population": np.arange(2018.0, 2023.0)})
    return {"df": df, "weather": weather, "prices": prices, "statistics": statistics}


PROFILE = pd.DataFrame({"DateTime": DAYS, sources.PROFILE_ENERGY: 1.0})


def test_effective_period():
    dates = pd.DataFrame(RECORDS).apply(pd.to_datetime)
    start = periods.effective_start(dates[0], dates[1])
    assert start.dt.strftime("%Y-%m-%d").tolist() == ["2021-01-01", "2021-03-01", "2022-01-01"]
    assert periods.days(start, dates[1]).tolist() == [90, 122, 1]


def test_features_over_the_effective_period(inputs):
    out = features.enrich(**inputs, profile=PROFILE)

    assert out["Periodlength (days)"].tolist() == [90, 122, 1]
    # 1 January to 30 June 2020, 1 January to 28 February 2021, 1 January 2021.
    assert out["Prev_Periodlength (days)"].tolist() == [182, 59, 1]
    np.testing.assert_allclose(out["balanced_per_day"], [10, 900 / 122, 900])
    np.testing.assert_allclose(out["prev_billing_per_day"], [2, 364 / 59, 364])
    # Days 1 to 90, 60 to 181 and 1 of the year.
    np.testing.assert_allclose(out[f"{features.TEMPERATURE}_mean"], [45.5, 120.5, 1])
    np.testing.assert_allclose(out[f"{features.TEMPERATURE}_min"], [1, 60, 1])
    np.testing.assert_allclose(out[f"{features.TEMPERATURE}_max"], [90, 181, 1])
    np.testing.assert_allclose(out["Weighted Population"], [2021, 2021, 2022])
    # Months of 30.4375 days: 31 days of January and 30 of February, then 29 of March.
    np.testing.assert_allclose(out["frac_winter"], [61 / 90, 0, 1])
    np.testing.assert_allclose(out["frac_spring"], [29 / 90, 92 / 122, 0])
    np.testing.assert_allclose(out[features.PROFILE_SHARE], [90 / 365, 122 / 365, 1 / 365])
    # The month the whole period starts in: July 2020, March 2021, January 2021.
    assert out["Day Ahead Price [EUR/kWh]"].tolist() == [30, 38, 36]
    # The dates stay as recorded.
    pd.testing.assert_series_equal(out["Start Date"], inputs["df"]["Start Date"])
    assert out[config.LOCATION_NUMBER].tolist() == [0, 1, 0]


def test_full_period_keeps_the_recorded_lengths(inputs):
    out = features.enrich_full_period(**inputs)
    pd.testing.assert_series_equal(out["Periodlength (days)"],
                                   inputs["df"]["Periodlength (days)"])
    np.testing.assert_allclose(out["balanced_per_day"], [900 / 273, 900 / 121, 900 / 364])
    assert features.PROFILE_SHARE not in out


def test_household_profile_is_dynamised(tmp_path, monkeypatch):
    columns = [f"{s}_{d}" for s in ("Winter", "Summer", "Transition")
               for d in ("Saturday", "Sunday", "WorkingDay")]
    path = tmp_path / "profile.csv"
    pd.DataFrame([[f"{i}", *[1000] * 9] for i in range(96)],
                 columns=["Time", *columns]).to_csv(path, sep=";", index=False)
    monkeypatch.setattr(sources, "HOUSEHOLD_PROFILE", path)
    energy = sources.household_profile().set_index("DateTime")[sources.PROFILE_ENERGY]
    # 1 kW all day is 24 kWh; the factor is 1.2420 on day 1 and 0.7959 on day 182.
    assert energy["2021-01-01"] == pytest.approx(24 * 1.2420)
    assert energy["2021-07-01"] == pytest.approx(24 * 0.7959)


def test_degree_days_and_their_ratio(inputs):
    # 5 °C from January to March, 10 °C from April to June, 20 °C afterwards: 10, 5 and 0
    # degree days a day.
    month = DAYS.dt.month
    inputs["weather"][f"{features.TEMPERATURE}_mean"] = np.select(
        [month <= 3, month <= 6], [5.0, 10.0], 20.0)
    # A previous period within the summer has none.
    inputs["df"].loc[2, ["End Date_prev", "Prev_Periodlength (days)"]] = [
        pd.Timestamp("2020-08-31"), 30]
    out = features.enrich(**inputs, profile=PROFILE)

    # 1 January to 31 March 2021; 31 days of March and 91 from April to June 2021; 1 January.
    current = [10, (31 * 10 + 91 * 5) / 122, 10]
    # 91 days to March and 91 to June 2020; January and February 2021.
    np.testing.assert_allclose(out[features.DEGREE_DAYS], current)
    np.testing.assert_allclose(out[features.DEGREE_DAYS_RATIO],
                               [10 / 7.5, current[1] / 10, 1])
