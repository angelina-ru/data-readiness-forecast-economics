"""The purchase window counts from the start of the delivery a record holds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from readiness import config, prices, procurement


def month(label: str) -> int:
    stamp = pd.Timestamp(label)
    return stamp.year * 12 + stamp.month - 1


@pytest.fixture
def records() -> pd.DataFrame:
    """A period that began in the year before its reading, and one within a year."""
    return pd.DataFrame({
        "Start Date": pd.to_datetime(["2021-05-15", "2022-03-10"]),
        "End Date": pd.to_datetime(["2022-05-14", "2022-11-30"]),
        "EndYear": [2022, 2022],
        config.METERED: [100.0, 200.0], config.ALLOCATED: [110.0, 190.0]})


@pytest.fixture
def quotes(monkeypatch) -> pd.Series:
    """Each month is quoted at its own number, so that a mean price names its months."""
    months = np.arange(month("2017-01"), month("2023-12") + 1)
    series = pd.Series(months.astype(float), index=months)
    monkeypatch.setattr(prices, "monthly_quotes", lambda fill="none": series)
    monkeypatch.setattr(prices, "second_year_quotes", lambda: pd.Series(dtype=float))
    monkeypatch.setattr(prices, "settlement_price", lambda end: np.zeros(len(end)))
    return series


# 21 to 4 months before 1 January 2022, and before 10 March 2022 from the first full month.
EXPECTED = [np.mean([month("2020-04"), month("2021-09")]),
            np.mean([month("2020-07"), month("2021-11")])]


def test_reference_price_counts_from_the_effective_start(records, quotes):
    priced = prices.attach_prices(records)
    np.testing.assert_allclose(priced["Forward Price [EUR/kWh]"], EXPECTED)


def test_every_schedule_counts_from_the_effective_start(records, quotes):
    study = procurement.study_records(records)
    by_schedule = procurement.procurement_by_schedule(study)
    np.testing.assert_allclose(by_schedule[prices.REFERENCE_SCHEDULE], EXPECTED)
    later = by_schedule["window shifted later, 18 to 1"]
    assert later[0] == np.mean([month("2020-07"), month("2021-12")])


def test_reach_of_the_gap_counts_from_the_effective_start(records, quotes, monkeypatch):
    # The first window closes in September 2021, the second in November 2021.
    gap = [month("2021-10"), month("2021-11")]
    monkeypatch.setattr(procurement, "quote_gap", lambda: (
        gap, pd.Timestamp("2021-09-30"), pd.Timestamp("2021-12-01")))
    summary, _ = procurement.gap_coverage(procurement.study_records(records))
    assert summary["Records whose window reaches the gap"].iloc[0] == 1


def test_years_are_left_out_of_the_sum():
    by_year = pd.DataFrame({"Schedule": "a", "Year": [2021, 2022, 2023],
                            "Contribution [million EUR]": [1.0, -4.0, -2.0]})
    table = procurement.regret_without_years(by_year)
    assert dict(zip(table["Years left out"], table["Difference [million EUR]"])) == {
        "none": -5.0, "2021": -6.0, "2022": -1.0, "2023": -3.0, "2022 and 2023": 1.0}


def test_the_bridge_lies_between_its_two_ends(monkeypatch):
    # One quote a day at 1 before and 3 after two months without a quote.
    quoted = pd.concat([
        pd.Series(1.0, index=pd.bdate_range("2017-01-02", "2021-12-31")),
        pd.Series(3.0, index=pd.bdate_range("2022-03-01", "2023-12-29"))])
    monkeypatch.setattr(prices, "daily_quotes", lambda fill="none": (
        prices._bridge_gaps(quoted) if fill == "interpolate" else quoted))
    monkeypatch.setattr(prices, "second_year_quotes", lambda: pd.Series(dtype=float))
    monkeypatch.setattr(prices, "settlement_price", lambda end: np.zeros(len(end)))
    df = procurement.study_records(pd.DataFrame({
        "Start Date": pd.to_datetime(["2021-05-15", "2022-05-15"]),
        "End Date": pd.to_datetime(["2022-05-14", "2023-05-14"]), "EndYear": [2022, 2023],
        config.METERED: [0.0, 0.0], config.ALLOCATED: [1e6, 1e6]}))
    bounds = procurement.gap_bounds(df).set_index("Year")

    # 2022 buys April 2020 to September 2021, before the gap. 2023 buys April 2021 to
    # September 2022: nine months at 1, two without a quote, seven at 3.
    np.testing.assert_allclose(bounds.loc[2022], 1.0)
    low, high = (9 + 2 * 1 + 7 * 3) / 18, (9 + 2 * 3 + 7 * 3) / 18
    np.testing.assert_allclose(bounds.loc[2023].iloc[1:], [low, high])
    assert low < bounds.loc[2023].iloc[0] < high
    np.testing.assert_allclose(bounds.loc["All years"].iloc[1:], [1 + low, 1 + high])


def test_length_of_the_purchase_window(monkeypatch):
    monkeypatch.setattr(prices, "settlement_price", lambda end: np.zeros(len(end)))
    # Two deliveries start on 1 January, one of them because the period began earlier.
    df = procurement.study_records(pd.DataFrame({
        "Start Date": pd.to_datetime(["2020-01-01", "2019-06-15", "2020-03-10"]),
        "End Date": pd.to_datetime(["2020-12-31", "2020-06-14", "2020-12-31"]),
        "EndYear": 2020, config.METERED: 1.0, config.ALLOCATED: 1.0}))
    length = procurement.window_length(df).set_index("Monthly quotes in the window")
    assert length["Records"].to_dict() == {17: 1, 18: 2}
    assert length["Share [%]"].sum() == pytest.approx(100)


def test_a_series_without_a_gap_reports_none(quotes):
    assert procurement.quote_gap() is None


def test_the_quotes_read_from_the_charts(monkeypatch):
    path = config.REPO_ROOT / "data" / "front_year_base_quotes.csv"
    if not path.is_file():
        pytest.skip("the quotes are not part of the repository")
    monkeypatch.setattr(prices.sources, "FORWARD_QUOTES", path)
    daily = 1000 * prices.daily_quotes()
    # Annual means printed in the monitoring reports of the Federal Network Agency.
    printed = {2017: 32.38, 2018: 43.84, 2019: 47.82, 2020: 40.17, 2021: 88.42,
               2022: 298.86, 2023: 137.51}
    means = daily.groupby(daily.index.year).mean()
    np.testing.assert_allclose(means[list(printed)], list(printed.values()), rtol=0.01)
    assert procurement.quote_gap() is None


def test_a_tranche_is_priced_with_the_future_of_its_delivery_year():
    months = np.arange(month("2020-01"), month("2022-12") + 1)
    front = pd.Series(1.0, index=months)
    second = pd.Series(5.0, index=np.arange(month("2021-01"), month("2021-12") + 1))
    start = pd.Series(pd.to_datetime(["2023-01-01", "2022-01-01"]))
    price = prices.procurement_price(start, front, second_year=second,
                                     **prices.SCHEDULES[prices.REFERENCE_SCHEDULE])
    # Delivery 2023 buys nine of its 18 tranches in 2021. Delivery 2022 buys in 2020, for
    # which there is no second-year quote, and in 2021, when its future is the next year's.
    np.testing.assert_allclose(price, [3.0, 1.0])


def test_the_second_year_quotes_read_from_the_charts(monkeypatch):
    path = config.REPO_ROOT / "data" / "second_year_base_quotes.csv"
    if not path.is_file():
        pytest.skip("the quotes are not part of the repository")
    monkeypatch.setattr(prices.sources, "SECOND_YEAR_QUOTES", path)
    monthly = prices.second_year_quotes()
    assert set(monthly.index // 12) == {2017, 2018, 2019, 2021}
    assert month("2021-12") in monthly.index
