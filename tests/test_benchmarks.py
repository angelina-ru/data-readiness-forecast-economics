"""The simple forecasts and the error measures on tables small enough to check by hand."""

import numpy as np
import pandas as pd
import pytest

from readiness import benchmarks, config, evaluation, metrics


@pytest.fixture
def table() -> pd.DataFrame:
    """Two records in each study year; the metered quantity is 100 + 0.5 * allocation, and
    in the last year 150 more."""
    year = np.repeat(config.YEARS, 2)
    allocation = np.arange(1, len(year) + 1) * 1000.0
    return pd.DataFrame({
        "EndYear": year,
        "Start Date": pd.to_datetime([f"{y}-01-01" for y in year]),
        "End Date": pd.to_datetime([f"{y}-12-31" for y in year]),
        config.ALLOCATED: allocation,
        config.METERED: 100 + 0.5 * allocation + 150.0 * (year == config.YEARS[-1]),
        config.LOCATION_NUMBER: np.tile([0, 1], len(config.YEARS)),
        f"Prev_{config.METERED}": 730.0,
        "prev_billing_per_day": 2.0,
        "Periodlength (days)": 100,
    }, index=np.arange(50, 50 + len(year)))


def forecast(out: pd.DataFrame, model: str, year: int) -> np.ndarray:
    return out.query("Model == @model and Fold == @year")["Predicted [kWh]"].to_numpy()


def test_benchmarks_of_the_held_out_year(table):
    out = benchmarks.predictions(table, "loyo")
    assert set(out["Model"]) == set(benchmarks.NAMES)
    assert forecast(out, benchmarks.PERSISTENCE, 2020) == pytest.approx([730, 730])
    assert forecast(out, benchmarks.PERSISTENCE_BY_LENGTH, 2020) == pytest.approx([200, 200])
    # The last year is not in its own training years, which lie on the line.
    held_out = table[table["EndYear"] == config.YEARS[-1]]
    assert forecast(out, benchmarks.RECALIBRATED, config.YEARS[-1]) == pytest.approx(
        100 + 0.5 * held_out[config.ALLOCATED].to_numpy())


def test_recalibration_on_earlier_years_only(table):
    earlier = benchmarks.predictions(table, "expanding")
    assert set(earlier["Model"]) == {benchmarks.RECALIBRATED}
    assert sorted(earlier["Fold"].unique()) == list(config.YEARS[1:])
    # The deviating last year must not reach the forecast of an earlier one.
    allocation = table.loc[table["EndYear"] == 2020, config.ALLOCATED].to_numpy()
    assert forecast(earlier, benchmarks.RECALIBRATED, 2020) == pytest.approx(
        100 + 0.5 * allocation)
    all_years = benchmarks.predictions(table, "loyo")
    assert forecast(all_years, benchmarks.RECALIBRATED, 2020) != pytest.approx(
        100 + 0.5 * allocation)


def test_recalibration_is_not_negative():
    train = pd.DataFrame({config.ALLOCATED: [100.0, 200.0], config.METERED: [0.0, 100.0]})
    test = pd.DataFrame({config.ALLOCATED: [10.0, 300.0]})
    assert benchmarks.recalibrate(train, test) == pytest.approx([0.0, 200.0])


def test_portfolio_measures():
    actual, forecast_, reference = [100, 300], [130, 290], [150, 300]
    scores = metrics.evaluate(actual, forecast_, reference)
    assert scores["WAPE"] == pytest.approx(100 * 40 / 400)
    assert scores["VolumeDeviation"] == pytest.approx(100 * 20 / 400)
    assert scores["SkillRMSE"] == pytest.approx(1 - np.sqrt(1000 / 2500))
    assert scores["SkillMSE"] == pytest.approx(1 - 1000 / 2500)


def test_volume_deviation_of_all_years_together(table):
    out = benchmarks.predictions(table, "loyo")
    rows = pd.DataFrame(evaluation.unit_rows(out, 0, "benchmark", set()))
    summary = evaluation.summarise(rows).set_index("Model")
    metered = table[config.METERED].sum()
    assert summary.loc[benchmarks.PERSISTENCE, "VolumeDeviation"] == pytest.approx(
        100 * (730 * len(table) / metered - 1))
    assert summary.loc["Baseline", "VolumeDeviation"] == pytest.approx(
        100 * (table[config.ALLOCATED].sum() / metered - 1))
