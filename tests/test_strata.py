"""The groups of records, their match with the stored predictions, and the anonymous table
of load profile classes."""

import numpy as np
import pandas as pd
import pytest

from readiness import config, features, inference, strata


@pytest.fixture
def table() -> pd.DataFrame:
    """Twenty records in two years, the metered quantity always 100 above the allocation."""
    count = 20
    allocation = 100.0 * np.arange(1, count + 1)
    year = np.repeat([2019, 2020], count // 2)
    return pd.DataFrame({
        "EndYear": year,
        "Start Date": pd.to_datetime([f"{y - 1}-07-01" for y in year]),
        "End Date": pd.to_datetime([f"{y}-06-30" for y in year]),
        "Periodlength (days)": 181,
        config.ALLOCATED: allocation, config.METERED: allocation + 100,
        features.PROFILE_SHARE: 0.5,
        config.LOCATION: 100 + np.arange(count) % 10,
        config.LOCATION_NUMBER: np.arange(count) % 10,
    })


def stored(table: pd.DataFrame, factor: float = 1.0) -> pd.DataFrame:
    """Predictions as the store returns them, `factor` times the error of the allocation."""
    return pd.DataFrame({
        "Model": "LGBM", "Fold": table["EndYear"], "Seed": config.RANDOM_SEED,
        config.LOCATION_NUMBER: table[config.LOCATION_NUMBER],
        config.ALLOCATED: table[config.ALLOCATED],
        "Actual [kWh]": table[config.METERED],
        "Predicted [kWh]": table[config.METERED] - 100 * factor})


@pytest.mark.parametrize("start, end, expected", [
    ("2019-02-01", "2020-01-31", "0 to 0.25"),               # 31 of 365 days
    ("2019-07-01", "2020-06-30", "0.25 to 0.5"),             # 182 of 366
    ("2019-06-01", "2020-08-31", "0.5 to 0.75"),             # 244 of 458
    ("2019-12-01", "2020-11-30", "0.75 to 0.95"),            # 335 of 366
    ("2019-12-31", "2020-12-30", "0.95 or more, whole year"),
    ("2020-03-01", "2020-06-30", "0.95 or more, shorter"),
])
def test_coverage_by_hand(start, end, expected):
    df = pd.DataFrame({"Start Date": pd.to_datetime([start]), "End Date": pd.to_datetime([end])})
    assert strata.coverage_classes(df)[0] == expected


def test_size_is_the_allocation_of_a_whole_year(table):
    # Halving the period halves the allocated quantity, not the size of the customer.
    table.loc[0, [config.ALLOCATED, features.PROFILE_SHARE]] /= 2
    size = strata.size_classes(table)
    assert list(size.categories)[0] == "up to 960 kWh"
    assert size.codes.tolist() == [*np.repeat(range(5), 4)[:-1], 5]


def test_every_record_is_in_one_class_of_each_grouping(table):
    labelled = strata.attach(stored(table), strata.classes(table))
    errors = strata.errors_by_class(labelled, ("main", "loyo", 1, "with"))
    whole = inference.location_errors(labelled)
    for grouping in (strata.SIZE, strata.COVERAGE):
        parts = [part for key, part in errors.items() if key[0] == grouping]
        pd.testing.assert_frame_equal(inference.over_years(parts), whole)


def test_skill_by_class(table):
    labelled = strata.attach(stored(table, factor=0.8), strata.classes(table))
    skill = strata.skill_by_class(
        strata.errors_by_class(labelled, ("main", "loyo", 1, "with")))
    assert skill["SkillMAE"].to_numpy() == pytest.approx(0.2)
    assert (skill["Years above zero"] == skill["Number of years"]).all()
    # The contributions of the classes add up to the skill over all records.
    assert skill.groupby("Grouping")["Contribution to the skill"].sum().to_numpy() == (
        pytest.approx(0.2))


def test_predictions_in_another_order_are_refused(table):
    with pytest.raises(ValueError, match="order of the features"):
        strata.attach(stored(table.iloc[::-1]), strata.classes(table))


def test_load_profile_classes_carry_no_abbreviation(table, monkeypatch):
    monkeypatch.setattr(strata, "SMALLEST_CLASS", 2)
    register = pd.DataFrame({
        config.LOCATION: [str(100 + i) for i in range(9)],
        "Profile": ["XX1"] * 5 + ["YY2"] * 3 + ["ZZ3"]})
    labels = strata.classes(table)
    labels[strata.PROFILE], names = strata.profile_classes(table, register)
    out = strata.describe(table, labels).query("Grouping == @strata.PROFILE")
    assert out["Class"].tolist() == ["Class 1", "Class 2", "Other classes",
                                     "Not in the register"]
    assert out["Locations"].tolist() == [5, 3, 1, 1]
    assert out["Locations [%]"].sum() == pytest.approx(100)
    assert out["Metered volume [%]"].sum() == pytest.approx(100)
    assert names == {"Class 1": "XX1", "Class 2": "YY2"}
    assert not out.astype(str).apply(lambda c: c.str.contains("XX1|YY2|ZZ3")).any().any()
