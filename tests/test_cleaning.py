"""The comparison of the analysed records with those that have no preceding period."""

import numpy as np
import pandas as pd
import pytest

from readiness import cleaning, config


def records() -> pd.DataFrame:
    # Location a: three periods in a row. Location b: its first period ends in 2020.
    # Location c: a first period in 2018, outside the study.
    return cleaning.attach_previous_period(cleaning.add_settled_quantity_and_length(
        pd.DataFrame({
            config.LOCATION: ["a", "a", "a", "b", "c"],
            "Start Date": pd.to_datetime(["2017-12-31", "2019-01-01", "2020-01-01",
                                          "2020-03-01", "2018-01-01"]),
            "End Date": pd.to_datetime(["2018-12-31", "2019-12-31", "2020-04-09",
                                        "2020-03-10", "2018-12-31"]),
            config.METERED: [100.0, 365.0, 100.0, 50.0, 10.0],
            config.ALLOCATED: [100.0, 365.0, 200.0, 25.0, 10.0]})))


def test_records_with_and_without_a_preceding_period():
    table = cleaning.compare_by_previous_period(records())
    total = table[table["Settlement year"] == "All years"].set_index("Preceding period")

    assert total["Records"].to_dict() == {True: 2, False: 1}
    # 365 days in 2019 and 100 days in 2020; ten days of location b.
    assert total.loc[True, "Mean metered quantity per day [kWh]"] == pytest.approx(1.0)
    assert total.loc[False, "Median metered quantity per day [kWh]"] == pytest.approx(5.0)
    assert total.loc[False, "Volume deviation of the allocation [%]"] == pytest.approx(-50)
    np.testing.assert_allclose(total["WAPE of the allocation [%]"], [100 * 100 / 465, 50])
    assert set(table["Settlement year"]) == {"All years", 2019, 2020}


def test_load_profile_classes_are_shares_of_the_known_records(monkeypatch):
    monkeypatch.setattr("readiness.strata.SMALLEST_CLASS", 1)
    register = pd.DataFrame({config.LOCATION: ["a"], "Profile": ["X"]})
    table = cleaning.compare_by_previous_period(records(), register)
    total = table[table["Settlement year"] == "All years"].set_index("Preceding period")
    assert total["Records in the register [%]"].to_dict() == {True: 100, False: 0}
    assert total.loc[True, "Class 1 [%]"] == 100
