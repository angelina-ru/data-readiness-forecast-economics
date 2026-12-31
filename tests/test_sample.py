"""The description of the analysed sample."""

import pandas as pd
import pytest

from readiness import config, sample
from readiness.cleaning import PERIOD_DAYS


def test_locations_present_in_all_years_are_counted_by_year():
    first, *others = config.YEARS
    years = {
        "a": [first, *others],              # one record in every year
        "b": [first, first, *others],       # two records in one year
        "c": [first, first, *others[:-1]],  # as many records as years, one year missing
        "d": [first, *others, others[-1]],  # two records in the last year
    }
    study = pd.DataFrame([(location, year) for location, ends in years.items() for year in ends],
                         columns=[config.LOCATION, "EndYear"])
    study = study.assign(**{config.METERED: 100.0, PERIOD_DAYS: 365})

    table = sample.distributions(study).set_index("Statistic")
    assert table.loc["Locations present in all five years", "Value"] == pytest.approx(75)
