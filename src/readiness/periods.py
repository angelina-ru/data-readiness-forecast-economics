"""The part of a settlement period that its quantities refer to.

The metered and the allocated quantity of a record cover its period only from 1 January of
the year it ends in; the start and end dates describe the whole period between two readings.
"""

from __future__ import annotations

import pandas as pd


def effective_start(start: pd.Series, end: pd.Series) -> pd.Series:
    """The later of the start date and 1 January of the year the period ends in."""
    new_year = end.dt.to_period("Y").dt.start_time
    return start.where(start > new_year, new_year)


def days(start: pd.Series, end: pd.Series) -> pd.Series:
    """Days from start to end, both included, so a period read on 1 January has one day."""
    return (end - start).dt.days + 1
