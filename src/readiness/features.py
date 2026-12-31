"""Deterministic features of each settlement record.

Quantities per day, weather over the period, the day-ahead price of the month the period
starts in, regional statistics weighted by the period's overlap with each year, calendar
shares and the period's share of the household profile. No feature uses information beyond
the record and the external tables, and every join is a left join, so no feature changes the
sample.

The features describe the effective period (`periods.effective_start`), the part of a period
its quantities refer to. The day-ahead price is the exception: it stands for the price level
when the supply began. `enrich_full_period` builds the features over the whole period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, periods
from .sources import PROFILE_ENERGY

SEASONS = {
    "winter": (12, 1, 2),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
    "autumn": (9, 10, 11),
}

TEMPERATURE = "Temperature (°C)"

# Minutes of sunshine per day in the daily table; averaged over a period.
SUNSHINE_SOURCE = "Sunshine Duration (min)_sum"

SUNSHINE = "Sunshine Duration (min/day)"

# Share of the year's energy that the household profile puts into the period.
PROFILE_SHARE = "profile_share"

# Heating degree days: how far the daily mean temperature lies below the base, in °C.
HEATING_BASE = 15.0
DEGREE_DAYS = "heating_degree_days_per_day"
DEGREE_DAYS_RATIO = "heating_degree_days_ratio"

# Load profile class of a location the register does not cover.
UNKNOWN_PROFILE = "unknown"


def _days(dates) -> np.ndarray:
    return (pd.to_datetime(dates) - pd.Timestamp("1970-01-01")).dt.days.to_numpy()


def daily_series(dates: pd.Series, values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Day numbers and values of a daily series, sorted by day."""
    day = _days(dates)
    order = np.argsort(day)
    return day[order], values.to_numpy(float)[order]


def _bounds(day: np.ndarray, start: pd.Series, end: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Positions of each record's first and one past its last day, both ends included."""
    return (np.searchsorted(day, _days(start), "left"),
            np.searchsorted(day, _days(end), "right"))


def mean_and_std(day: np.ndarray, values: np.ndarray, start: pd.Series,
                 end: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sample standard deviation over each record's days; missing days are skipped.

    Computed from cumulative sums of the values and their squares. The standard deviation is
    missing for ranges with fewer than two days.
    """
    a, b = _bounds(day, start, end)
    finite = np.nan_to_num(values)
    present = (~np.isnan(values)).astype(float)
    cum = np.concatenate([[0.0], np.cumsum(finite)])
    cum_sq = np.concatenate([[0.0], np.cumsum(finite ** 2)])
    cum_n = np.concatenate([[0.0], np.cumsum(present)])

    count = cum_n[b] - cum_n[a]
    mean = np.where(count > 0, (cum[b] - cum[a]) / np.maximum(count, 1), np.nan)
    var = np.where(
        count > 1,
        (cum_sq[b] - cum_sq[a] - count * mean ** 2) / np.maximum(count - 1, 1),
        np.nan,
    )
    return mean, np.sqrt(np.maximum(var, 0.0))


def extreme(day: np.ndarray, values: np.ndarray, start: pd.Series, end: pd.Series,
            which: str) -> np.ndarray:
    """Maximum ("max") or minimum ("min") over each record's days; missing days are skipped."""
    a, b = _bounds(day, start, end)
    reduce = np.nanmax if which == "max" else np.nanmin
    out = np.full(len(a), np.nan)
    for i, (low, high) in enumerate(zip(a, b)):
        part = values[low:high]
        if not np.isnan(part).all():
            out[i] = reduce(part)
    return out


def add_weather(df: pd.DataFrame, weather: pd.DataFrame, start: pd.Series) -> pd.DataFrame:
    """Temperature and sunshine from `start` to the end date, from the daily weather."""
    out = df.copy()
    end = out["End Date"]

    # Mean and spread of the daily mean temperature, not of individual readings.
    day, values = daily_series(weather["DateTime"], weather[f"{TEMPERATURE}_mean"])
    out[f"{TEMPERATURE}_mean"], out[f"{TEMPERATURE}_std"] = mean_and_std(day, values, start, end)
    day, values = daily_series(weather["DateTime"], weather[f"{TEMPERATURE}_max"])
    out[f"{TEMPERATURE}_max"] = extreme(day, values, start, end, "max")
    day, values = daily_series(weather["DateTime"], weather[f"{TEMPERATURE}_min"])
    out[f"{TEMPERATURE}_min"] = extreme(day, values, start, end, "min")
    # Mean daily sunshine, so the feature does not grow with the length of the period.
    day, values = daily_series(weather["DateTime"], weather[SUNSHINE_SOURCE])
    out[SUNSHINE] = mean_and_std(day, values, start, end)[0]
    return out


def add_load_profile(df: pd.DataFrame, clearing: pd.DataFrame) -> pd.DataFrame:
    """Attach the load profile class of each market location, "unknown" where the register
    has none. Not used by `enrich`.

    The register covers the last two study years only: requiring an entry would remove 8.5 % of
    the first study year and almost none of the last. A location keeps its first class.
    """
    profiles = clearing.drop_duplicates(subset=["MaLo"], keep="first")[["MaLo", "Profile"]]
    out = df.merge(profiles, on="MaLo", how="left")
    # Plain strings: the register's categorical has no level for the added rows.
    out["Profile"] = out["Profile"].astype("object").fillna(UNKNOWN_PROFILE)
    return out


def with_lengths(df: pd.DataFrame, start: pd.Series,
                 previous_start: pd.Series) -> pd.DataFrame:
    """The lengths of the current and the previous period counted from the given starts. The
    dates stay as recorded."""
    out = df.copy()
    out["Periodlength (days)"] = periods.days(start, out["End Date"])
    out["Prev_Periodlength (days)"] = periods.days(previous_start, out["End Date_prev"])
    return out


def previous_effective_start(df: pd.DataFrame) -> pd.Series:
    """Start of the effective part of the previous period; its recorded length is the end
    minus the start date."""
    previous_end = df["End Date_prev"]
    previous_start = previous_end - pd.to_timedelta(df["Prev_Periodlength (days)"], unit="D")
    return periods.effective_start(previous_start, previous_end)


def add_daily_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Quantities per day of the period, current and previous, since periods differ in length."""
    out = df.copy()
    out["balanced_per_day"] = out["Balanced Amount [kWh]"] / out["Periodlength (days)"]
    out["prev_balanced_per_day"] = (
        out["Prev_Balanced Amount [kWh]"] / out["Prev_Periodlength (days)"]
    )
    out["prev_billing_per_day"] = (
        out["Prev_Billing/Consumed Amount [kWh]"] / out["Prev_Periodlength (days)"]
    )
    out["prev_esq_per_day"] = (
        out["Prev_Computed ESQ Amount [kWh]"] / out["Prev_Periodlength (days)"]
    )
    return out


def add_market_price(df: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Attach the day-ahead price of the month in which the period starts."""
    key = prices.copy()
    key["Month"] = key["Month"].astype(str).str.strip()
    out = df.copy()
    out["_month"] = out["Start Date"].dt.strftime("%b %y")
    out = out.merge(key, left_on="_month", right_on="Month", how="left")
    return out.drop(columns=["_month", "Month"], errors="ignore")


def add_regional_statistics(df: pd.DataFrame, statistics: pd.DataFrame,
                            start: pd.Series) -> pd.DataFrame:
    """Every column of the annual statistics, weighted by the share of the days from `start`
    to the end date in each year.
    """
    values = statistics.set_index("Year")
    columns = [c for c in values.columns if c != "Year"]

    end = df["End Date"]
    total_days = periods.days(start, end)
    out = df.copy()
    weighted = {c: np.zeros(len(df)) for c in columns}

    for year in sorted(values.index):
        year_start = pd.Timestamp(year=int(year), month=1, day=1)
        year_end = pd.Timestamp(year=int(year), month=12, day=31)
        overlap = (end.clip(upper=year_end) - start.clip(lower=year_start)).dt.days + 1
        share = overlap.clip(lower=0) / total_days
        for c in columns:
            weighted[c] += share * float(values.loc[year, c])

    for c in columns:
        out[f"Weighted {c}"] = weighted[c]
    return out


def add_calendar(df: pd.DataFrame, start: pd.Series) -> pd.DataFrame:
    """Share of the days from `start` to the end date in each season, and the month and year
    of the end date."""
    out = df.copy()
    start_month = start.dt.month.to_numpy()
    length = periods.days(start, out["End Date"]).to_numpy()

    # The month of each day is approximated from the start month and 30.4375 days per
    # month, so a day near the turn of a month can be counted in its neighbour.
    max_len = int(length.max())
    offsets = np.arange(max_len)
    day_month = ((start_month[:, None] - 1 + (offsets[None, :] // 30.4375)) % 12 + 1)
    valid = offsets[None, :] < length[:, None]

    for name, months in SEASONS.items():
        hit = np.isin(day_month, months) & valid
        out[f"frac_{name}"] = hit.sum(axis=1) / length

    out["Month"] = out["End Date"].dt.strftime("%b")
    out["Year"] = out["End Date"].dt.year
    return out


def add_profile_share(df: pd.DataFrame, profile: pd.DataFrame,
                      start: pd.Series) -> pd.DataFrame:
    """Share of the year's energy that the household profile puts between `start` and the
    end date, both in the same year."""
    out = df.copy()
    day, energy = daily_series(profile["DateTime"], profile[PROFILE_ENERGY])
    a, b = _bounds(day, start, out["End Date"])
    cum = np.concatenate([[0.0], np.cumsum(energy)])
    year = profile["DateTime"].dt.year
    annual = out["End Date"].dt.year.map(profile.groupby(year)[PROFILE_ENERGY].sum())
    out[PROFILE_SHARE] = (cum[b] - cum[a]) / annual
    return out


def add_degree_days(df: pd.DataFrame, weather: pd.DataFrame,
                    start: pd.Series, previous_start: pd.Series) -> pd.DataFrame:
    """Heating degree days per day between `start` and the end date, and their ratio to
    those per day between `previous_start` and the end of the previous period.

    Without degree days in the previous period the ratio is one: a period without heating
    gives no basis for a correction.
    """
    out = df.copy()
    degree_days = (HEATING_BASE - weather[f"{TEMPERATURE}_mean"]).clip(lower=0)
    day, values = daily_series(weather["DateTime"], degree_days)
    current = mean_and_std(day, values, start, out["End Date"])[0]
    previous = mean_and_std(day, values, previous_start, out["End Date_prev"])[0]
    out[DEGREE_DAYS] = current
    out[DEGREE_DAYS_RATIO] = np.where(
        previous > 0, current / np.where(previous > 0, previous, 1.0), 1.0)
    return out


def _add_all(df: pd.DataFrame, weather: pd.DataFrame, prices: pd.DataFrame,
             statistics: pd.DataFrame, start: pd.Series) -> pd.DataFrame:
    """Every feature over the period from `start` to the end date. The locations are numbered
    in the order of the table, so a number says nothing about the location's identifier."""
    out = add_daily_rates(df)
    out = add_market_price(out, prices)
    out = add_regional_statistics(out, statistics, start)
    out = add_weather(out, weather, start)
    out = add_calendar(out, start)
    out[config.LOCATION_NUMBER] = pd.factorize(out[config.LOCATION])[0]
    return out


def enrich(
    df: pd.DataFrame,
    weather: pd.DataFrame,
    prices: pd.DataFrame,
    statistics: pd.DataFrame,
    profile: pd.DataFrame,
) -> pd.DataFrame:
    """Every feature of both stages for every record, over its effective period. Left joins
    only, so the sample stays the same; postal codes and the load profile class are not used.
    """
    df = df.reset_index(drop=True)
    start = periods.effective_start(df["Start Date"], df["End Date"])
    previous_start = previous_effective_start(df)
    df = with_lengths(df, start, previous_start)
    out = _add_all(df, weather, prices, statistics, start)
    out = add_degree_days(out, weather, start, previous_start)
    return add_profile_share(out, profile, start)


def enrich_full_period(df: pd.DataFrame, weather: pd.DataFrame, prices: pd.DataFrame,
                       statistics: pd.DataFrame) -> pd.DataFrame:
    """The same features over the whole settlement period, without the profile share and
    the degree days: the control for the choice of the period."""
    df = df.reset_index(drop=True)
    return _add_all(df, weather, prices, statistics, df["Start Date"])
