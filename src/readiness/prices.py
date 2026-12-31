"""The two prices of the cost model: settlement price and procurement price, in EUR/kWh.

The settlement price is the published monthly price of the month a period ends in. The
procurement price is the mean of the monthly means of the forward quotes over a purchase
window before the delivery starts; the reference schedule buys equal tranches from 21 to 4
months ahead. A tranche bought two calendar years before the delivery is priced with the
future for that delivery year, any other with the future for the next year. The delivery starts with the effective period (`periods.effective_start`),
because a record holds only the quantity from there to the reading.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config, io, periods, sources

# Purchase schedules, in months before the delivery starts. "front" weights the
# earliest month most, falling linearly to a tenth of it.
SCHEDULES = {
    "monthly, equal, 21 to 4 months ahead": dict(lead=4, window=21, weighting="equal"),
    "front-loaded": dict(lead=4, window=21, weighting="front"),
    "window shifted earlier, 24 to 7": dict(lead=7, window=24, weighting="equal"),
    "window shifted later, 18 to 1": dict(lead=1, window=18, weighting="equal"),
}
REFERENCE_SCHEDULE = "monthly, equal, 21 to 4 months ahead"

ENGLISH_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
GERMAN_MONTHS = {"Mrz": 3, "Mai": 5, "Okt": 10, "Dez": 12}
BRIDGE_AFTER_DAYS = 30    # longer interruptions of the quotes are bridged; see daily_quotes


def month_index(dates: pd.Series) -> np.ndarray:
    """Months since year zero, so that windows become integer ranges."""
    d = pd.to_datetime(dates)
    return (d.dt.year * 12 + d.dt.month - 1).to_numpy()


# Settlement price

def settlement_prices() -> pd.Series:
    """Published settlement price per month, indexed by month index.

    Months are labelled like "Jan 14"; German abbreviations are read as well.
    """
    df = pd.read_csv(io.SETTLEMENT_PRICES)
    label, price = df.columns[0], df.columns[1]
    months = {m: i for i, m in enumerate(ENGLISH_MONTHS, start=1)} | GERMAN_MONTHS

    parts = df[label].str.strip().str.split(expand=True)
    month = parts[0].map(months)
    if month.isna().any():
        raise ValueError(f"unparsed month labels in {io.SETTLEMENT_PRICES.name}: "
                         f"{sorted(parts.loc[month.isna(), 0].unique())}")
    year = 2000 + parts[1].astype(int)
    out = pd.Series(df[price].to_numpy(float), index=(year * 12 + month - 1).to_numpy())
    return out.sort_index()


def settlement_price(end_dates: pd.Series) -> np.ndarray:
    """The settlement price of the month each period ends in."""
    end_month = month_index(end_dates)
    price = settlement_prices().reindex(end_month).to_numpy()
    if np.isnan(price).any():
        raise ValueError(f"no settlement price for month indices "
                         f"{sorted(set(end_month[np.isnan(price)]))[:5]}")
    return price


# Forward quotes and procurement price

def daily_quotes(fill: str = "none") -> pd.Series:
    """Daily forward settlement quotes, EUR/kWh.

    The file is in EUR/MWh with decimal comma and thousands dot, newest first. With
    `fill="interpolate"` every interruption longer than BRIDGE_AFTER_DAYS is bridged on
    weekdays along a straight line between the quotes either side of it. The series read
    from the monitoring reports has none; the invented one of the example has.
    """
    daily = _read_quotes(sources.FORWARD_QUOTES)
    if fill == "interpolate":
        return _bridge_gaps(daily)
    if fill != "none":
        raise ValueError("fill must be 'none' or 'interpolate'")
    return daily


def second_year_quotes() -> pd.Series:
    """Monthly means of the future for the year after next, EUR/kWh, indexed by the month of
    trading. Empty without a file."""
    if not sources.SECOND_YEAR_QUOTES.is_file():
        return pd.Series(dtype=float)
    return monthly_means(_read_quotes(sources.SECOND_YEAR_QUOTES))


def _read_quotes(path: Path) -> pd.Series:
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    date_col, close_col = df.columns[0], df.columns[1]
    close = (df[close_col].astype(str).str.strip()
             .str.replace(".", "", regex=False)
             .str.replace(",", ".", regex=False)
             .replace({"": None, "nan": None})
             .astype(float))
    dates = pd.to_datetime(df[date_col], dayfirst=True)
    return pd.Series((close / 1000.0).to_numpy(), index=dates).dropna().sort_index()


def _bridge_gaps(daily: pd.Series) -> pd.Series:
    breaks = daily.index.to_series().diff().dt.days
    filled = [daily]
    for position in np.flatnonzero(breaks.to_numpy() > BRIDGE_AFTER_DAYS):
        before, after = daily.index[position - 1], daily.index[position]
        weekdays = pd.bdate_range(before, after, inclusive="neither")
        if len(weekdays) == 0:
            continue
        span = (after - before).days
        weight = np.array([(day - before).days / span for day in weekdays])
        filled.append(pd.Series(
            daily.iloc[position - 1] + weight * (daily.iloc[position] - daily.iloc[position - 1]),
            index=weekdays))
    return pd.concat(filled).sort_index()


def monthly_means(daily: pd.Series) -> pd.Series:
    """Mean of the daily quotes per month, indexed by month index; months without a quote
    are absent."""
    month = daily.index.year * 12 + daily.index.month - 1
    return daily.groupby(month).mean().sort_index().dropna()


def monthly_quotes(fill: str = "none") -> pd.Series:
    return monthly_means(daily_quotes(fill))


def window_bounds(start_dates: pd.Series, lead: int = 4,
                  window: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """First and last month of each record's purchase window, as month indices.

    A month is bought at its start, so a window opening after the first of a month begins
    with the following one.
    """
    start = pd.to_datetime(start_dates)
    opening = start - pd.DateOffset(months=window)
    closing = start - pd.DateOffset(months=lead)
    first = month_index(opening) + (opening.dt.day > 1).to_numpy().astype(int)
    return first, month_index(closing)


def procurement_price(start_dates: pd.Series, quotes: pd.Series, lead: int, window: int,
                      weighting: str, missing: str = "skip",
                      second_year: pd.Series | None = None) -> np.ndarray:
    """Weighted mean of the monthly quotes over each record's purchase window.

    `quotes` holds the future for the year after the month of trading, `second_year` the one
    for the year after that. The latter prices the months two calendar years before the
    delivery starts, where it has a quote; `quotes` prices the others. That is the future of
    the delivery year except in two cases: where `second_year` has no quote (2020), and for
    months within the delivery year itself, in which that future is no longer traded.

    Months without a quote are left out of the mean ("skip"), or count with a price of zero
    ("as_zero").
    """
    if missing not in ("skip", "as_zero"):
        raise ValueError("missing must be 'skip' or 'as_zero'")
    first, last = window_bounds(start_dates, lead, window)
    low, high = int(quotes.index.min()), int(quotes.index.max())
    table = np.full(high - low + 2, np.nan)
    table[quotes.index.to_numpy() - low] = quotes.to_numpy()
    matched = table.copy()
    if second_year is not None and len(second_year):
        known = second_year[(second_year.index >= low) & (second_year.index <= high)]
        matched[known.index.to_numpy() - low] = known.to_numpy()
    delivery_year = pd.to_datetime(start_dates).dt.year.to_numpy()

    span = int(np.nanmax(last - first)) + 1
    total, weight_sum, declared = (np.zeros(len(first)) for _ in range(3))
    for offset in range(span):
        month = first + offset
        inside = month <= last
        if not inside.any():
            continue
        weight = 1.0 if weighting == "equal" else max(0.1, 1.0 - offset / span)
        position = np.clip(month - low, 0, len(table) - 1)
        value = np.where(month // 12 == delivery_year - 2, matched[position], table[position])
        usable = inside & ~np.isnan(value)
        total[usable] += weight * value[usable]
        weight_sum[usable] += weight
        declared[inside] += weight

    divisor = declared if missing == "as_zero" else weight_sum
    return np.where(weight_sum > 0, total / np.maximum(divisor, 1e-12), np.nan)


def attach_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Add the settlement and the procurement price of the reference schedule, with the
    interruption of the quotes bridged."""
    out = df.copy()
    out["Settlement Price [EUR/kWh]"] = settlement_price(out["End Date"])
    out["Forward Price [EUR/kWh]"] = procurement_price(
        periods.effective_start(out["Start Date"], out["End Date"]),
        monthly_quotes(fill="interpolate"), second_year=second_year_quotes(),
        **SCHEDULES[REFERENCE_SCHEDULE])
    return out


def monthly_by_settlement(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Both prices per settlement month of the study, weighted by metered volume: columns
    month, procurement, settlement."""
    study = cleaned[cleaned["EndYear"].isin(config.YEARS)][
        ["Start Date", "End Date", config.METERED]].copy()
    priced = attach_prices(study)
    priced["month"] = priced["End Date"].dt.to_period("M").dt.to_timestamp()

    rows = []
    for month, part in priced.groupby("month"):
        weight = part[config.METERED]
        rows.append({
            "month": month,
            "procurement": (part["Forward Price [EUR/kWh]"] * weight).sum() / weight.sum(),
            "settlement": (part["Settlement Price [EUR/kWh]"] * weight).sum() / weight.sum(),
        })
    return pd.DataFrame(rows)


def monthly_comparison(monthly: pd.DataFrame) -> pd.DataFrame:
    """The monthly prices as a table, with their spread and its sign."""
    return pd.DataFrame({
        "Month": monthly["month"].dt.strftime("%Y-%m"),
        "Procurement price [EUR/kWh]": monthly["procurement"],
        "Settlement price [EUR/kWh]": monthly["settlement"],
        "Spread [EUR/kWh]": monthly["procurement"] - monthly["settlement"],
        "Procurement above settlement": monthly["procurement"] > monthly["settlement"],
    })
