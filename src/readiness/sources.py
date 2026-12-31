"""Read the sources obtained by hand and prepare the inputs the cleaning and features use.

All sources lie in `DATA_ROOT/00_Sources`; `data/README.md` says where each comes from.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

SETTLEMENT_LISTS = config.SOURCES_DIR / "settlement_lists"
SETTLEMENT_LISTS_EXCLUDED = SETTLEMENT_LISTS / "exclude.txt"
SETTLEMENT_PRICE_LIST = config.SOURCES_DIR / "Mehr-Mindermengen-Preise-Strom_02-2025.csv"
DAY_AHEAD_DIR = config.SOURCES_DIR / "Day-ahead-prices"
WEATHER = config.SOURCES_DIR / "weather_data_raw.csv"
STATISTICS = config.SOURCES_DIR / "statistical_data_raw.csv"
HOUSEHOLD_PROFILE = config.SOURCES_DIR / "load_profileH0.csv"
# Read from public charts by tools/read_futures_charts.py; a file of that name among the
# sources comes first, so that the example runs on its invented prices.
FORWARD_QUOTES = config.SOURCES_DIR / "front_year_base_quotes.csv"
if not FORWARD_QUOTES.is_file():
    FORWARD_QUOTES = config.REPO_ROOT / "data" / "front_year_base_quotes.csv"
# The future for the year after next, from the same folder; may be missing.
SECOND_YEAR_QUOTES = FORWARD_QUOTES.with_name("second_year_base_quotes.csv")

GERMAN_MONTHS = {"Mrz": "Mar", "Mai": "May", "Okt": "Oct", "Dez": "Dec"}
TEMPERATURE = "Temperature (°C)"
SUNSHINE = "Sunshine Duration (min)"
PROFILE_ENERGY = "Household profile (kWh/day)"
# Dynamisation of H0 over the day of the year, highest power first (VDEW 2000, "Anwendung
# der Repräsentativen VDEW-Lastprofile Step-by-step", p. 19).
DYNAMISATION = (-3.92e-10, 3.20e-7, -7.02e-5, 2.10e-3, 1.24)
COUNTS = ["Population", "GDP [Millions EUR]", "Number of companies"]


# Settlement records

def settlement_list_files() -> list[Path]:
    """The Excel lists below the folder, walked top-down, without the excluded files.

    `exclude.txt` names the files that are not read (one name per line): a list that repeats
    another, and a list whose sheet `Tabelle1` has a single row. It stays next to the lists
    and is not tracked, because the names identify the parties.
    """
    excluded = set()
    if SETTLEMENT_LISTS_EXCLUDED.exists():
        excluded = {line.strip() for line in SETTLEMENT_LISTS_EXCLUDED.read_text("utf-8")
                    .splitlines() if line.strip()}
    files = []
    for root, folders, names in os.walk(SETTLEMENT_LISTS):
        folders.sort(key=str.lower)
        files += [Path(root) / name for name in sorted(names, key=str.lower)
                  if name.lower().endswith(".xlsx") and name not in excluded]
    return files


def read_settlement_list(path: Path) -> pd.DataFrame:
    """One list. The head has two rows; a column is named `top_bottom`, or `bottom` where
    the top cell is empty."""
    try:
        frame = pd.read_excel(path, sheet_name="Tabelle1", header=[0, 1], engine="openpyxl")
    except ValueError as error:
        raise ValueError(f"{path}: the sheet Tabelle1 has no two-row head; "
                         f"name the file in exclude.txt if it is not to be read") from error
    names = []
    for top, bottom in frame.columns:
        top, bottom = str(top).strip(), str(bottom).strip()
        names.append(bottom if not top or "unnamed" in top.lower() else f"{top}_{bottom}")
    frame.columns = names
    frame["SourceFile"] = path.name
    return frame


def settlement_records() -> pd.DataFrame:
    """All lists, one after the other. Nothing is joined or cleaned here."""
    frames = [read_settlement_list(path) for path in settlement_list_files()]
    return pd.concat([f for f in frames if not f.empty], ignore_index=True)


# Prices

def settlement_prices() -> pd.DataFrame:
    """Published settlement price per month, EUR/kWh, months labelled like "Jan 14"."""
    prices = pd.read_csv(SETTLEMENT_PRICE_LIST, sep=";", decimal=",").rename(columns={
        "Anwendungsmonat": "Application Month",
        "Mehr-/Mindermengenpreis Strom [Euro/kWh]": "Excess/Shortfall Quantity Price [EUR/kWh]",
    })
    prices["Application Month"] = prices["Application Month"].replace(GERMAN_MONTHS,
                                                                      regex=True)
    return prices


def day_ahead_hourly() -> pd.Series:
    """Hourly day-ahead price in EUR/MWh, indexed by the time stamp as text.

    The yearly files give local time with its UTC offset. A few stamps carry a wrong
    offset and collide with a neighbour once parsed; prices of the same stamp are averaged.
    """
    files = sorted(DAY_AHEAD_DIR.glob("*.csv"))
    hourly = pd.concat(pd.read_csv(f, parse_dates=["Date (MEZ)"], index_col="Date (MEZ)")
                       for f in files)
    price = hourly["Day Ahead Price (EUR/MWh)"]
    return price.groupby(price.index.astype(str)).mean()


def day_ahead_monthly() -> pd.DataFrame:
    """Mean day-ahead price per calendar month in Berlin time, EUR/kWh, 2018 to 2023."""
    price = day_ahead_hourly() / 1000
    # Compared as text, so the bound "2024-01-01" excludes every stamp of that day.
    price = price[price.index.to_series().between("2018-01-01", "2024-01-01").to_numpy()]
    local = pd.to_datetime(price.index, utc=True).tz_convert("Europe/Berlin")
    monthly = pd.Series(price.to_numpy(), index=local).resample("ME").mean()
    return pd.DataFrame({"Month": monthly.index.strftime("%b %y"),
                         "Day Ahead Price [EUR/kWh]": monthly.to_numpy()})


# Weather and regional statistics

def daily_weather() -> pd.DataFrame:
    """Daily temperature (°C: max, min, mean, std) and sunshine (min: sum) from hourly data.

    Days are UTC days, as the hourly source is in UTC. Missing sunshine hours take the
    median of their calendar month over all years; missing temperatures stay missing.
    """
    hourly = pd.read_csv(WEATHER)
    hourly = hourly.set_index(pd.to_datetime(hourly["DateTime"]))
    sunshine = hourly["tsun"]
    sunshine = sunshine.fillna(sunshine.groupby(sunshine.index.month).transform("median"))
    daily = pd.DataFrame({TEMPERATURE: hourly["temp"], SUNSHINE: sunshine}).resample("D").agg(
        {TEMPERATURE: ["max", "min", "mean", "std"], SUNSHINE: "sum"})
    daily.columns = ["_".join(column) for column in daily.columns]
    return daily.reset_index()


def regional_statistics() -> pd.DataFrame:
    """Annual statistics of the service area, 2018 to 2023.

    Two values are set by hand: GDP of years without a figure repeats the last published
    one, and the number of companies in 2019 is the rounded mean of 2018 and 2020.
    """
    stats = pd.read_csv(STATISTICS, sep=";", decimal=",")
    for column in COUNTS:
        stats[column] = pd.to_numeric(stats[column], errors="coerce").astype("Int64")
    stats["GDP [Millions EUR]"] = stats["GDP [Millions EUR]"].ffill()

    companies = stats.set_index("Year")["Number of companies"]
    stats.loc[stats["Year"] == 2019, "Number of companies"] = int(
        round((companies[2018] + companies[2020]) / 2))
    return stats[stats["Year"].between(2018, 2023)].reset_index(drop=True)


# Standard load profile

def household_profile() -> pd.DataFrame:
    """Daily energy of the dynamised household profile H0, 2018 to 2024, in kWh.

    The source gives the load in W per quarter hour for three seasons and three types of
    day. Seasons and the factor of the day follow VDEW (2000), pp. 4 and 18-19. Public
    holidays are treated as the weekday they fall on, which moves the share of a year up to
    any day by less than 0.0005.
    """
    profile = pd.read_csv(HOUSEHOLD_PROFILE, sep=";", decimal=",", encoding="utf-8-sig")
    energy = profile.drop(columns="Time").sum() / 4 / 1000

    dates = pd.Series(pd.date_range("2018-01-01", "2024-12-31"))
    month_day = dates.dt.month * 100 + dates.dt.day
    season = np.select([(month_day >= 1101) | (month_day <= 320),
                        (month_day >= 515) & (month_day <= 914)],
                       ["Winter", "Summer"], "Transition")
    day_type = np.select([dates.dt.dayofweek == 5, dates.dt.dayofweek == 6],
                         ["Saturday", "Sunday"], "WorkingDay")
    static = energy[[f"{s}_{d}" for s, d in zip(season, day_type)]].to_numpy()
    factor = np.round(np.polyval(DYNAMISATION, dates.dt.dayofyear), 4)
    return pd.DataFrame({"DateTime": dates, PROFILE_ENERGY: static * factor})
