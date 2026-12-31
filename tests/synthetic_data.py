"""Write synthetic input data with the schema of the real sources.

Structure only: every value is invented, and no result obtained on these data means
anything. The files are the sources the chain starts from, laid out as in
`DATA_ROOT/00_Sources` (see `data/README.md`), so the whole chain can run without access to
the confidential settlement lists:

    settlement_lists/<year>/synthetic_list_<year>.xlsx  settlement records, one list per year
    settlement_lists/exclude.txt                       names a list that repeats another
    weather_data_raw.csv                               hourly weather, Meteostat layout
    statistical_data_raw.csv                           annual regional statistics
    load_profileH0.csv                                 household load profile, W per quarter hour
    front_year_base_quotes.csv                         daily forward quotes
    Day-ahead-prices/energy-charts_..._<year>.csv      hourly day-ahead prices, Energy-Charts layout
    Mehr-Mindermengen-Preise-Strom_02-2025.csv         monthly settlement prices

The settlement records contain every defect the cleaning cascade removes, so that each
filter step has something to do: corrected duplicates, zero billed quantities, allocations
below one kilowatt hour, inconsistent signs of the settled amount, an overlong period, one
quantity far outside the population and a partial application year.

Usage:  python tests/synthetic_data.py DATA_ROOT
"""

from __future__ import annotations

import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook

SEED = 20260101
LOCATIONS = 300
FIRST_YEAR, LAST_YEAR = 2018, 2024        # settlement periods end within these years
MEDIAN_ANNUAL_KWH = 550.0                 # order of magnitude stated in the manuscript

MONTHS_DE = ["Jan", "Feb", "Mrz", "Apr", "Mai", "Jun",
             "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]
DAY_AHEAD_FILE = "energy-charts_Stromproduktion_und_Börsenstrompreise_in_Deutschland_{}.csv"


# Price levels shared by all price series, in EUR/kWh, by calendar month

def price_level(months: pd.DatetimeIndex) -> np.ndarray:
    """A smooth invented price path: flat, a rise in 2021, a peak in 2022, a decline."""
    t = months.year + (months.month - 1) / 12
    level = 0.04 + 0.02 * np.clip(t - 2018, 0, 3) / 3
    level = level + 0.20 * np.exp(-((t - 2022.6) / 0.6) ** 2)
    level = level + 0.06 * np.clip(t - 2021.5, 0, 2.5) / 2.5
    return level


# Settlement records

def market_location_number(i: int) -> str:
    """Eleven digits like a real market location number, but with a wrong check digit, so that
    no number can belong to an existing location."""
    body = str(5 * 10 ** 9 + i)
    digits = [int(d) for d in body]
    check = -(sum(digits[0::2]) + 2 * sum(digits[1::2])) % 10
    return f"{body}{(check + 1) % 10}"


def settlement_records(rng: np.random.Generator, settle_price: pd.Series) -> pd.DataFrame:
    """One row per market location and settlement period, with defects injected."""
    rows = []
    level = np.exp(rng.normal(np.log(MEDIAN_ANNUAL_KWH), 1.0, LOCATIONS))
    first_start = pd.Timestamp(FIRST_YEAR - 1, 1, 1) + pd.to_timedelta(
        rng.integers(0, 365, LOCATIONS), unit="D")
    # Some locations join late or leave early, so not every one appears in every year.
    late = rng.random(LOCATIONS) < 0.15
    first_start = first_start.where(
        ~late, first_start + pd.to_timedelta(rng.integers(365, 1500, LOCATIONS), unit="D"))
    leave = pd.Timestamp(LAST_YEAR, 12, 31) - pd.to_timedelta(
        np.where(rng.random(LOCATIONS) < 0.15, rng.integers(200, 1500, LOCATIONS), 0),
        unit="D")

    for i in range(LOCATIONS):
        start = first_start[i]
        noise = 0.0
        previous_rate = level[i] / 365
        while True:
            length = int(np.clip(round(rng.normal(365, 8)), 330, 400))
            if rng.random() < 0.08:
                length = int(rng.integers(40, 330))
            end = start + pd.Timedelta(days=length - 1)
            if end > leave[i]:
                break
            # Persistent log-normal consumption: an AR(1) deviation around the location level.
            noise = 0.6 * noise + rng.normal(0, 0.25)
            rate = level[i] / 365 * np.exp(noise)
            billed = round(rate * length, 3)
            allocated = round(previous_rate * length * np.exp(rng.normal(0, 0.15)), 3)
            rows.append((i, start, end, allocated, billed))
            previous_rate = rate
            start = end + pd.Timedelta(days=1)

    df = pd.DataFrame(rows, columns=["loc", "start", "end", "allocated", "billed"])
    n = len(df)

    # Defects, each removed by one step of the cleaning cascade.
    pick = rng.permutation(n)
    zero_billed, tiny_allocation, wrong_sign = pick[:40], pick[40:70], pick[70:120]
    overlong, outlier = pick[120:124], pick[124]
    df.loc[zero_billed, "billed"] = 0.0
    df.loc[tiny_allocation, "allocated"] = 0.5
    df.loc[outlier, "allocated"] = 5.0e6
    df.loc[overlong, "end"] = df.loc[overlong, "start"] + pd.Timedelta(days=620)

    end_month = df["end"].dt.to_period("M").dt.to_timestamp()
    price = settle_price.reindex(end_month).to_numpy()
    amount = np.round((df["billed"] - df["allocated"]).to_numpy() * price, 2)
    amount[wrong_sign] = -amount[wrong_sign]
    df["amount"] = amount
    df["application_year"] = df["end"].dt.year

    # Corrected duplicates: the same period settled again under a later reference number.
    duplicated = df.loc[rng.choice(n, size=150, replace=False)].copy()
    duplicated["amount"] = np.round(duplicated["amount"] * 1.01, 2)
    df = pd.concat([df, duplicated], ignore_index=True)
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)

    reference = 10 ** 11 + np.arange(len(df)) * 7 + 3
    market_location = [market_location_number(i) for i in df["loc"]]
    gross = df["amount"].to_numpy()
    out = pd.DataFrame({
        "MaLo": market_location,
        "Sparte": "Strom",
        "IDE: Crossreferenznummer": [f"MMM{r:012d}" for r in reference],
        "Anwendungsjahr MeMi": df["application_year"].to_numpy(),
        "Beginndatum Mehr- und Mindermengenabrechnung": df["start"].dt.strftime("%d.%m.%Y"),
        "Endedatum Mehr- und Mindermengenabrechnung": df["end"].dt.strftime("%d.%m.%Y"),
        "Bilanzierte Menge_KWH": df["allocated"].to_numpy(),
        "Auslösende Abr.menge_KWH": df["billed"].to_numpy(),
        "Menge MeMi_KWH": np.round(df["allocated"] - df["billed"], 3).to_numpy(),
        "Bruttobetrag MeMi_EUR": gross,
        "Nettobetrag Abrechnung_EUR": gross,
        "Steuerbasisbetrag_EUR": gross,
        "Nettobetrag Energies_EUR": gross,
        "Steuerbetrag MeMi_EUR": 0.0,
    })
    return out


def _save(book: Workbook, path: Path) -> None:
    """Save with fixed time stamps (zip entries and document properties), so that the same
    data give the same bytes."""
    buffer = io.BytesIO()
    book.save(buffer)
    with zipfile.ZipFile(buffer) as source, \
            zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target:
        for entry in source.infolist():
            data = source.read(entry.filename)
            if entry.filename == "docProps/core.xml":
                data = re.sub(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", b"2026-01-01T00:00:00Z", data)
            target.writestr(zipfile.ZipInfo(entry.filename, (1980, 1, 1, 0, 0, 0)), data,
                            compress_type=zipfile.ZIP_DEFLATED)


def write_settlement_lists(records: pd.DataFrame, folder: Path) -> None:
    """One Excel list per application year, with the two-row head of the real lists.

    A column whose name ends in a unit is split into the name (top row) and the unit
    (bottom row); other columns have an empty top row. One list is written twice, and the
    copy is named in `exclude.txt`.
    """
    head = [(c[:-4], c[-3:]) if c.endswith(("_KWH", "_EUR")) else (None, c)
            for c in records.columns]
    for year, part in records.groupby("Anwendungsjahr MeMi"):
        book = Workbook()
        sheet = book.active
        sheet.title = "Tabelle1"
        sheet.append([top for top, _ in head])
        sheet.append([bottom for _, bottom in head])
        for row in part.itertuples(index=False):
            sheet.append([v.item() if hasattr(v, "item") else v for v in row])
        (folder / str(year)).mkdir(parents=True, exist_ok=True)
        _save(book, folder / str(year) / f"synthetic_list_{year}.xlsx")
        if year == 2020:
            _save(book, folder / str(year) / "synthetic_list_2020_copy.xlsx")
    (folder / "exclude.txt").write_text("synthetic_list_2020_copy.xlsx\n", encoding="utf-8")


# Public sources

def settlement_prices(rng: np.random.Generator) -> pd.Series:
    months = pd.date_range("2014-01-01", "2025-03-01", freq="MS")
    values = price_level(months) * np.exp(rng.normal(0, 0.05, len(months)))
    return pd.Series(np.round(values, 6), index=months)


def write_settlement_prices(prices: pd.Series, path: Path) -> None:
    labels = [f"{MONTHS_DE[m.month - 1]} {m.year % 100:02d}" for m in prices.index]
    values = [f"{v:.6f}".rstrip("0").replace(".", ",") for v in prices]
    lines = ["Anwendungsmonat;Mehr-/Mindermengenpreis Strom [Euro/kWh]"]
    lines += [f"{label};{value}" for label, value in zip(labels, values)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def german_number(value: float) -> str:
    """German number format: 1234.5 as '1.234,50', whole numbers without decimals."""
    if float(value).is_integer():
        return f"{int(value):,}".replace(",", ".")
    return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def write_forward_quotes(rng: np.random.Generator, path: Path) -> None:
    """Daily quotes in EUR/MWh, newest first, with the interruptions of the real export."""
    days = pd.bdate_range("2016-01-04", "2023-12-29")
    gaps = [("2016-12-28", "2017-01-08"), ("2018-12-22", "2018-12-26"),
            ("2021-12-07", "2022-03-01")]
    for first, last in gaps:
        days = days[(days < first) | (days > last)]
    months = days.to_period("M").to_timestamp()
    walk = np.cumsum(rng.normal(0, 0.01, len(days)))
    close = 1000 * price_level(months) * np.exp(walk - walk.mean())
    close = np.round(close, 2)

    lines = ["Datum;Schluss;Eröffnung;Tageshoch;Tagestief"]
    for day, value in zip(days[::-1], close[::-1]):
        if rng.random() < 0.3:
            rest = ";;"
        else:
            spread = abs(rng.normal(0, 0.01)) * value
            rest = ";".join(german_number(round(v, 2))
                            for v in (value, value + spread, value - spread))
        lines.append(f"{day:%d.%m.%Y};{german_number(value)};{rest}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def write_day_ahead(rng: np.random.Generator, directory: Path) -> None:
    """Hourly prices in EUR/MWh, one file per year, local time with UTC offset."""
    directory.mkdir(parents=True, exist_ok=True)
    for year in range(2016, 2026):
        end = f"{year}-12-31 23:00" if year < 2025 else "2025-03-15 23:00"
        hours = pd.date_range(f"{year}-01-01 00:00", end, freq="h", tz="Europe/Berlin")
        months = hours.tz_localize(None).to_period("M").to_timestamp()
        daily = np.sin(2 * np.pi * (hours.hour.to_numpy() - 6) / 24)
        price = 1000 * price_level(months) * (1 + 0.25 * daily) + rng.normal(0, 5, len(hours))
        stamps = hours.strftime("%Y-%m-%dT%H:%M%z").str.replace(r"(\d\d)(\d\d)$", r"\1:\2",
                                                               regex=True)
        stamps = stamps.to_numpy().copy()
        # One stamp per year carries a wrong offset, as some rows of the real export do, so
        # that the merge of duplicate stamps in the preparation has something to merge.
        glitch = int(rng.integers(1000, 1400))
        stamps[glitch] = stamps[glitch - 1][:-6] + "+00:00"
        lines = ["Date (MEZ),Day Ahead Price (EUR/MWh)"]
        lines += [f"{s},{round(p, 2)}" for s, p in zip(stamps, price)]
        (directory / DAY_AHEAD_FILE.format(year)).write_text(
            "\n".join(lines) + "\n", encoding="utf-8-sig")


def write_weather(rng: np.random.Generator, path: Path) -> None:
    """Hourly observations in the column layout of Meteostat, UTC, with gaps."""
    hours = pd.date_range("2018-01-01 00:00", "2024-12-31 00:00", freq="h")
    hours = hours[rng.random(len(hours)) > 0.0005]
    day = hours.dayofyear.to_numpy()
    hour = hours.hour.to_numpy()
    season = -np.cos(2 * np.pi * (day - 15) / 365)
    temp = 10 + 9 * season + 4 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 2.5,
                                                                                len(hours))
    daylight = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    sun = np.round(np.clip(60 * daylight * (0.5 + 0.4 * season) + rng.normal(0, 15,
                                                                             len(hours)), 0, 60))
    weather = pd.DataFrame({
        "DateTime": hours.strftime("%Y-%m-%d %H:%M:%S"),
        "temp": np.round(temp, 1),
        "dwpt": np.round(temp - 3 - rng.random(len(hours)) * 3, 1),
        "rhum": np.round(np.clip(80 - 10 * season + rng.normal(0, 8, len(hours)), 20, 100)),
        "prcp": np.round(np.clip(rng.normal(-0.5, 0.7, len(hours)), 0, None), 1),
        "snow": np.where(temp < 0, 10.0, 0.0),
        "wdir": np.round(rng.uniform(0, 360, len(hours))),
        "wspd": np.round(np.abs(rng.normal(12, 6, len(hours))), 1),
        "wpgt": np.round(np.abs(rng.normal(25, 8, len(hours))), 1),
        "pres": np.round(rng.normal(1015, 8, len(hours)), 1),
        "tsun": sun,
        "coco": np.round(rng.uniform(1, 8, len(hours))),
    })
    for column in ("snow", "wpgt", "tsun", "coco"):
        weather.loc[rng.random(len(weather)) < 0.05, column] = np.nan
    weather.to_csv(path, index=False)


def write_statistics(rng: np.random.Generator, path: Path) -> None:
    """Annual statistics; GDP missing in the last two years, companies in two early ones."""
    years = np.arange(2001, 2024)
    population = np.round(100_000 * np.exp(np.cumsum(rng.normal(0, 0.003, len(years)))))
    gdp = np.round(3000 * np.exp(np.cumsum(rng.normal(0.02, 0.01, len(years)))))
    companies = np.round(5000 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(years)))))
    unemployment = np.round(np.clip(rng.normal(7, 1.5, len(years)), 3, 14), 1)
    lines = ["Year;Population;GDP [Millions EUR];Number of companies;Rate of unemployment [%]"]
    for i, year in enumerate(years):
        g = "" if year >= 2022 else f"{int(gdp[i])}"
        c = "" if year in (2003, 2004) else f"{int(companies[i])}"
        u = f"{unemployment[i]:.1f}".replace(".", ",")
        lines.append(f"{year};{int(population[i])};{g};{c};{u}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def write_household_profile(path: Path) -> None:
    """Load per quarter hour in W, one column per season and type of day."""
    hour = np.arange(1, 97) / 4
    lines = ["Time;" + ";".join(f"{season}_{day}"
                                for season in ("Winter", "Summer", "Transition")
                                for day in ("Saturday", "Sunday", "WorkingDay"))]
    for h in hour:
        load = 100 + 50 * np.sin(2 * np.pi * (h - 9) / 24)
        values = [load * season * day for season in (1.1, 0.9, 1.0) for day in (1.1, 1.0, 0.95)]
        label = f"{int(h) % 24:02d}:{int(h * 60) % 60:02d}"
        lines.append(label + ";" + ";".join(f"{v:.1f}".replace(".", ",") for v in values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1]) / "00_Sources"
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    prices = settlement_prices(rng)
    write_settlement_prices(prices, root / "Mehr-Mindermengen-Preise-Strom_02-2025.csv")
    write_forward_quotes(rng, root / "front_year_base_quotes.csv")
    write_day_ahead(rng, root / "Day-ahead-prices")
    write_weather(rng, root / "weather_data_raw.csv")
    write_statistics(rng, root / "statistical_data_raw.csv")
    write_household_profile(root / "load_profileH0.csv")

    records = settlement_records(rng, prices)
    write_settlement_lists(records, root / "settlement_lists")
    print(f"{len(records):,} settlement records for {LOCATIONS:,} market locations "
          f"written to {root}")


if __name__ == "__main__":
    main()
