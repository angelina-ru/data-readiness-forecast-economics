"""Cleaning of the settlement records: from the raw extract to the analysed sample.

Each step reports how many records it removes; the step names appear in table 2 of the
manuscript (`cleaning_steps.csv`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, features, metrics, periods, strata

EXCLUDED_APPLICATION_YEAR = 2024    # covered only in part by the extract
OUTLIER_MEDIAN_MULTIPLE = 1_000     # allocation above this multiple of the median: corrupt
MAX_PERIOD_DAYS = 500               # longer periods are merged or corrected accounts
MIN_ALLOCATED_KWH = 1.0             # below this the allocation is a rounding artefact

# Names of the raw columns in the analysis.
RAW_COLUMNS = {
    "IDE: Crossreferenznummer": "CrossRefNr",
    "Bilanzierte Menge_KWH": config.ALLOCATED,
    "Beginndatum Mehr- und Mindermengenabrechnung": "Start Date",
    "Endedatum Mehr- und Mindermengenabrechnung": "End Date",
    "Bruttobetrag MeMi_EUR": "Gross ESQS Amount [EUR]",
    "Anwendungsjahr MeMi": "Application Year",
    "Menge MeMi_KWH": "ESQ Amount [kWh]",
    "Auslösende Abr.menge_KWH": config.METERED,
}
# Equal to the gross amount in every record, or constant.
DROPPED_COLUMNS = ["Sparte", "Steuerbasisbetrag_EUR", "Nettobetrag Abrechnung_EUR",
                   "Nettobetrag Energies_EUR", "Steuerbetrag MeMi_EUR"]

LARGEST_PROFILES = 3                # load profile classes shown on their own

SETTLED = "Computed ESQ Amount [kWh]"    # allocated minus metered
PERIOD_DAYS = "Periodlength (days)"

# Carried over from the preceding period of the same market location, as "Prev_<name>".
LAGGED_COLUMNS = [config.ALLOCATED, PERIOD_DAYS, config.METERED, SETTLED]


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, list, pd.DataFrame]:
    """Cleaned records, the number of records after each step, and the records before the
    requirement of a preceding period, with "Prev_exist" for whether they have one."""
    counts = [("raw extract", len(raw))]
    df = raw[raw["Anwendungsjahr MeMi"] != EXCLUDED_APPLICATION_YEAR]
    counts.append(("partial application year removed", len(df)))
    counts.append(("raw, excluding the partial year", len(df)))

    df = latest_correction(standardise(df))
    counts.append(("deduplicated", len(df)))
    df = df[df[config.METERED] > 0]
    counts.append(("billed amount above zero", len(df)))
    df = df[df[config.ALLOCATED] > MIN_ALLOCATED_KWH]
    counts.append(("balanced amount above threshold", len(df)))
    df = df[sign_consistent(df)]
    counts.append(("sign of settled amount consistent", len(df)))

    df = drop_outlying_allocation(add_settled_quantity_and_length(df))
    counts.append(("implausible single record removed", len(df)))
    df = df[df[PERIOD_DAYS] <= MAX_PERIOD_DAYS]
    counts.append(("settlement period at most 500 days", len(df)))

    candidates = attach_previous_period(df)
    df = candidates[candidates["Prev_exist"]].copy()
    counts.append(("preceding period available", len(df)))

    df["EndYear"] = df["End Date"].dt.year
    return df.reset_index(drop=True), counts, candidates


def cascade(counts: list, cleaned: pd.DataFrame) -> pd.DataFrame:
    """Records after each step and removed by it, closed by the restriction to the study
    period."""
    steps = pd.DataFrame(counts, columns=["Step", "Records"])
    steps["Removed"] = steps["Records"].shift(1, fill_value=steps["Records"].iloc[0]) \
        - steps["Records"]
    analysed = int(cleaned["EndYear"].isin(config.YEARS).sum())
    steps.loc[len(steps)] = [f"settled within {config.YEARS[0]} to {config.YEARS[-1]}",
                             analysed, int(len(cleaned) - analysed)]
    return steps


def standardise(df: pd.DataFrame) -> pd.DataFrame:
    """Drop redundant columns, rename the rest, and read the dates (DD.MM.YYYY).

    An unreadable date becomes missing; such a record is lost in `latest_correction`.
    """
    out = df.drop(columns=DROPPED_COLUMNS, errors="ignore").rename(columns=RAW_COLUMNS)
    for column in ["Start Date", "End Date"]:
        out[column] = pd.to_datetime(out[column], format="%d.%m.%Y", errors="coerce")
    return out


def latest_correction(df: pd.DataFrame) -> pd.DataFrame:
    """One record per location and period: the one with the highest cross-reference
    number, which is the latest correction."""
    reference = df["CrossRefNr"].str.replace(r"^MMM", "", regex=True).astype("int64")
    keep = reference.groupby([df[config.LOCATION], df["Start Date"], df["End Date"]]).idxmax()
    return df.loc[keep].drop(columns=["SourceFile"], errors="ignore")


def sign_consistent(df: pd.DataFrame) -> np.ndarray:
    """Whether the settled amount has the sign the quantities imply: an allocation above
    the metered quantity is credited (negative), one below it is charged (positive)."""
    allocated, metered = df[config.ALLOCATED], df[config.METERED]
    amount = df["Gross ESQS Amount [EUR]"]
    return np.select([allocated > metered, allocated < metered],
                     [amount < 0, amount > 0], amount == 0)


def add_settled_quantity_and_length(df: pd.DataFrame) -> pd.DataFrame:
    """The settled quantity from its two parts, and the period length in days."""
    out = df.copy()
    out[SETTLED] = out[config.ALLOCATED] - out[config.METERED]
    out[PERIOD_DAYS] = (out["End Date"] - out["Start Date"]).dt.days
    return out


def drop_outlying_allocation(df: pd.DataFrame) -> pd.DataFrame:
    """Drop allocations far above anything a metered account reaches (one record in the
    extract)."""
    allocated = df[config.ALLOCATED]
    return df[allocated <= OUTLIER_MEDIAN_MULTIPLE * allocated.median()]


def attach_previous_period(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the latest period of the same location that ended before this one began."""
    left = df.sort_values("Start Date")
    right = df[[config.LOCATION, "End Date", *LAGGED_COLUMNS]].sort_values("End Date")
    merged = pd.merge_asof(left, right, left_on="Start Date", right_on="End Date",
                           by=config.LOCATION, suffixes=("", "_prev"),
                           allow_exact_matches=False, direction="backward")
    merged["Prev_exist"] = merged["End Date_prev"].notna()
    return merged.rename(columns={f"{c}_prev": f"Prev_{c}" for c in LAGGED_COLUMNS})


def previous_period_filter_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Records removed by the requirement of a preceding period, per settlement year."""
    year = df["End Date"].dt.year
    rows = []
    for value in sorted(year.unique()):
        inside = year == value
        before = int(inside.sum())
        removed = int((inside & ~df["Prev_exist"]).sum())
        rows.append({
            "Settlement year": int(value),
            "Records before the filter": before,
            "Records removed": removed,
            "Share removed [%]": round(100 * removed / before, 4) if before else 0.0,
            "In study period": bool(value in config.YEARS),
        })
    before, removed = len(df), int((~df["Prev_exist"]).sum())
    rows.append({
        "Settlement year": "All years",
        "Records before the filter": before,
        "Records removed": removed,
        "Share removed [%]": round(100 * removed / before, 4),
        "In study period": "",
    })
    return pd.DataFrame(rows)


def compare_by_previous_period(df: pd.DataFrame,
                               register: pd.DataFrame | None = None) -> pd.DataFrame:
    """The records of the study period with and without a preceding period side by side, in
    total and per settlement year: consumption, length and the error of the allocation.

    Quantities are set against the days they refer to (`periods`). With the clearing register
    at hand, also the largest load profile classes, numbered as in `strata`, as shares of the
    records the register knows.
    """
    df = df.assign(EndYear=df["End Date"].dt.year)
    df = df[df["EndYear"].isin(config.YEARS)].reset_index(drop=True)
    days = periods.days(periods.effective_start(df["Start Date"], df["End Date"]),
                        df["End Date"])
    if register is not None:
        # Numbered by the analysed locations, so that a class has one name in every table.
        _, names = strata.profile_classes(df[df["Prev_exist"]], register)
        profile = features.add_load_profile(
            df[[config.LOCATION]].astype(str), register)["Profile"]

    rows = []
    for year in ("All years", *config.YEARS):
        of_year = df["EndYear"].isin(config.YEARS) if year == "All years" \
            else df["EndYear"] == year
        for exists in (True, False):
            inside = of_year & (df["Prev_exist"] == exists)
            part, length = df[inside], days[inside]
            if part.empty:
                continue
            metered, allocated = part[config.METERED], part[config.ALLOCATED]
            row = {
                "Settlement year": year, "Preceding period": exists,
                "Records": len(part), "Locations": part[config.LOCATION].nunique(),
                "Median metered quantity [kWh]": metered.median(),
                "Median days in the year": length.median(),
                "Median metered quantity per day [kWh]": (metered / length).median(),
                "Mean metered quantity per day [kWh]": metered.sum() / length.sum(),
                "MAE of the allocation [kWh]": metrics.mae(metered, allocated),
                "WAPE of the allocation [%]": metrics.wape(metered, allocated),
                "sMAPE of the allocation": metrics.smape(metered, allocated),
                "Volume deviation of the allocation [%]":
                    metrics.volume_deviation(metered, allocated),
            }
            if register is not None:
                known = profile[inside][profile[inside] != features.UNKNOWN_PROFILE]
                row["Records in the register [%]"] = 100 * len(known) / len(part)
                for name in list(names)[:LARGEST_PROFILES]:
                    row[f"{name} [%]"] = 100 * (known == names[name]).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def sample_sizes(df: pd.DataFrame) -> pd.DataFrame:
    """Records and distinct market locations per settlement year of the study, and in total."""
    part = df[df["EndYear"].isin(config.YEARS)]
    per_year = part.groupby("EndYear").agg(
        Observations=(config.LOCATION, "size"), MarketLocations=(config.LOCATION, "nunique"))
    per_year.index = per_year.index.astype(str)
    per_year.loc["Total"] = [len(part), part[config.LOCATION].nunique()]
    return per_year.rename_axis("Year").reset_index()
