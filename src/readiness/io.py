"""Where every file of the chain lies, and reading and writing them.

Result tables are checked for identifying content before they are written.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd

from . import config

# Written by the chain below DATA_ROOT; data/README.md describes each.
SETTLEMENT_RECORDS = config.RAW_DIR / "MMMA_data_raw.csv"
SETTLEMENT_PRICES = config.DATA_ROOT / "MMMA_prices.csv"
DAY_AHEAD_PRICES = config.CLEANED_DIR / "dayaheadprice_data_cleaned.pkl"
DAILY_WEATHER = config.CLEANED_DIR / "meteorological_data_cleaned.pkl"
REGIONAL_STATISTICS = config.CLEANED_DIR / "statistical_data_cleaned.pkl"
HOUSEHOLD_PROFILE = config.CLEANED_DIR / "household_profile_cleaned.pkl"
CLEANED = config.CLEANED_DIR / "mmma_data_cleaned.pkl"
FEATURES = config.ENCODED_DIR / "features_stage2.pkl"
FEATURES_FULL_PERIOD = config.ENCODED_DIR / "features_full_period.pkl"

# Optional, not written by the chain: the clearing register, cleaned or as delivered.
CLEARING_REGISTER = config.CLEANED_DIR / "clearing_data_cleaned.pkl"
CLEARING_REGISTER_RAW = config.RAW_DIR / "BiLa_data_raw.csv"

# Column names, matched case-insensitively, and values that identify a market location or
# a party.
IDENTIFYING_COLUMNS = re.compile(
    r"malo|marktlokation|z[äa]hlpunkt|sourcefile|quelldatei|zip\s*code|postleitzahl|plz"
    r"|bilanzkreis|bilanzierungsgebiet|crossref",
    re.IGNORECASE,
)
IDENTIFYING_VALUES = re.compile(r"\b\d{11}\b")    # a market location identifier


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def read_cleaned() -> pd.DataFrame:
    return pd.read_pickle(CLEANED)


def read_features() -> pd.DataFrame:
    return pd.read_pickle(FEATURES)


def read_features_full_period() -> pd.DataFrame:
    """The features over the whole settlement period, for the control units."""
    return pd.read_pickle(FEATURES_FULL_PERIOD)


def read_clearing_register() -> pd.DataFrame | None:
    """Market location (as text) and load profile class of every row of the clearing
    register, or nothing where the file is not there."""
    if CLEARING_REGISTER.is_file():
        register = pd.read_pickle(CLEARING_REGISTER)
    elif CLEARING_REGISTER_RAW.is_file():
        register = pd.read_csv(CLEARING_REGISTER_RAW, sep=None, engine="python", dtype=str)
    else:
        return None
    register = register.rename(columns={"Marktlokation": config.LOCATION,
                                        "ProfilBezeichnung Extern": "Profile"})
    register[config.LOCATION] = register[config.LOCATION].astype(str).str.replace(
        r"\.0$", "", regex=True)
    return register[[config.LOCATION, "Profile"]]


def write_frame(df: pd.DataFrame, path: Path) -> None:
    """Write an intermediate table below DATA_ROOT as a pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(config.TABLE_DIR / f"{name}.csv")


def assert_anonymous(df: pd.DataFrame, context: str = "") -> None:
    """Refuse a frame whose column names, index name or text values identify anything."""
    where = f" in {context}" if context else ""

    offending = [c for c in df.columns if IDENTIFYING_COLUMNS.search(str(c))]
    if offending:
        raise ValueError(
            f"identifying columns{where}: {offending}. Drop or aggregate them before "
            f"writing to outputs."
        )

    if df.index.name and IDENTIFYING_COLUMNS.search(str(df.index.name)):
        raise ValueError(f"identifying index{where}: {df.index.name!r}")

    for col in df.columns:
        if df[col].dtype == object:
            sample = df[col].dropna().astype(str).head(2000)
            hit = sample[sample.str.contains(IDENTIFYING_VALUES, regex=True)]
            if not hit.empty:
                raise ValueError(
                    f"column {col!r}{where} contains an 11-digit identifier "
                    f"(first at row {hit.index[0]})."
                )


def write_table(df: pd.DataFrame, name: str) -> Path:
    """Write a result table to outputs/tables as CSV.

    Twelve significant figures, so that the cost tables (tens of millions of EUR) add up to
    their totals.
    """
    assert_anonymous(df, context=name)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLE_DIR / f"{name}.csv"
    df.to_csv(path, index=False, decimal=".", float_format="%.12g")
    return path
