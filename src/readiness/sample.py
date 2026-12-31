"""Description of the analysed sample (tables 3 and 4 of the manuscript)."""

from __future__ import annotations

import pandas as pd

from . import config
from .cleaning import PERIOD_DAYS


def study_records(cleaned: pd.DataFrame) -> pd.DataFrame:
    return cleaned[cleaned["EndYear"].isin(config.YEARS)]


def by_year(study: pd.DataFrame) -> pd.DataFrame:
    """Records, locations, metered volume (GWh) and medians per settlement year, and overall."""
    metered = study[config.METERED]
    table = (study.groupby("EndYear")
             .agg(**{"Settlement records": (config.METERED, "size"),
                     "Market locations": (config.LOCATION, "nunique"),
                     "Metered volume [GWh]": (config.METERED, lambda s: s.sum() / 1e6),
                     "Median consumption [kWh]": (config.METERED, "median"),
                     "Median period length [days]": (PERIOD_DAYS, "median")})
             .reset_index().rename(columns={"EndYear": "Settlement year"}))
    table["Settlement year"] = table["Settlement year"].astype(str)
    table.loc[len(table)] = ["All years", len(study), study[config.LOCATION].nunique(),
                             metered.sum() / 1e6, metered.median(),
                             study[PERIOD_DAYS].median()]
    return table


def distributions(study: pd.DataFrame) -> pd.DataFrame:
    """Distribution of the metered quantity per record and of the period structure."""
    metered, length = study[config.METERED], study[PERIOD_DAYS]
    by_location = study.groupby(config.LOCATION)
    periods, years = by_location.size(), by_location["EndYear"].nunique()
    quantity, structure = "Metered quantity per record", "Settlement period structure"
    rows = [
        (quantity, "Mean", metered.mean(), "kWh"),
        (quantity, "Median", metered.median(), "kWh"),
        (quantity, "First quartile", metered.quantile(0.25), "kWh"),
        (quantity, "Third quartile", metered.quantile(0.75), "kWh"),
        (quantity, "95th percentile", metered.quantile(0.95), "kWh"),
        (quantity, "Maximum", metered.max(), "kWh"),
        (quantity, "Ratio of mean to median", metered.mean() / metered.median(), ""),
        (quantity, "Total metered volume", metered.sum() / 1e6, "GWh"),
        (structure, "Median length", length.median(), "days"),
        (structure, "First quartile", length.quantile(0.25), "days"),
        (structure, "Third quartile", length.quantile(0.75), "days"),
        (structure, "Periods between 350 and 380 days",
         100 * length.between(350, 380).mean(), "%"),
        (structure, "Median periods per market location", periods.median(), ""),
        (structure, "Mean periods per market location", periods.mean(), ""),
        # Counted by year: a location can have two records in one year and none in another.
        (structure, "Locations present in all five years",
         100 * (years == len(config.YEARS)).mean(), "%"),
    ]
    return pd.DataFrame(rows, columns=["Group", "Statistic", "Value", "Unit"])
