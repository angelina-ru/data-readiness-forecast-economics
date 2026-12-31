"""For which part of the customers and of the records the accuracy result holds.

Groupings of the records, none of which uses the metered quantity, because groups formed by
the outcome favour one forecast over the other:

    size        fifths of the records by the allocation scaled to a whole year with the
                share of the household profile that falls in the period, the largest
                hundredth on its own. The allocated quantity itself would sort by the month
                of the reading.
    coverage    the days of the period from 1 January of the year it ends in, which is the
                part its quantities refer to, as a share of all its days.
    profile     the load profile class, where the clearing register is at hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, economics, features, inference, metrics, periods

SIZE, COVERAGE = "Size of the customer", "Part of the period in the year it ends in"
PROFILE = "Load profile class"
GROUPINGS = (SIZE, COVERAGE, PROFILE)
SIZE_QUANTILES = (0, 0.2, 0.4, 0.6, 0.8, 0.99, 1)
COVERAGE_BOUNDS = (0, 0.25, 0.5, 0.75, 0.95)
WHOLE_YEAR_DAYS = 350       # a period of at least this length counts as a whole year
SMALLEST_CLASS = 100        # load profile classes with fewer locations are put together


def annual_allocation(df: pd.DataFrame) -> pd.Series:
    """The allocated quantity scaled from the period to a whole year."""
    return df[config.ALLOCATED] / df[features.PROFILE_SHARE]


def size_classes(df: pd.DataFrame) -> pd.Categorical:
    """Classes of the records by the allocation of a whole year, named by their bounds."""
    number, bounds = pd.qcut(annual_allocation(df), SIZE_QUANTILES, labels=False, retbins=True)
    inner = [f"{bound:.0f}" for bound in bounds[1:-1]]
    names = [f"up to {inner[0]} kWh",
             *[f"{low} to {high} kWh" for low, high in zip(inner, inner[1:])],
             f"above {inner[-1]} kWh"]
    return pd.Categorical.from_codes(number, names, ordered=True)


def coverage_classes(df: pd.DataFrame) -> pd.Categorical:
    """The share of the period in the year it ends in; periods that lie in that year (almost)
    entirely are split into whole years and shorter ones."""
    length = periods.days(df["Start Date"], df["End Date"])
    effective = periods.days(periods.effective_start(df["Start Date"], df["End Date"]),
                             df["End Date"])
    share = (effective / length).to_numpy()
    names = [f"{low} to {high}" for low, high in zip(COVERAGE_BOUNDS, COVERAGE_BOUNDS[1:])]
    names += [f"{COVERAGE_BOUNDS[-1]} or more, whole year",
              f"{COVERAGE_BOUNDS[-1]} or more, shorter"]
    number = np.searchsorted(COVERAGE_BOUNDS, share, side="right") - 1
    shorter = (number == len(COVERAGE_BOUNDS) - 1) & (length < WHOLE_YEAR_DAYS).to_numpy()
    return pd.Categorical.from_codes(number + shorter, names, ordered=True)


def profile_classes(df: pd.DataFrame, register: pd.DataFrame
                    ) -> tuple[pd.Categorical, dict[str, str]]:
    """The load profile class of every record, and the class behind each name.

    The abbreviations of the classes are the network operator's own, so the classes are
    numbered by their size instead. The register is of the last two study years; a location
    keeps its first class.
    """
    known = features.add_load_profile(
        df.assign(**{config.LOCATION: df[config.LOCATION].astype(str)}), register)
    locations = known.groupby("Profile")[config.LOCATION].nunique().sort_values(ascending=False)
    locations = locations.drop(features.UNKNOWN_PROFILE, errors="ignore")
    large = locations[locations >= SMALLEST_CLASS].index
    names = {profile: f"Class {number}" for number, profile in enumerate(large, start=1)}
    label = known["Profile"].map({features.UNKNOWN_PROFILE: "Not in the register", **names})
    order = [*names.values(), "Other classes", "Not in the register"]
    return (pd.Categorical(label.fillna("Other classes"), order, ordered=True),
            {name: profile for profile, name in names.items()})


def classes(df: pd.DataFrame) -> pd.DataFrame:
    """Size and coverage of every record of the feature table, with what identifies the
    record in the stored predictions."""
    out = df[["EndYear", config.LOCATION_NUMBER, config.METERED]].copy()
    out[SIZE], out[COVERAGE] = size_classes(df), coverage_classes(df)
    return out


def attach(predictions: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """The predictions with the classes of their records. A stored unit holds the records of
    its year in the order of the feature table; this is checked."""
    parts = []
    for (_, year), part in predictions.groupby(["Model", "Fold"]):
        of_year = labels[labels["EndYear"] == year]
        if not (np.array_equal(part[config.LOCATION_NUMBER], of_year[config.LOCATION_NUMBER])
                and np.allclose(part[economics.ACTUAL], of_year[config.METERED])):
            raise ValueError(f"the predictions of {year} are not in the order of the features")
        parts.append(part.assign(**{name: of_year[name].array for name in GROUPINGS
                                    if name in of_year}))
    return pd.concat(parts, ignore_index=True)


def errors_by_class(predictions: pd.DataFrame, unit: tuple) -> dict:
    """`inference.location_errors` per grouping, class, model and year. `unit` holds the
    first four fields of the units."""
    return {(grouping, name, (*unit, model), year): inference.location_errors(part)
            for grouping in GROUPINGS if grouping in predictions
            for (name, model, year), part in predictions.groupby([grouping, "Model", "Fold"],
                                                                 observed=True)}


def skill_by_class(errors: dict) -> pd.DataFrame:
    """Skill and sMAPE difference over all years per class and unit, with their intervals,
    the number of years in which the unit was better than the allocation, and what the class
    adds to the skill over all records. The contributions of a grouping add up to it."""
    groups = {}
    for (grouping, name, unit, year), table in errors.items():
        groups.setdefault((grouping, name), {}).setdefault(unit, {})[year] = table

    tables = []
    for (grouping, name), units in groups.items():
        pooled = {unit: inference.over_years(list(by_year.values()))
                  for unit, by_year in units.items()}
        table, _ = inference.compare(pooled, "all years")
        better = [[part["Absolute"].sum() < part["Allocation Absolute"].sum()
                   for part in by_year.values()] for by_year in units.values()]
        table["Years above zero"] = [sum(years) for years in better]
        table["Number of years"] = [len(years) for years in better]
        table["Error of the allocation [kWh]"] = (
            next(iter(pooled.values()))["Allocation Absolute"].sum())
        table.insert(0, "Grouping", grouping)
        table.insert(1, "Class", name)
        tables.append(table.drop(columns=["Variant", "Scheme", "Years"]))
    out = pd.concat(tables, ignore_index=True)
    error = out["Error of the allocation [kWh]"]
    of_all = error.groupby([out["Grouping"], out["Arm"], out["Model"]]).transform("sum")
    out["Contribution to the skill"] = out["SkillMAE"] * error / of_all
    return out


def describe(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """What each class holds, and how the allocation does in it."""
    rows = []
    annual = annual_allocation(df)
    for grouping in GROUPINGS:
        if grouping not in labels:
            continue
        for name, index in labels.groupby(grouping, observed=True).groups.items():
            part = df.loc[index]
            metered, allocated = part[config.METERED], part[config.ALLOCATED]
            rows.append({
                "Grouping": grouping, "Class": name,
                "Records": len(part), "Records [%]": 100 * len(part) / len(df),
                "Locations": part[config.LOCATION_NUMBER].nunique(),
                "Locations [%]": 100 * (part[config.LOCATION_NUMBER].nunique()
                                        / df[config.LOCATION_NUMBER].nunique()),
                "Metered volume [%]": 100 * metered.sum() / df[config.METERED].sum(),
                "Median metered quantity [kWh]": metered.median(),
                "Median allocation of a whole year [kWh]": annual[index].median(),
                "Median days in the year": part["Periodlength (days)"].median(),
                "MAE of the allocation [kWh]": metrics.mae(metered, allocated),
                "sMAPE of the allocation": metrics.smape(metered, allocated),
                "Volume deviation of the allocation [%]":
                    metrics.volume_deviation(metered, allocated),
            })
    return pd.DataFrame(rows)
