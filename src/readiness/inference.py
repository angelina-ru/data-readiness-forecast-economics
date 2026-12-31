"""How certain the accuracy of the forecasts is, within a year and across years.

Within a set of years: market locations are drawn with replacement, each with all its
records, and every forecast is compared with the allocation on the same draw. Every
forecast of the same years sees the same draws, so two forecasts can be compared as well.
Across years: the skill of each year is one observation, with a t interval around the mean.
This interval carries the year-to-year variation, which the first cannot see.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

from . import benchmarks, config, evaluation, metrics, prices

DRAWS = 100 if config.SMOKE else 2000
BATCH = 50          # draws held in memory at a time
LEVEL = 0.95
VARIANTS = ("main", "degree_days", "raw_target", "absolute_error", "full_period")
SCHEMES = ("loyo", "expanding")
UNIT = ["Variant", "Scheme", "Stage", "Arm", "Model"]
ERRORS = ["Absolute", "Symmetric"]


def location_errors(records: pd.DataFrame) -> pd.DataFrame:
    """Per market location the summed absolute and symmetric percentage errors of the
    forecast and of the allocation, and the number of records."""
    actual, forecast = records["Actual [kWh]"], records["Predicted [kWh]"]
    allocation = records[config.ALLOCATED]
    return pd.DataFrame({
        "Absolute": (forecast - actual).abs(),
        "Symmetric": 100 * metrics.symmetric_errors(actual, forecast),
        "Allocation Absolute": (allocation - actual).abs(),
        "Allocation Symmetric": 100 * metrics.symmetric_errors(actual, allocation),
        "Records": 1.0,
    }, index=records.index).groupby(records[config.LOCATION_NUMBER]).sum()


def over_years(by_year: list[pd.DataFrame]) -> pd.DataFrame:
    """The `location_errors` of several years added up per location."""
    return pd.concat(by_year).groupby(level=0).sum()


def _counts(locations: int, draws: int, seed: int) -> Iterator[np.ndarray]:
    """How often each location is drawn, one row per draw, in batches."""
    rng = np.random.default_rng(seed)
    for start in range(0, draws, BATCH):
        picks = rng.integers(0, locations, size=(min(BATCH, draws - start), locations))
        yield np.stack([np.bincount(row, minlength=locations) for row in picks]).astype(float)


def bootstrap(units: list[pd.DataFrame], draws: int = DRAWS, seed: int = config.RANDOM_SEED
              ) -> tuple[np.ndarray, np.ndarray]:
    """The MAE skill and the sMAPE difference to the allocation of every unit, one row per
    draw and one column per unit; the first row is the sample itself.

    `units` are `location_errors` of forecasts for the same records.
    """
    first = units[0]
    reference = ["Allocation Absolute", "Allocation Symmetric", "Records"]
    for errors in units[1:]:
        if not (errors.index.equals(first.index)
                and np.allclose(errors[reference], first[reference])):
            raise ValueError("the units do not cover the same records")
    allocation = first[reference].to_numpy()
    absolute, symmetric = (np.column_stack([errors[name] for errors in units])
                           for name in ERRORS)

    skill, difference = [], []
    sample = np.ones((1, len(first)))
    for counts in (sample, *_counts(len(first), draws, seed)):
        total = counts @ allocation
        skill.append(1 - counts @ absolute / total[:, [0]])
        difference.append((counts @ symmetric - total[:, [1]]) / total[:, [2]])
    return np.concatenate(skill), np.concatenate(difference)


def limits(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The percentile interval of each column of `bootstrap`, without its first row."""
    tail = 50 * (1 - LEVEL)
    low, high = np.percentile(draws[1:], [tail, 100 - tail], axis=0)
    return low, high


def counterpart(unit: tuple) -> tuple | None:
    """The unit another one is compared with: a variant or the expanding window with the
    design itself at the same stage, stage 2 of the design with its stage 1."""
    variant, scheme, stage, arm, model = unit
    if (variant, scheme) != ("main", "loyo"):
        return "main", "loyo", stage, arm, model
    return ("main", "loyo", 1, arm, model) if stage == 2 else None


def errors_by_year(features: pd.DataFrame, context: str
                   ) -> dict[int, dict[tuple, pd.DataFrame]]:
    """The `location_errors` of every stored and simple forecast, by year and unit."""
    by_year = {year: {} for year in config.YEARS}

    def add(predictions: pd.DataFrame, *configuration) -> None:
        predictions = predictions[predictions["Seed"] == config.RANDOM_SEED]
        for (model, year), part in predictions.groupby(["Model", "Fold"]):
            by_year[year][(*configuration, model)] = location_errors(part)

    for scheme in SCHEMES:
        add(benchmarks.predictions(features, scheme), "main", scheme, 0, "benchmark")
    for variant, scheme, stage, arm in product(VARIANTS, SCHEMES, evaluation.STAGES,
                                               evaluation.ARM_ORDER):
        predictions = evaluation.collect(scheme, stage, arm, context, variant)
        if not predictions.empty:
            add(predictions, variant, scheme, stage, arm)
    return by_year


def pooled(by_year: dict, years: tuple[int, ...], scheme: str) -> dict[tuple, pd.DataFrame]:
    """The errors over several years of the units that cover all of them: those of the
    scheme and those they are compared with."""
    complete = set.intersection(*(set(by_year[year]) for year in years))
    wanted = [unit for unit in by_year[years[0]] if unit in complete and unit[1] == scheme]
    wanted += [other for other in map(counterpart, wanted)
               if other in complete and other not in wanted]
    return {unit: over_years([by_year[year][unit] for year in years])
            for unit in wanted}


def compare(units: dict[tuple, pd.DataFrame], years: str
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Skill and sMAPE difference of every unit with their intervals, and the difference in
    skill to the `counterpart` of each unit that has one."""
    names = list(units)
    skill, smape = bootstrap(list(units.values()))
    size = next(iter(units.values()))["Records"]
    table = pd.DataFrame(names, columns=UNIT)
    table["Years"], table["Records"], table["Locations"] = years, int(size.sum()), len(size)
    for name, draws in [("SkillMAE", skill), ("sMAPE difference", smape)]:
        table[name] = draws[0]
        table[f"{name} low"], table[f"{name} high"] = limits(draws)

    rows = []
    for column, unit in enumerate(names):
        other = counterpart(unit)
        if other not in units:
            continue
        gain = skill[:, [column]] - skill[:, [names.index(other)]]
        low, high = limits(gain)
        rows.append({
            **dict(zip(UNIT, unit)), "Years": years,
            "SkillMAE": skill[0, column], "SkillMAE compared with": skill[0, names.index(other)],
            "Difference": gain[0, 0], "Difference low": low[0], "Difference high": high[0],
        })
    return table, pd.DataFrame(rows)


def year_level(values: np.ndarray) -> dict[str, float]:
    """Mean of yearly values with its t interval, their range and how many are positive."""
    values = np.asarray(values, dtype=float)
    count, mean = len(values), values.mean()
    half = (stats.t.ppf((1 + LEVEL) / 2, count - 1) * values.std(ddof=1) / np.sqrt(count)
            if count > 1 else np.nan)
    return {"Number of years": count, "Mean": mean, "Low": mean - half, "High": mean + half,
            "Lowest year": values.min(), "Highest year": values.max(),
            "Years above zero": int((values > 0).sum())}


def across_years(yearly: pd.DataFrame, column: str) -> pd.DataFrame:
    """`year_level` of one column of a table with one row per unit and year."""
    rows = [{**dict(zip(UNIT, unit)), "Years": f"{part['Years'].min()} to {part['Years'].max()}",
             **year_level(part[column])}
            for unit, part in yearly.groupby(UNIT, sort=False)]
    return pd.DataFrame(rows)


def allocation_error_by_year(records: pd.DataFrame) -> pd.DataFrame:
    """What the allocation missed in each year: the absolute error in kWh and its
    mis-procurement in EUR, both for the part of the period in the year it ends in, and the
    number of locations. `records` hold each record once."""
    priced = prices.attach_prices(records)
    error = (priced[config.ALLOCATED] - priced["Actual [kWh]"]).abs()
    spread = (priced["Forward Price [EUR/kWh]"] - priced["Settlement Price [EUR/kWh]"]).abs()
    out = pd.DataFrame({"Absolute error [kWh]": error, "Mis-procurement [EUR]": error * spread}
                       ).groupby(priced["Fold"]).sum()
    out["Locations"] = priced.groupby("Fold")[config.LOCATION_NUMBER].nunique()
    return out


def upper_limit_in_quantities(across: pd.DataFrame, missed: pd.DataFrame) -> pd.DataFrame:
    """The upper limit of the mean skill as a quantity and an amount: the share of the
    allocation's error it stands for, on average over the years of the row. The amount
    assumes that the error shrinks by this share at every spread."""
    out = across.copy()
    for row, years in out["Years"].items():
        first, last = (int(year) for year in years.split(" to "))
        part = missed.loc[first:last]
        share, locations = out.loc[row, "High"], part["Locations"].sum()
        out.loc[row, "High [kWh per location and year]"] = (
            share * part["Absolute error [kWh]"].sum() / locations)
        out.loc[row, "High [EUR per location and year]"] = (
            share * part["Mis-procurement [EUR]"].sum() / locations)
        out.loc[row, "High [EUR per year]"] = share * part["Mis-procurement [EUR]"].mean()
    return out
