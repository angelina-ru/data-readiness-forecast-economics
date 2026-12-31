"""Intervals for the accuracy of every stored forecast against the allocation, and the
comparison of the variants with the design itself.

Reads   04_Fits/runs/, 03_Encoded/features_stage2.pkl, MMMA_prices.csv,
        data/front_year_base_quotes.csv, data/second_year_base_quotes.csv
Writes  tables skill_intervals, skill_across_years, skill_differences,
        skill_differences_across_years

Usage:  python scripts/45_uncertainty.py [--context no_annual]
"""

from __future__ import annotations

import argparse

import pandas as pd

from readiness import benchmarks, config, inference, io


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", default="no_annual")
    args = parser.parse_args()

    features = io.read_features()
    by_year = inference.errors_by_year(features, args.context)
    samples = {str(year): units for year, units in by_year.items()}
    for scheme, years in [("loyo", config.YEARS), ("expanding", config.YEARS[1:])]:
        samples[f"{years[0]} to {years[-1]}"] = inference.pooled(by_year, years, scheme)

    results = []
    for years, units in samples.items():
        io.log(f"{years}: {len(units)} forecasts")
        results.append(inference.compare(units, years))
    skills, differences = (pd.concat(tables, ignore_index=True) for tables in zip(*results))
    # The expanding window takes its last year from the leave-one-year-out units.
    differences["Same fit"] = ((differences["Scheme"] == "expanding")
                               & (differences["Years"] == str(config.YEARS[-1])))

    single = [str(year) for year in config.YEARS]
    allocation = benchmarks.predictions(features, "loyo")
    missed = inference.allocation_error_by_year(
        allocation[allocation["Model"] == benchmarks.PERSISTENCE])
    across = inference.upper_limit_in_quantities(
        inference.across_years(skills[skills["Years"].isin(single)], "SkillMAE"), missed)
    # A year with the same fit on both sides says nothing about the difference between them.
    differences_across = inference.across_years(
        differences[differences["Years"].isin(single) & ~differences["Same fit"]], "Difference")

    io.write_table(skills, "skill_intervals")
    io.write_table(across, "skill_across_years")
    io.write_table(differences, "skill_differences")
    io.write_table(differences_across, "skill_differences_across_years")

    pd.set_option("display.width", 220)
    print(across[across["Variant"] == "main"][
        ["Scheme", "Stage", "Arm", "Model", "Mean", "Low", "High", "Years above zero",
         "Number of years", "High [kWh per location and year]",
         "High [EUR per location and year]"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
