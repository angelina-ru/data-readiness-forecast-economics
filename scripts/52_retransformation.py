"""Accuracy, volume and cost of the models under each return from the log target to kWh, at
stage 1 with the allocation available.

Reads   04_Fits/runs/{main,raw_target,absolute_error}/, MMMA_prices.csv,
        data/front_year_base_quotes.csv, data/second_year_base_quotes.csv
Writes  tables retransformation, smearing_factors

Usage:  python scripts/52_retransformation.py [--context no_annual]
"""

from __future__ import annotations

import argparse

import pandas as pd

from readiness import io, retransformation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", default="no_annual")
    args = parser.parse_args()

    by_return, factors = retransformation.forecasts(args.context)
    table = retransformation.compare(by_return, factors)
    io.write_table(table, "retransformation")
    io.write_table(factors, "smearing_factors")

    pd.set_option("display.width", 220)
    print(table.drop(columns=["Volume Deviation [kWh]"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
