"""Describe the analysed sample: by settlement year, and its distributions.

Reads   02_Cleaned/mmma_data_cleaned.pkl
Writes  tables sample_by_year, sample_distributions

Usage:  python scripts/15_describe_sample.py
"""

from __future__ import annotations

import pandas as pd

from readiness import io, sample


def main() -> None:
    study = sample.study_records(io.read_cleaned())
    by_year = sample.by_year(study)
    distributions = sample.distributions(study)
    io.write_table(by_year, "sample_by_year")
    io.write_table(distributions, "sample_distributions")

    pd.set_option("display.width", 200)
    print(by_year.round(1).to_string(index=False))
    print()
    print(distributions.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
