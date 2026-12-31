"""Clean the settlement records.

Reads   01_Raw/MMMA_data_raw.csv, and where it exists the clearing register
        (02_Cleaned/clearing_data_cleaned.pkl or 01_Raw/BiLa_data_raw.csv)
Writes  02_Cleaned/mmma_data_cleaned.pkl
        tables cleaning_steps, sample_sizes, previous_period_filter_by_year,
        previous_period_comparison

Usage:  python scripts/10_clean.py
"""

from __future__ import annotations

import pandas as pd

from readiness import cleaning, io


def main() -> None:
    cleaned, counts, candidates = cleaning.clean(pd.read_csv(io.SETTLEMENT_RECORDS))
    by_year = cleaning.previous_period_filter_by_year(candidates)
    comparison = cleaning.compare_by_previous_period(candidates, io.read_clearing_register())
    sizes = cleaning.sample_sizes(cleaned)
    steps = cleaning.cascade(counts, cleaned)
    io.write_table(sizes, "sample_sizes")
    io.write_table(steps, "cleaning_steps")
    io.write_table(by_year, "previous_period_filter_by_year")
    io.write_table(comparison, "previous_period_comparison")
    # Written last: the grouping above consolidates the frame's storage, which changes the
    # bytes of the pickle but no value.
    io.write_frame(cleaned, io.CLEANED)

    pd.set_option("display.width", 200)
    print(steps.to_string(index=False))
    print("\nRecords removed for want of a preceding period, by settlement year")
    print(by_year.to_string(index=False))
    print("\nRecords of the study period with and without a preceding period")
    print(comparison.round(2).T.to_string(header=False))
    print("\nStudy period")
    print(sizes.to_string(index=False))


if __name__ == "__main__":
    main()
