"""Sensitivity of the economic result to the purchase schedule and to single years, and the
reach and the influence of a gap in the forward quotes, if there is one.

Reads   02_Cleaned/mmma_data_cleaned.pkl, MMMA_prices.csv,
        data/front_year_base_quotes.csv, data/second_year_base_quotes.csv
Writes  tables procurement_sensitivity, cost_derivative_by_year, procurement_sign_robustness,
        allocation_regret_by_schedule, allocation_regret_by_schedule_and_year,
        allocation_regret_without_years, price_gap_coverage, price_gap_coverage_by_year,
        price_gap_bounds, purchase_window_length

Usage:  python scripts/55_procurement.py
"""

from __future__ import annotations

import pandas as pd

from readiness import config, io, procurement

GAP_TABLES = ("price_gap_coverage.csv", "price_gap_coverage_by_year.csv",
              "price_gap_bounds.csv", "latex/tableA16_price_gap.tex")


def main() -> None:
    df = procurement.study_records(io.read_cleaned())
    by_schedule = procurement.procurement_by_schedule(df)

    sensitivity = procurement.sensitivity(df, by_schedule)
    robustness = procurement.sign_robustness(sensitivity)
    io.write_table(sensitivity, "procurement_sensitivity")
    io.write_table(procurement.cost_derivative_by_year(sensitivity), "cost_derivative_by_year")
    io.write_table(robustness, "procurement_sign_robustness")

    totals, by_year = procurement.allocation_regret(df, by_schedule)
    io.write_table(totals, "allocation_regret_by_schedule")
    io.write_table(by_year, "allocation_regret_by_schedule_and_year")
    without_years = procurement.regret_without_years(by_year)
    io.write_table(without_years, "allocation_regret_without_years")

    gap = procurement.quote_gap() is not None
    if gap:
        coverage, coverage_by_year = procurement.gap_coverage(df)
        io.write_table(coverage, "price_gap_coverage")
        io.write_table(coverage_by_year, "price_gap_coverage_by_year")
        bounds = procurement.gap_bounds(df)
        io.write_table(bounds, "price_gap_bounds")
    else:    # tables of an earlier series with a gap no longer apply
        for name in GAP_TABLES:
            (config.TABLE_DIR / name).unlink(missing_ok=True)

    length = procurement.window_length(df)
    io.write_table(length, "purchase_window_length")

    pd.set_option("display.width", 220)
    print(sensitivity.pivot(index="Year", columns="Schedule",
                            values="Marginal cost of forecast volume [EUR/kWh]")
          .round(4).to_string())
    print()
    print(robustness.to_string(index=False))
    print()
    print("Allocation against a perfect forecast, million EUR, by years left out")
    print(without_years.pivot(index="Schedule", columns="Years left out",
                              values="Difference [million EUR]").round(3).to_string())
    print()
    if gap:
        print(coverage.to_string(index=False))
        print()
        print(bounds.round(3).to_string(index=False))
        print()
    print(length.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
