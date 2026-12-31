"""Draw the four figures of the manuscript, and write the monthly prices they show.

Reads   result tables, 02_Cleaned/mmma_data_cleaned.pkl, the prices
Writes  outputs/figures/fig2…4, figA1 (.pdf and .png), table monthly_price_comparison

Usage:  python scripts/85_figures.py
"""

from readiness import figures, io, prices, style


def main() -> None:
    monthly = prices.monthly_by_settlement(io.read_cleaned())
    io.write_table(prices.monthly_comparison(monthly), "monthly_price_comparison")
    reports = figures.write_all(monthly)
    print(f"font: {style.font_report()}")
    for name, check, smallest_type, thinnest_line in reports:
        print(f"  {name}: {check['width_mm']:.2f} x {check['height_mm']:.2f} mm, "
              f"all fonts embedded: {check['all_embedded']}, Type 3: {check['type3']}, "
              f"smallest type {smallest_type:.1f} pt, thinnest line {thinnest_line:.2f} pt")


if __name__ == "__main__":
    main()
