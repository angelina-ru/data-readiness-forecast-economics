"""Prepare the public sources: prices, weather, regional statistics, household profile.

Reads   00_Sources/Mehr-Mindermengen-Preise-Strom_02-2025.csv, Day-ahead-prices/*.csv,
        weather_data_raw.csv, statistical_data_raw.csv, load_profileH0.csv
Writes  MMMA_prices.csv, 02_Cleaned/{dayaheadprice,meteorological,statistical}_data_cleaned.pkl,
        02_Cleaned/household_profile_cleaned.pkl

Usage:  python scripts/05_prepare_sources.py
"""

from __future__ import annotations

from readiness import io, sources


def main() -> None:
    sources.settlement_prices().to_csv(io.SETTLEMENT_PRICES, index=False)
    io.write_frame(sources.day_ahead_monthly(), io.DAY_AHEAD_PRICES)
    io.write_frame(sources.daily_weather(), io.DAILY_WEATHER)
    io.write_frame(sources.regional_statistics(), io.REGIONAL_STATISTICS)
    io.write_frame(sources.household_profile(), io.HOUSEHOLD_PROFILE)
    for path in (io.SETTLEMENT_PRICES, io.DAY_AHEAD_PRICES, io.DAILY_WEATHER,
                 io.REGIONAL_STATISTICS, io.HOUSEHOLD_PROFILE):
        print(f"written {path}")


if __name__ == "__main__":
    main()
