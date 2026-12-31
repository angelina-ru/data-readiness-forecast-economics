"""Build the feature tables: every feature of both information stages for every record.

One table describes the effective period of each record, the other its whole period; the
second is used by the control units only.

All stages run on the full cleaned table: every join is a left join, so no stage is
evaluated on a different population than another.

Reads   02_Cleaned/
Writes  03_Encoded/features_stage2.pkl, features_full_period.pkl

Usage:  python scripts/20_features.py
"""

from __future__ import annotations

import pandas as pd

from readiness import config, features, io


def in_study_period(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["EndYear"].isin(config.YEARS)].reset_index(drop=True)


def main() -> None:
    inputs = [io.read_cleaned(), pd.read_pickle(io.DAILY_WEATHER),
              pd.read_pickle(io.DAY_AHEAD_PRICES), pd.read_pickle(io.REGIONAL_STATISTICS)]
    enriched = features.enrich(*inputs, pd.read_pickle(io.HOUSEHOLD_PROFILE))
    study = in_study_period(enriched)
    io.write_frame(study, io.FEATURES)
    io.write_frame(in_study_period(features.enrich_full_period(*inputs)),
                   io.FEATURES_FULL_PERIOD)

    print("Common sample")
    print(f"  all years      {len(enriched):>9,} records, "
          f"{enriched[config.LOCATION].nunique():>8,} market locations")
    print(f"  {config.YEARS[0]}-{config.YEARS[-1]}      {len(study):>9,} records, "
          f"{study[config.LOCATION].nunique():>8,} market locations")
    print(f"\nFeature table written to {io.FEATURES}")
    print(f"Features over the whole period written to {io.FEATURES_FULL_PERIOD}")


if __name__ == "__main__":
    main()
