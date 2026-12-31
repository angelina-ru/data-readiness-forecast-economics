"""Combine the settlement lists of the distribution system operator into one table.

Reads   00_Sources/settlement_lists/**/*.xlsx, without the files named in exclude.txt
Writes  01_Raw/MMMA_data_raw.csv

Usage:  python scripts/00_combine_settlement_lists.py
"""

from __future__ import annotations

from readiness import io, sources


def main() -> None:
    files = sources.settlement_list_files()
    records = sources.settlement_records()
    io.SETTLEMENT_RECORDS.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(io.SETTLEMENT_RECORDS, index=False)
    print(f"{len(files)} lists, {len(records):,} records, {records.shape[1]} columns "
          f"written to {io.SETTLEMENT_RECORDS}")


if __name__ == "__main__":
    main()
