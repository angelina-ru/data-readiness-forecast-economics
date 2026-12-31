"""Typeset the manuscript tables from the result tables.

Reads   outputs/tables/*.csv
Writes  outputs/tables/latex/table2…8, tableA1…A16

Usage:  python scripts/80_tables.py
"""

from readiness import tables


def main() -> None:
    tables.write_all()
    print(f"written to {tables.LATEX_DIR}")


if __name__ == "__main__":
    main()
