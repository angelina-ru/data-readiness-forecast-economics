"""The feature selection under other weightings of its three importance criteria.

The first run fits the size search of every weighting (about an hour or two on the real
data); each arm and held-out year is stored as it finishes.

Reads   03_Encoded/features_stage2.pkl, 04_Fits/selection_weightings/
Writes  04_Fits/selection_weightings/ (missing results)
        tables selection_weighting, selection_weighting_by_fold, selection_criteria_by_fold

Usage:  python scripts/26_selection_weighting.py
"""

from __future__ import annotations

import pandas as pd

from readiness import io, weighting

CONTEXT = "no_annual"


def main() -> None:
    results = weighting.stored(io.read_features(), CONTEXT)
    by_fold = weighting.by_fold(results, CONTEXT)
    summary = weighting.by_weighting(by_fold)
    io.write_table(summary, "selection_weighting")
    io.write_table(by_fold, "selection_weighting_by_fold")
    io.write_table(weighting.criteria_by_fold(results), "selection_criteria_by_fold")

    pd.set_option("display.width", 250)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
