"""Fold-wise feature selection, and the tables that describe it.

For every ablation arm, covariate context and held-out year, the candidates of the enriched
stage are ranked and cut on the training years of the fold. A selection already in the
store is read rather than fitted again.

Reads   03_Encoded/features_stage2.pkl, 04_Fits/selections/
Writes  04_Fits/selections/ (missing selections)
        tables selection_scores_by_fold, importance_selection_frequency_{no_annual,full},
        importance_selection_by_fold_no_annual, importance_ranking_by_fold_no_annual,
        importance_selection_size_no_annual

Usage:  python scripts/25_selection.py
"""

from __future__ import annotations

import pandas as pd

from readiness import io, selection

# The fold-level tables feed the figure of the selection, which shows the primary pool.
FIGURE_CONTEXT = "no_annual"


def main() -> None:
    df = io.read_features()
    io.write_table(selection.scores_by_fold(df), "selection_scores_by_fold")

    pd.set_option("display.width", 220)
    for context in ("no_annual", "full"):
        chosen = selection.stored_selections(df, context)
        frequency = selection.selection_frequency(chosen, context)
        io.write_table(frequency, f"importance_selection_frequency_{context}")
        if context == FIGURE_CONTEXT:
            io.write_table(selection.selection_by_fold(chosen, context),
                           f"importance_selection_by_fold_{context}")
            io.write_table(selection.ranking_by_fold(chosen, context),
                           f"importance_ranking_by_fold_{context}")
            io.write_table(selection.size_curve(chosen, context),
                           f"importance_selection_size_{context}")

        print(f"\nFolds in which each candidate was kept, context '{context}'")
        print(frequency.pivot_table(index=["Origin", "Feature"], columns="Arm",
                                    values="Folds kept", fill_value=0).to_string())


if __name__ == "__main__":
    main()
