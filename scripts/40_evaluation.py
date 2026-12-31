"""Accuracy tables from the predictions in the store, with the simple forecasts beside them.

Runs on whatever units are stored, so it can be called while fitting is in progress.

Reads   04_Fits/runs/{main,absolute_error}/, 03_Encoded/features_stage2.pkl
Writes  tables accuracy_by_fold_<scheme>, accuracy_summary_<scheme>, clip_binding_<scheme>,
        accuracy_seed_spread_<scheme> where units were repeated at further seeds; the first
        and the last also with the ending _absolute_error for the control

Usage:  python scripts/40_evaluation.py [--scheme loyo] [--context no_annual]
"""

from __future__ import annotations

import argparse

import pandas as pd

from readiness import benchmarks, evaluation, io


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", default="loyo")
    parser.add_argument("--context", default="no_annual")
    args = parser.parse_args()

    simple = benchmarks.predictions(io.read_features(), args.scheme)
    folds = evaluation.per_fold(args.scheme, args.context, simple)
    if set(folds["Stage"]) == {0}:
        raise SystemExit("no finished units found for this scheme and context")
    summary = evaluation.summarise(folds)
    io.write_table(folds, f"accuracy_by_fold_{args.scheme}")
    io.write_table(summary, f"accuracy_summary_{args.scheme}")
    spread = evaluation.seed_spread(folds)
    if not spread.empty:
        io.write_table(spread, f"accuracy_seed_spread_{args.scheme}")
    control = evaluation.per_fold(args.scheme, args.context, variant="absolute_error")
    if not control.empty:
        io.write_table(control, f"accuracy_by_fold_{args.scheme}_absolute_error")
        spread = evaluation.seed_spread(control)
        if not spread.empty:
            io.write_table(spread, f"accuracy_seed_spread_{args.scheme}_absolute_error")
    binding = evaluation.clip_binding(args.scheme, args.context)
    if not binding.empty:
        io.write_table(binding, f"clip_binding_{args.scheme}")

    pd.set_option("display.width", 220)
    print(summary[["Stage", "Arm", "Model", "sMAPE", "MAE", "WAPE", "SkillMAE",
                   "SkillRMSE", "VolumeDeviation", "Folds"]].round(3).to_string(index=False))
    if not binding.empty:
        overall = binding.iloc[-1]
        print(f"\nClip to the training range: {overall['Bound share [%]']:.6f} % of "
              f"{overall['Held-out records']:,} held-out records, over "
              f"{len(binding) - 1} units")


if __name__ == "__main__":
    main()
