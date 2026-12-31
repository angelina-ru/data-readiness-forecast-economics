"""Learning curve: accuracy against the share of training locations, one year held out.

The manuscript reports stage 1 for all three arms over all five held-out years:

    python scripts/70_learning_curve.py --arm with --stage 1 --folds 2019 2020 2021 2022 2023

Fits already stored are skipped. --summarise-only rebuilds the tables without fitting.

Reads   03_Encoded/features_stage2.pkl, 04_Fits/runs/main/*.json (chosen configurations)
Writes  04_Fits/curve/*.json; tables learning_curve_raw_…, learning_curve_baseline_…,
        learning_curve_…, learning_curve_marginal_return_…, learning_curve_summary_…
"""

from __future__ import annotations

import argparse

import pandas as pd

from readiness import config, folds, io, learning_curve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="strict")
    parser.add_argument("--stage", type=int, default=2)
    parser.add_argument("--folds", nargs="*", type=int, default=[config.TEST_YEAR],
                        help="held-out years to fit")
    parser.add_argument("--summarise-only", action="store_true")
    args = parser.parse_args()

    if not args.summarise_only:
        df = io.read_features()
        by_year = {f.year: f for f in folds.leave_one_year_out(df)}
        for year in args.folds:
            learning_curve.run_fold(df, by_year[year], args.arm, args.stage)

    curve, baselines = learning_curve.stored(args.arm, args.stage)
    summary = learning_curve.summary(curve)
    marginal = learning_curve.marginal_return(summary, baselines, args.arm, args.stage)
    across = learning_curve.across_folds(marginal, curve, baselines, args.arm, args.stage)
    suffix = f"s{args.stage}_{args.arm}"
    io.write_table(curve, f"learning_curve_raw_{suffix}")
    io.write_table(baselines, f"learning_curve_baseline_{suffix}")
    io.write_table(summary, f"learning_curve_{suffix}")
    io.write_table(marginal, f"learning_curve_marginal_return_{suffix}")
    io.write_table(across, f"learning_curve_summary_{suffix}")

    pd.set_option("display.width", 220)
    print(across.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
