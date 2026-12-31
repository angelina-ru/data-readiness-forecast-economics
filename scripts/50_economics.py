"""Cost of the stored forecasts under the settlement, for one stage and arm, and of the
simple forecasts.

Reads   04_Fits/runs/main/, 03_Encoded/features_stage2.pkl, MMMA_prices.csv,
        data/front_year_base_quotes.csv, data/second_year_base_quotes.csv
Writes  tables economics_<scheme>_s<stage>_<arm>, economics_misprocurement_by_year_…,
        economics_concordance_…, economics_concordance_correlations_…,
        economics_benchmarks, economics_benchmarks_by_year

Usage:  python scripts/50_economics.py [--stage 1] [--arm with] [--scheme loyo]
                                       [--context no_annual]
"""

from __future__ import annotations

import argparse

import pandas as pd

from readiness import benchmarks, economics, io, store


def benchmark_costs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cost of the simple forecasts and of the allocation, in total and by year, with
    the recalibration on all other years and on the earlier years only."""
    features = io.read_features()
    totals, yearly = [], []
    for scheme in ("loyo", "expanding"):
        frame = economics.forecasts_by_record(benchmarks.predictions(features, scheme))
        names = economics.scenarios(frame)
        for tables, costs in [(totals, economics.cost_by_scenario(frame, names)),
                              (yearly, economics.misprocurement_by_year(frame, names))]:
            costs.insert(0, "Scheme", scheme)
            tables.append(costs)
    return pd.concat(totals, ignore_index=True), pd.concat(yearly, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", default="loyo")
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--arm", default="with")
    parser.add_argument("--context", default="no_annual")
    args = parser.parse_args()

    frame = economics.forecasts_by_record(
        store.collect_predictions(args.scheme, args.stage, args.arm, args.context))
    if frame.empty:
        raise SystemExit(f"no predictions for stage {args.stage}, arm {args.arm}")
    names = economics.scenarios(frame)

    costs = economics.cost_by_scenario(frame, names)
    costs.insert(0, "Stage", args.stage)
    costs.insert(1, "Arm", args.arm)
    concordance, correlations = economics.rank_against_accuracy(frame, costs, names)
    concordance.insert(0, "Stage", args.stage)
    concordance.insert(1, "Arm", args.arm)

    suffix = f"{args.scheme}_s{args.stage}_{args.arm}"
    io.write_table(costs, f"economics_{suffix}")
    io.write_table(economics.misprocurement_by_year(frame, names),
                   f"economics_misprocurement_by_year_{suffix}")
    io.write_table(concordance, f"economics_concordance_{suffix}")
    io.write_table(pd.DataFrame([{"Stage": args.stage, "Arm": args.arm, "Comparison": k,
                                  "Spearman": v} for k, v in correlations.items()]),
                   f"economics_concordance_correlations_{suffix}")

    totals, yearly = benchmark_costs()
    io.write_table(totals, "economics_benchmarks")
    io.write_table(yearly, "economics_benchmarks_by_year")

    pd.set_option("display.width", 220)
    print(concordance[["Scenario", "sMAPE", "Rank by accuracy", "Rank by total cost",
                       "Rank by mis-procurement"]].round(3).to_string(index=False))
    for name, value in correlations.items():
        print(f"  Spearman, {name}: {value:+.3f}")
    print(totals[["Scheme", "Scenario", "Volume Deviation [kWh]", "Total Cost [EUR]",
                  "Signed Regret [EUR]", "Mis-procurement Cost [EUR]"]]
          .round(0).to_string(index=False))


if __name__ == "__main__":
    main()
