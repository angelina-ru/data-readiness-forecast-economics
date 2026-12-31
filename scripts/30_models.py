"""Fit every model unit, resuming wherever a previous run stopped.

A unit already in the store is skipped; each unit is stored as soon as it finishes, so an
interruption costs at most the unit in flight. A unit that fails is reported and left
missing, and the run continues.

Reads   03_Encoded/features_stage2.pkl, features_full_period.pkl
Writes  04_Fits/runs/<variant>/<unit>.json, <unit>.parquet

Usage:
    python scripts/30_models.py                          default blocks, every model
    python scripts/30_models.py --models RF LGBM         restrict the models (to split a run)
    python scripts/30_models.py --blocks chronological   restrict or change the blocks

`readiness.runs.BLOCKS` lists the blocks. Processes that share no block or no model can run at
the same time.
"""

from __future__ import annotations

import argparse
import time

from readiness import folds, io, models, runs, store


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", choices=list(models.CANDIDATES),
                        default=list(models.CANDIDATES))
    parser.add_argument("--blocks", nargs="*", choices=list(runs.BLOCKS),
                        default=list(runs.DEFAULT_BLOCKS))
    args = parser.parse_args()

    df = io.read_features()
    # The same records in the same order, so the folds of one table hold for the other.
    full_period = io.read_features_full_period()
    splits = {(fold.scheme, fold.year): fold
              for fold in folds.leave_one_year_out(df) + folds.expanding_window(df)}
    planned = runs.plan(args.blocks, args.models)
    io.log(f"{len(planned)} units planned, "
           f"{sum(store.is_complete(u) for u in planned)} already on disk")

    for index, unit in enumerate(planned, start=1):
        if store.is_complete(unit):
            continue
        io.log(f"({index}/{len(planned)}) {unit.variant} {unit.key}")
        started = time.perf_counter()
        try:
            table = full_period if unit.variant == "full_period" else df
            runs.run_unit(unit, table, splits[unit.scheme, unit.fold])
            io.log(f"    done in {time.perf_counter() - started:.0f} s")
        except Exception as error:  # the unit stays missing and is retried on the next run
            io.log(f"    FAILED: {type(error).__name__}: {error}")

    missing = [f"{u.variant} {u.key}" for u in planned if not store.is_complete(u)]
    io.log(f"finished; {len(planned) - len(missing)} of {len(planned)} units complete")
    if missing:
        io.log(f"still missing: {missing[:10]}")


if __name__ == "__main__":
    main()
