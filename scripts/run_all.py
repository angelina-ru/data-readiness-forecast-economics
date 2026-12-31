"""Run the chain from the sources to the manuscript tables and figures, in order.

By default no model is fitted: the models, the learning curve and the feature selections are
read from the store (a selection missing from it is fitted). With --fit the model units and
the learning curve are fitted first, skipping whatever is already stored.

Each step runs as its own process; a failed step is reported and the run continues.

Usage:
    python scripts/run_all.py            from the sources, with the stored model fits
    python scripts/run_all.py --fit      fit what is missing as well (days on the real data)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from readiness import config, io

SCRIPTS = Path(__file__).resolve().parent
ARMS = ("with", "without", "strict")
YEARS = [str(year) for year in config.YEARS]

PREPARE = [
    ("settlement lists", ["00_combine_settlement_lists.py"]),
    ("public sources", ["05_prepare_sources.py"]),
    ("cleaning and sample sizes", ["10_clean.py"]),
    ("sample description", ["15_describe_sample.py"]),
    ("feature construction", ["20_features.py"]),
    ("feature selection", ["25_selection.py"]),
    ("feature selection under other weightings", ["26_selection_weighting.py"]),
]
FIT = [
    ("model units", ["30_models.py"]),
    ("repeats at further seeds", ["30_models.py", "--blocks", "repeat_primary",
                                  "repeat_ablation"]),
    ("control fitted on the absolute error", ["30_models.py", "--blocks", "absolute_error",
                                               "repeat_absolute_error"]),
    *[(f"learning curve fits, {arm}",
       ["70_learning_curve.py", "--arm", arm, "--stage", "1", "--folds", *YEARS])
      for arm in ARMS],
]
REPORT = [
    ("accuracy", ["40_evaluation.py"]),
    ("accuracy, trained on earlier years only", ["40_evaluation.py", "--scheme", "expanding"]),
    ("intervals and variants", ["45_uncertainty.py"]),
    ("accuracy by group of records", ["47_strata.py"]),
    ("economics, stage 1, allocation available", ["50_economics.py"]),
    ("return from the log target to kWh", ["52_retransformation.py"]),
    ("purchase schedules and the gap in the quotes", ["55_procurement.py"]),
    *[(f"learning curve, {arm}",
       ["70_learning_curve.py", "--arm", arm, "--stage", "1", "--summarise-only"])
      for arm in ARMS],
    ("manuscript tables in LaTeX", ["80_tables.py"]),
    ("figures", ["85_figures.py"]),
]


def run_step(name: str, call: list[str]) -> bool:
    started = time.perf_counter()
    result = subprocess.run([sys.executable, "-u", str(SCRIPTS / call[0]), *call[1:]],
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace")
    if result.returncode == 0:
        io.log(f"    done in {time.perf_counter() - started:.0f} s")
        return True
    io.log(f"    failed after {time.perf_counter() - started:.0f} s")
    for line in (result.stderr or result.stdout or "").strip().splitlines()[-12:]:
        print(f"      {line}")
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()

    steps = PREPARE + (FIT if args.fit else []) + REPORT
    started = time.perf_counter()
    failed = []
    for index, (name, call) in enumerate(steps, start=1):
        io.log(f"({index}/{len(steps)}) {name}")
        if not run_step(name, call):
            failed.append(name)
    io.log(f"finished in {(time.perf_counter() - started) / 60:.1f} min")
    if failed:
        raise SystemExit(f"steps that failed: {failed}")


if __name__ == "__main__":
    main()
