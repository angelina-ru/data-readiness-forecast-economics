"""Run the whole chain on the example data and compare the tables with the expected ones.

The data in `example/sources` are invented, so no number means anything; the run shows that the
code works from the settlement lists to the manuscript tables. It uses a small search, one
processor core and a folder of its own, `local/example_run`; `outputs/` stays untouched. See
`example/README.md`.

Usage:
    python example/run_example.py             run and compare with example/expected
    python example/run_example.py --update    write the sources and the expected tables anew

Exits with status 1 if a table is missing, or if a table that no model enters is different.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent
REPO = EXAMPLE.parent
sys.path[:0] = [str(REPO / "tests"), str(REPO / "tools")]

from compare_to_reference import compare  # noqa: E402
from run_chain import remove_folder, run_chain  # noqa: E402

SOURCES = EXAMPLE / "sources"
EXPECTED = EXAMPLE / "expected"
WORK = REPO / "local" / "example_run"

# Tables no fitted model enters; they have to agree on every computer. The others can deviate,
# because fits depend on the processor and the operating system.
WITHOUT_MODELS = {
    "allocation_regret_by_schedule.csv",
    "allocation_regret_by_schedule_and_year.csv",
    "allocation_regret_without_years.csv",
    "cleaning_steps.csv",
    "cost_derivative_by_year.csv",
    "economics_benchmarks.csv",
    "economics_benchmarks_by_year.csv",
    "latex/table2_preprocessing.tex",
    "latex/table3_sample_by_year.tex",
    "latex/table4_distributions.tex",
    "latex/table5_predictors.tex",
    "latex/table8_prices_by_year.tex",
    "latex/tableA15_excluded_records.tex",
    "latex/tableA16_price_gap.tex",
    "latex/tableA3_procurement_schedules.tex",
    "latex/tableA5_regret_by_year.tex",
    "learning_curve_baseline_s1_strict.csv",
    "learning_curve_baseline_s1_with.csv",
    "learning_curve_baseline_s1_without.csv",
    "monthly_price_comparison.csv",
    "previous_period_comparison.csv",
    "previous_period_filter_by_year.csv",
    "price_gap_bounds.csv",
    "price_gap_coverage.csv",
    "price_gap_coverage_by_year.csv",
    "procurement_sensitivity.csv",
    "procurement_sign_robustness.csv",
    "purchase_window_length.csv",
    "sample_by_year.csv",
    "sample_distributions.csv",
    "sample_sizes.csv",
    "strata_description.csv",
}


def update_sources() -> None:
    """Write the example data with the generator, in the layout of DATA_ROOT/00_Sources."""
    data = WORK.parent / "example_data"
    remove_folder(data)
    subprocess.run([sys.executable, str(REPO / "tests" / "synthetic_data.py"), str(data)],
                   check=True)
    remove_folder(SOURCES)
    shutil.copytree(data / "00_Sources", SOURCES)
    remove_folder(data)


def report(rows: list[tuple[str, str, str]]) -> bool:
    """Print the comparison; True if every table is there and those without models agree."""
    ok = True
    for title, part in (
            ("Tables without models, which have to agree",
             [row for row in rows if row[0] in WITHOUT_MODELS]),
            ("Tables with model results, which can deviate on another computer",
             [row for row in rows if row[0] not in WITHOUT_MODELS])):
        agree = sum(status in ("identical", "equal") for _, status, _ in part)
        print(f"\n{title}: {agree} of {len(part)} agree")
        for name, status, detail in part:
            if status not in ("identical", "equal"):
                print(f"    {name}: {status} {detail}")
            if status in ("missing", "extra") or (status == "different"
                                                  and name in WITHOUT_MODELS):
                ok = False
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()

    if args.update:
        update_sources()
    elif not EXPECTED.is_dir():
        raise SystemExit(f"{EXPECTED} is missing; --update writes it.")
    tables = run_chain(WORK, SOURCES) / "outputs" / "tables"
    if args.update:
        remove_folder(EXPECTED)
        shutil.copytree(tables, EXPECTED)
        print(f"expected tables written to {EXPECTED}")
        return

    if not report(compare(EXPECTED, tables)):
        raise SystemExit("\nThe example run does NOT agree with the expected tables.")
    print("\nThe example run is complete; every table without models agrees.")


if __name__ == "__main__":
    main()
