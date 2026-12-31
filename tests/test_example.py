"""The example: its files are those of the generator, and the comparison fails when it should."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "example"))

import run_example  # noqa: E402
from compare_to_reference import compare  # noqa: E402


def test_sources_are_what_the_generator_writes(tmp_path):
    subprocess.run([sys.executable, str(REPO / "tests" / "synthetic_data.py"), str(tmp_path)],
                   check=True, capture_output=True)
    rows = compare(run_example.SOURCES, tmp_path / "00_Sources")
    # The bytes of a workbook depend on the compression library, so only its presence counts.
    different = [name for name, status, _ in rows
                 if status not in ("identical", "equal")
                 and not (status == "different" and name.endswith(".xlsx"))]
    assert not different


def test_no_market_location_number_is_valid():
    from synthetic_data import market_location_number
    for i in range(1000):
        digits = [int(d) for d in market_location_number(i)]
        assert len(digits) == 11
        total = sum(digits[0:10:2]) + 2 * sum(digits[1:10:2])
        assert digits[10] != -total % 10


def test_only_tables_without_models_have_to_agree():
    assert run_example.report([("cleaning_steps.csv", "equal", ""),
                               ("accuracy_summary_loyo.csv", "different", "")])
    assert not run_example.report([("cleaning_steps.csv", "different", "")])
    assert not run_example.report([("accuracy_summary_loyo.csv", "missing", "")])
