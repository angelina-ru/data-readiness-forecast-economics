"""The synthetic data reach every step of the cleaning.

A step that removes nothing on the synthetic data would go unchecked by the chain run. The
tables are computed in a subprocess and not written, so `outputs/` stays untouched.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]

CASCADE = """
import pandas as pd
from readiness import cleaning, io
cleaned, counts, _ = cleaning.clean(pd.read_csv(io.SETTLEMENT_RECORDS))
print(cleaning.cascade(counts, cleaned).to_csv(index=False))
"""


def run(command: list[str], data_root: Path) -> str:
    env = {**os.environ, "DATA_ROOT": str(data_root),
           "PYTHONPATH": str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    return subprocess.run(command, check=True, cwd=REPO, capture_output=True, text=True,
                          env=env).stdout


def test_every_cleaning_step_removes_records(tmp_path):
    run([sys.executable, "tests/synthetic_data.py", str(tmp_path)], tmp_path)
    run([sys.executable, "scripts/00_combine_settlement_lists.py"], tmp_path)
    steps = pd.read_csv(io.StringIO(run([sys.executable, "-c", CASCADE], tmp_path)))

    # Rows starting with "raw" are counts of the extract, not steps.
    removing = steps[~steps["Step"].str.startswith("raw")]
    assert len(removing) == 9
    assert (removing["Removed"] > 0).all(), removing.to_string(index=False)
