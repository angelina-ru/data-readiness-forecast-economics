"""The comparison must catch a changed number and must not flag a change of format."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "compare_to_reference.py"
spec = importlib.util.spec_from_file_location("compare_to_reference", SCRIPT)
compare_to_reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_to_reference)


def status(tmp_path: Path, name: str, reference: str, current: str) -> tuple[str, str]:
    (tmp_path / "ref").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cur").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ref" / name).write_text(reference, encoding="utf-8")
    (tmp_path / "cur" / name).write_text(current, encoding="utf-8")
    rows = compare_to_reference.compare(tmp_path / "ref", tmp_path / "cur")
    (_, result, detail), = rows
    return result, detail


def test_identical_csv(tmp_path):
    assert status(tmp_path, "t.csv", "a,b\n1,2.5\n", "a,b\n1,2.5\n")[0] == "identical"


def test_formatting_and_column_order_are_equal(tmp_path):
    result, _ = status(tmp_path, "t.csv", "a,b\n1,2.5\n", "b,a\n2.5000000000001,1\n")
    assert result == "equal"


def test_changed_number_in_csv(tmp_path):
    result, detail = status(tmp_path, "t.csv", "a,b\n1,2.5\n3,4\n", "a,b\n1,2.5\n3,4.001\n")
    assert result == "different"
    assert "row 1" in detail and "'b'" in detail


def test_changed_number_in_tex(tmp_path):
    result, detail = status(tmp_path, "t.tex", "x & 0.93 \\\\\n", "x & 0.94 \\\\\n")
    assert result == "different" and "line 1" in detail


def test_run_times_in_json_are_ignored(tmp_path):
    a = json.dumps({"fit_seconds": 1.0, "rows": 5})
    b = json.dumps({"fit_seconds": 2.0, "rows": 5})
    assert status(tmp_path / "timing", "u.json", a, b)[0] == "equal"
    c = json.dumps({"fit_seconds": 1.0, "rows": 6})
    assert status(tmp_path / "value", "u.json", a, c)[0] == "different"


def test_run_time_columns_are_ignored(tmp_path):
    result, _ = status(tmp_path, "t.csv", "a,seconds\n1,2.2\n", "a,seconds\n1,2.3\n")
    assert result == "equal"


def test_pickle_values(tmp_path):
    for side, value in (("ref", 1.0), ("cur", 1.0 + 1e-12)):
        (tmp_path / side).mkdir()
        pd.DataFrame({"x": [value]}).to_pickle(tmp_path / side / "f.pkl", protocol=4 if
                                               side == "ref" else 5)
    (_, result, _), = compare_to_reference.compare(tmp_path / "ref", tmp_path / "cur")
    assert result == "equal"


def test_missing_and_extra(tmp_path):
    (tmp_path / "ref").mkdir()
    (tmp_path / "cur").mkdir()
    (tmp_path / "ref" / "only_ref.csv").write_text("a\n1\n")
    (tmp_path / "cur" / "only_cur.csv").write_text("a\n1\n")
    rows = dict((n, s) for n, s, _ in compare_to_reference.compare(tmp_path / "ref",
                                                                  tmp_path / "cur"))
    assert rows == {"only_ref.csv": "missing", "only_cur.csv": "extra"}
