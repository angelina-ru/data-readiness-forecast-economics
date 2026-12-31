"""Compare the outputs of a run with a reference, file by file.

Each file gets one status:

    identical   the bytes are the same
    equal       the values are the same within a relative and absolute tolerance of 1e-9
                (different formatting, column order, pickle framing, PDF timestamps)
    different   anything else; the first difference is reported
    missing     in the reference only
    extra       in the current run only

How "the values" are read depends on the file type: tables (CSV, pickle, Parquet) cell by
cell, text (TeX, Markdown) token by token with numbers compared as numbers, JSON field by
field, PNG pixel by pixel, PDF with its creation and modification dates removed. Fields and
columns whose name contains "seconds" are run times and are not compared.

Either side can be a directory or a path inside a git revision, written `git:REV:PATH`.

Usage:
    python tools/compare_to_reference.py REFERENCE CURRENT [--report FILE]

    # the tables of the last commit against a fresh local run
    python tools/compare_to_reference.py git:HEAD:outputs/tables outputs/tables

Exits with status 1 if any file is different, missing or extra.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

TOLERANCE = 1e-9
TEXT_SUFFIXES = {".tex", ".md", ".txt", ".log"}
NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
PDF_VOLATILE = re.compile(rb"/(CreationDate|ModDate) \([^)]*\)")


# Reading either side

def materialise(spec: str, scratch: Path) -> Path:
    """A local directory holding the files of `spec`."""
    if not spec.startswith("git:"):
        return Path(spec)
    _, revision, path = spec.split(":", 2)
    archive = subprocess.run(["git", "archive", revision, path], check=True,
                             capture_output=True).stdout
    target = scratch / revision.replace("/", "_")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")
    return target / path


def files(root: Path) -> dict[str, Path]:
    if root.is_file():
        return {root.name: root}
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}


# Value comparison

def close(a, b) -> bool:
    """Numbers within tolerance, NaN equal to NaN; anything else compared for equality."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        a, b = float(a), float(b)
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=TOLERANCE, abs_tol=TOLERANCE)
    return a == b


def compare_frames(ref: pd.DataFrame, cur: pd.DataFrame) -> str | None:
    """None if equal within tolerance, otherwise a description of the first difference."""
    if isinstance(ref, pd.Series):
        ref, cur = ref.to_frame(), cur.to_frame()
    ref = ref.drop(columns=[c for c in ref.columns if "seconds" in str(c)])
    cur = cur.drop(columns=[c for c in cur.columns if "seconds" in str(c)])
    if list(ref.columns) != list(cur.columns):
        if sorted(map(str, ref.columns)) != sorted(map(str, cur.columns)):
            return f"columns differ: {list(ref.columns)} vs {list(cur.columns)}"
        cur = cur[ref.columns]
    if ref.shape != cur.shape:
        return f"shape {ref.shape} vs {cur.shape}"
    if not ref.index.equals(cur.index):
        return "index differs"
    for column in ref.columns:
        a, b = ref[column], cur[column]
        if a.dtype != b.dtype and not (pd.api.types.is_numeric_dtype(a)
                                       and pd.api.types.is_numeric_dtype(b)):
            return f"column {column!r}: dtype {a.dtype} vs {b.dtype}"
        if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
            x, y = a.to_numpy(float, na_value=np.nan), b.to_numpy(float, na_value=np.nan)
            same = np.isclose(x, y, rtol=TOLERANCE, atol=TOLERANCE) | (np.isnan(x) & np.isnan(y))
        else:
            same = (a.astype(str) == b.astype(str)).to_numpy()
        if not same.all():
            row = int(np.flatnonzero(~same)[0])
            return (f"row {row}, column {column!r}: "
                    f"{a.iloc[row]!r} vs {b.iloc[row]!r}")
    return None


def compare_json(ref, cur, where: str = "") -> str | None:
    if isinstance(ref, dict) and isinstance(cur, dict):
        keys = [k for k in ref if "seconds" not in k]
        if set(keys) != {k for k in cur if "seconds" not in k}:
            return f"{where or 'top level'}: keys differ"
        for key in keys:
            found = compare_json(ref[key], cur[key], f"{where}/{key}")
            if found:
                return found
        return None
    if isinstance(ref, list) and isinstance(cur, list):
        if len(ref) != len(cur):
            return f"{where}: length {len(ref)} vs {len(cur)}"
        for i, (a, b) in enumerate(zip(ref, cur)):
            found = compare_json(a, b, f"{where}[{i}]")
            if found:
                return found
        return None
    return None if close(ref, cur) else f"{where}: {ref!r} vs {cur!r}"


def tokens(text: str) -> list[tuple[int, object]]:
    """Numbers as floats, everything else as whitespace-separated words, with line numbers."""
    out = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        position = 0
        for match in NUMBER.finditer(line):
            out += [(line_number, w) for w in line[position:match.start()].split()]
            out.append((line_number, float(match.group())))
            position = match.end()
        out += [(line_number, w) for w in line[position:].split()]
    return out


def compare_text(ref: str, cur: str) -> str | None:
    a, b = tokens(ref), tokens(cur)
    for (line, x), (_, y) in zip(a, b):
        if not close(x, y):
            return f"line {line}: {x!r} vs {y!r}"
    if len(a) != len(b):
        return f"{len(a)} tokens vs {len(b)}"
    return None


def compare_png(ref: Path, cur: Path) -> str | None:
    import matplotlib.image as image
    a, b = image.imread(ref), image.imread(cur)
    if a.shape != b.shape:
        return f"size {a.shape} vs {b.shape}"
    return None if np.array_equal(a, b) else "pixels differ"


def compare_values(ref: Path, cur: Path) -> str | None:
    """None if the two files hold the same values, otherwise the first difference."""
    suffix = ref.suffix.lower()
    if suffix == ".csv":
        return compare_frames(pd.read_csv(ref), pd.read_csv(cur))
    if suffix == ".pkl":
        return compare_frames(pd.read_pickle(ref), pd.read_pickle(cur))
    if suffix == ".parquet":
        return compare_frames(pd.read_parquet(ref), pd.read_parquet(cur))
    if suffix == ".json":
        return compare_json(json.loads(ref.read_text("utf-8")),
                            json.loads(cur.read_text("utf-8")))
    if suffix in TEXT_SUFFIXES:
        return compare_text(ref.read_text("utf-8"), cur.read_text("utf-8"))
    if suffix == ".png":
        return compare_png(ref, cur)
    if suffix == ".pdf":
        same = PDF_VOLATILE.sub(b"", ref.read_bytes()) == PDF_VOLATILE.sub(b"", cur.read_bytes())
        return None if same else "content differs"
    return "bytes differ"


def compare(reference: Path, current: Path) -> list[tuple[str, str, str]]:
    ref_files, cur_files = files(reference), files(current)
    rows = []
    for name in sorted(set(ref_files) | set(cur_files)):
        if name not in cur_files:
            rows.append((name, "missing", ""))
        elif name not in ref_files:
            rows.append((name, "extra", ""))
        elif ref_files[name].read_bytes() == cur_files[name].read_bytes():
            rows.append((name, "identical", ""))
        else:
            try:
                found = compare_values(ref_files[name], cur_files[name])
            except Exception as error:  # an unreadable file is a difference, not a crash
                found = f"could not compare: {type(error).__name__}: {error}"
            rows.append((name, "equal", "") if found is None else (name, "different", found))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("reference")
    parser.add_argument("current")
    parser.add_argument("--report", type=Path, help="also write the table as Markdown")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as scratch:
        rows = compare(materialise(args.reference, Path(scratch)),
                       materialise(args.current, Path(scratch)))

    counts = pd.Series([status for _, status, _ in rows]).value_counts()
    lines = [f"Reference: {args.reference}", f"Current:   {args.current}", "",
             "| File | Status | First difference |", "|---|---|---|"]
    lines += [f"| {name} | {status} | {detail} |" for name, status, detail in rows]
    lines += ["", "Summary: " + ", ".join(f"{n} {s}" for s, n in counts.items())]
    text = "\n".join(lines)
    print(text)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    if any(status in {"different", "missing", "extra"} for _, status, _ in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
