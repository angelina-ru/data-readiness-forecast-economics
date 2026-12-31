"""List the configuration that the search chose for every fitted model unit.

One row per variant of the design, scheme, information stage, arm, model and held-out year. The
repeats at further seeds take the configuration of the base seed and are left out.

Reads   04_Fits/runs/<variant>/*.json
Writes  the CSV file given, by default docs/selected_configurations.csv

Usage:  python tools/list_configurations.py [FILE]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from readiness import config, store

OUTPUT = config.REPO_ROOT / "docs" / "selected_configurations.csv"
UNIT = {"variant": "Variant", "scheme": "Scheme", "stage": "Stage", "ablation": "Arm",
        "model": "Model", "fold": "Held-out year", "boosting_rounds": "Boosting rounds"}


def configurations() -> pd.DataFrame:
    """The rows of the list; the settings as "name=value" pairs separated by "; "."""
    folders = sorted(path.name for path in store.RUN_DIR.glob("*") if path.is_dir())
    if not folders:
        raise SystemExit(f"no fitted units below {store.RUN_DIR}")
    records = pd.DataFrame([record for variant in folders
                            for record in store.all_records(variant).to_dict("records")])
    records = records[~records["inherited_hyperparameters"].astype(bool)]
    out = records[list(UNIT)].rename(columns=UNIT)
    out["Boosting rounds"] = out["Boosting rounds"].astype("Int64")
    out["Hyperparameters"] = ["; ".join(f"{name}={value}" for name, value in sorted(chosen.items()))
                              for chosen in records["hyperparameters"]]
    return out.sort_values(list(out.columns[:6])).reset_index(drop=True)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT
    table = configurations()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    print(f"{len(table)} configurations written to {path}")


if __name__ == "__main__":
    main()
