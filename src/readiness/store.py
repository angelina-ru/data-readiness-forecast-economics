"""Storage of each model unit and each fold-wise selection, so a long run can be resumed.

Each unit is written as soon as it finishes: the chosen hyperparameters and timings as JSON,
the held-out predictions as Parquet. A rerun skips the units already stored. Each variant of
the design has its own folder, so a table reads the units of one variant only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from . import config

RUN_DIR = config.RESULTS_DIR / "runs"
SELECTION_DIR = config.RESULTS_DIR / "selections"


@dataclass(frozen=True)
class Unit:
    """Scheme, stage, arm, covariate context, model, held-out year, seed and variant of one
    fit. The variant "main" is the design itself; `runs.BLOCKS` names the others."""

    scheme: str
    stage: int
    ablation: str
    model: str
    fold: int
    context: str = "full"
    seed: int = 17
    variant: str = "main"

    @property
    def key(self) -> str:
        return (f"{self.scheme}_s{self.stage}_{self.ablation}_{self.context}"
                f"_{self.model}_{self.fold}_r{self.seed}")


def _paths(unit: Unit) -> tuple[Path, Path]:
    folder = RUN_DIR / unit.variant
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{unit.key}.json", folder / f"{unit.key}.parquet"


def is_complete(unit: Unit) -> bool:
    """A unit counts as finished only when both its record and its predictions exist."""
    meta, predictions = _paths(unit)
    return meta.exists() and predictions.exists()


def save(unit: Unit, record: dict, predictions: pd.DataFrame) -> None:
    """Write one finished unit; the predictions first, as the JSON record marks completion."""
    meta_path, prediction_path = _paths(unit)
    predictions.to_parquet(prediction_path, index=False)
    payload = {**asdict(unit), **record}
    meta_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def load_record(unit: Unit) -> dict:
    meta_path, _ = _paths(unit)
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_hyperparameters(unit: Unit) -> dict | None:
    """The configuration chosen for a unit, if it has run (a repeat takes its base seed's)."""
    if not is_complete(unit):
        return None
    return load_record(unit).get("hyperparameters")


def _selection_path(scheme: str, ablation: str, context: str, fold: int) -> Path:
    SELECTION_DIR.mkdir(parents=True, exist_ok=True)
    return SELECTION_DIR / f"{scheme}_{ablation}_{context}_{fold}.json"


def save_selection(scheme: str, ablation: str, context: str, fold: int,
                   kept: list[str], scores: pd.DataFrame, sizes: pd.DataFrame) -> None:
    """Keep one fold's selection, with the ranking and the size search behind it."""
    path = _selection_path(scheme, ablation, context, fold)
    path.write_text(json.dumps({
        "scheme": scheme, "ablation": ablation, "context": context, "fold": fold,
        "kept": list(kept),
        "consensus": scores["consensus"].to_dict(),
        "sizes": sizes.to_dict(orient="records"),
    }, indent=2, default=str), encoding="utf-8")


def load_selection_detail(scheme: str, ablation: str, context: str,
                          fold: int) -> dict | None:
    """The selection together with the ranking and the size search behind it."""
    path = _selection_path(scheme, ablation, context, fold)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def all_records(variant: str = "main") -> pd.DataFrame:
    """The record of every finished unit of a variant."""
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((RUN_DIR / variant).glob("*.json"))]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def collect_predictions(
    scheme: str, stage: int, ablation: str = "with", context: str = "full",
    variant: str = "main",
) -> pd.DataFrame:
    """All predictions for one configuration, stacked across models, folds and repeats."""
    frames = []
    pattern = f"{scheme}_s{stage}_{ablation}_{context}_*.parquet"
    for path in sorted((RUN_DIR / variant).glob(pattern)):
        model, fold, repeat = path.stem.rsplit("_", 3)[-3:]
        frame = pd.read_parquet(path)
        frame["Model"] = model
        frame["Fold"] = int(fold)
        frame["Seed"] = int(repeat.lstrip("r"))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
