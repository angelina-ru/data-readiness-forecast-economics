"""Does the feature selection depend on how its three importance criteria are weighted?

The selection of `selection.py` ranks the candidates by the mean of the three criteria. Here
the ranking and the number of features kept are determined again for each criterion alone and
for each pair, on the same training years with the same rule. Each fold is stored as it
finishes and skipped on a rerun.
"""

from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import pandas as pd

from . import config, folds, io, selection, stages

WEIGHTING_DIR = config.RESULTS_DIR / "selection_weightings"
CRITERIA = {"mutual_information": "mutual information", "permutation": "permutation importance",
            "tree": "split importance"}
# All three with equal weight, the selection itself, comes first.
WEIGHTINGS = {" + ".join(CRITERIA[name] for name in chosen): chosen
              for count in (3, 2, 1) for chosen in combinations(CRITERIA, count)}


def weighted_order(scores: pd.DataFrame, columns: list[str], criteria: tuple[str, ...]
                   ) -> list[str]:
    """The columns by the mean of the normalised criteria, highest first."""
    shares = scores.loc[columns, [f"{name}_share" for name in criteria]]
    return list(shares.mean(axis=1).sort_values(ascending=False).index)


def select(train: pd.DataFrame, arm: str, context: str) -> dict:
    """The criteria of every candidate, and what each weighting keeps, on a fold's training
    years."""
    encoding = stages.fit_encoding(train, stages.stage_columns(2, arm, context)[1])
    X, labels = stages.build_matrix(train, 2, encoding, arm, context)
    y = train[config.METERED]
    scores = selection.select_features(X, y)
    mandatory = [c for c in X.columns if stages.is_mandatory(labels[c])]

    kept, known = {}, {}
    for name, criteria in WEIGHTINGS.items():
        order = [c for c in weighted_order(scores, list(X.columns), criteria)
                 if c not in mandatory]
        sizes = selection.score_selection_sizes(X, y, order, mandatory, train["EndYear"], known)
        size = selection.choose_selection_size(sizes)
        kept[name] = [labels[c] for c in mandatory + order[:size]]
    criteria = scores.rename(index=labels)[list(CRITERIA)]
    return {"criteria": criteria.to_dict(orient="index"), "kept": kept}


def result_path(arm: str, context: str, fold: int) -> Path:
    return WEIGHTING_DIR / f"{arm}_{context}_{fold}.json"


def stored(df: pd.DataFrame, context: str) -> dict[tuple[str, int], dict]:
    """`select` for every arm and held-out year; what is missing in the store is fitted and
    stored first."""
    WEIGHTING_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for arm in selection.ARMS:
        for fold in folds.leave_one_year_out(df):
            path = result_path(arm, context, fold.year)
            if not path.exists():
                started = time.perf_counter()
                result = select(fold.split(df)[0], arm, context)
                path.write_text(json.dumps(result, indent=2), encoding="utf-8")
                io.log(f"{arm} {fold.year}: fitted in {time.perf_counter() - started:.0f} s")
            out[arm, fold.year] = json.loads(path.read_text(encoding="utf-8"))
    return out


def criteria_by_fold(results: dict) -> pd.DataFrame:
    """The three criteria of every candidate, per arm and held-out year."""
    return pd.DataFrame([
        {"Arm": arm, "Fold": year, "Feature": feature, **values}
        for (arm, year), result in results.items()
        for feature, values in result["criteria"].items()])


def by_fold(results: dict, context: str) -> pd.DataFrame:
    """What each weighting keeps per arm and held-out year, and how much of it comes from
    outside the settlement record and the calendar."""
    rows = []
    for (arm, year), result in results.items():
        core, enriched = selection.candidates(arm, context)
        external = [c for c in enriched if c not in core]
        reported = set(stages.concepts(next(iter(result["kept"].values()))))
        for name, columns in result["kept"].items():
            kept = stages.concepts(columns)
            rows.append({
                "Weighting": name, "Arm": arm, "Fold": year, "Features kept": len(kept),
                "External candidates": len(external),
                "External kept": sum(c in external for c in kept),
                "Same features as with all three": set(kept) == reported,
                "Kept": ", ".join(kept),
                "External features kept": ", ".join(c for c in kept if c in external),
            })
    return pd.DataFrame(rows)


def by_weighting(table: pd.DataFrame) -> pd.DataFrame:
    """Over all arms and held-out years: how often an external candidate was kept, out of how
    many occasions, and how many features a selection holds."""
    out = table.groupby("Weighting", sort=False).agg(**{
        "Occasions": ("External candidates", "sum"),
        "External candidates kept": ("External kept", "sum"),
        "Selections": ("Kept", "size"),
        "Selections with an external candidate": ("External kept", lambda s: int((s > 0).sum())),
        "Median features kept": ("Features kept", "median"),
        "Fewest features kept": ("Features kept", "min"),
        "Most features kept": ("Features kept", "max"),
        "Same features as with all three": ("Same features as with all three", "sum"),
    }).reset_index()
    names = table[table["External kept"] > 0].groupby("Weighting")["External features kept"]
    out["Which"] = out["Weighting"].map(
        names.agg(lambda s: ", ".join(sorted(set(", ".join(s).split(", ")))))).fillna("")
    return out
