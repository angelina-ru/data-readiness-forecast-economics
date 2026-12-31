"""Fold-wise feature selection: rank the candidates, then choose how many to keep.

Fitted on the training years of a fold only, so the held-out year has no say in what a
model is shown.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance

from . import config, folds, io, stages, store

RANKING_SAMPLE = 20_000     # records on which the candidates are ranked
SIZE_SAMPLE = 100_000       # training records of each inner fold of the size search


def _normalise(values: np.ndarray) -> np.ndarray:
    total = np.sum(np.clip(values, 0, None))
    return np.clip(values, 0, None) / total if total > 0 else np.zeros_like(values)


def select_features(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Mutual information, permutation importance and the forest's split importance, each
    normalised to sum to one, and their mean ("consensus"), on up to RANKING_SAMPLE records.
    Sorted by consensus, highest first.
    """
    rng = np.random.default_rng(config.RANDOM_SEED)
    index = rng.choice(len(X), size=min(RANKING_SAMPLE, len(X)), replace=False)
    X_sample, y_sample = X.iloc[index], y.iloc[index]

    numeric = X_sample.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    forest = RandomForestRegressor(
        n_estimators=100, random_state=config.RANDOM_SEED, n_jobs=-1
    ).fit(numeric, y_sample)

    scores = pd.DataFrame(index=X.columns)
    scores["mutual_information"] = mutual_info_regression(
        numeric, y_sample, random_state=config.RANDOM_SEED
    )
    scores["permutation"] = permutation_importance(
        forest, numeric, y_sample, n_repeats=3,
        random_state=config.RANDOM_SEED, scoring="neg_mean_squared_error", n_jobs=-1,
    ).importances_mean
    scores["tree"] = forest.feature_importances_

    for column in scores.columns:
        scores[f"{column}_share"] = _normalise(scores[column].to_numpy())
    scores["consensus"] = scores[[c for c in scores.columns if c.endswith("_share")]].mean(axis=1)
    return scores.sort_values("consensus", ascending=False)


def _proxy(seed: int) -> LGBMRegressor:
    """The fixed LightGBM that compares feature sets; not tuned, so that only the features
    vary.
    """
    return LGBMRegressor(
        n_estimators=200, learning_rate=0.1, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=1.0,
        random_state=seed, n_jobs=-1, verbose=-1,
    )


def score_selection_sizes(X: pd.DataFrame, y: pd.Series, order: list[str],
                          mandatory: list[str], blocks: pd.Series,
                          known: dict | None = None) -> pd.DataFrame:
    """Inner validation sMAPE of the mandatory columns plus the top k ranked ones, for every k,
    on up to SIZE_SAMPLE training records.

    The inner folds hold out each training year in turn; the outer held-out year takes no
    part. One row per k and inner fold. Scores of (inner fold, set of columns) in `known`
    are taken from there, and new ones added, so that several rankings can share them.
    """
    known = {} if known is None else known
    rng = np.random.default_rng(config.RANDOM_SEED)
    years = sorted(pd.unique(blocks))
    rows = []

    for held in years:
        inner_train = blocks != held
        inner_test = ~inner_train
        if inner_train.sum() == 0 or inner_test.sum() == 0:
            continue

        train_positions = np.flatnonzero(inner_train.to_numpy())
        if len(train_positions) > SIZE_SAMPLE:
            train_positions = rng.choice(train_positions, size=SIZE_SAMPLE, replace=False)
        test_positions = np.flatnonzero(inner_test.to_numpy())

        y_fit = np.log1p(y.iloc[train_positions].to_numpy(float))
        y_true = y.iloc[test_positions].to_numpy(float)

        for size in range(len(order) + 1):
            columns = mandatory + order[:size]
            if not columns:
                continue
            if (held, frozenset(columns)) not in known:
                model = _proxy(config.RANDOM_SEED).fit(X.iloc[train_positions][columns], y_fit)
                predicted = np.clip(
                    np.expm1(model.predict(X.iloc[test_positions][columns])), 0, None)
                denominator = np.abs(y_true) + np.abs(predicted)
                error = np.where(
                    denominator == 0, 0.0,
                    2 * np.abs(predicted - y_true) / np.where(denominator == 0, 1, denominator))
                known[held, frozenset(columns)] = float(100 * error.mean())
            rows.append({"held_out": held, "size": size, "columns": len(columns),
                         "sMAPE": known[held, frozenset(columns)]})

    return pd.DataFrame(rows)


def choose_selection_size(sizes: pd.DataFrame) -> int:
    """The smallest k whose mean difference to the best k across inner folds is at most one
    standard error of that difference (paired by inner fold).
    """
    if sizes.empty:
        return 0
    table = sizes.pivot_table(index="held_out", columns="size", values="sMAPE")
    means = table.mean()
    best = means.idxmin()

    for size in sorted(table.columns):
        if size == best:
            return int(best)
        difference = table[size] - table[best]
        error = difference.std(ddof=1) / np.sqrt(len(difference))
        if not np.isfinite(error):
            error = 0.0
        if difference.mean() <= error:
            return int(size)
    return int(best)


def reduce_features(train: pd.DataFrame, ablation: str,
                    context: str) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Rank the candidates of the enriched stage for one arm and context on a fold's training
    years and choose how many to keep.

    Returns the kept columns (readable names), the scores and the validation table of the
    sizes.
    """
    encoding = stages.fit_encoding(train, stages.stage_columns(2, ablation, context)[1])
    X, labels = stages.build_matrix(train, 2, encoding, ablation, context)
    y = train[config.METERED]

    scores = select_features(X, y)
    mandatory = [c for c in X.columns if stages.is_mandatory(labels[c])]
    order = [c for c in scores.index if c not in set(mandatory)]

    sizes = score_selection_sizes(X, y, order, mandatory, train["EndYear"])
    size = choose_selection_size(sizes)

    scores = scores.rename(index=labels)
    kept = [labels[c] for c in mandatory + order[:size]]
    return kept, scores, sizes


# Selection per arm, covariate context and fold, and the tables built from it

ARMS = ("with", "without", "strict")
MAJORITY = 3    # folds out of five for a feature to count as fold-stable


def scores_by_fold(df: pd.DataFrame) -> pd.DataFrame:
    """The three importance criteria and their consensus per fold and feature, for the
    enriched stage with the allocation available."""
    frames = []
    for fold in folds.leave_one_year_out(df):
        train, _ = fold.split(df)
        _, scores, _ = reduce_features(train, "with", "no_annual")
        scores = scores.reset_index().rename(columns={"index": "Feature"})
        scores.insert(0, "Fold", fold.year)
        frames.append(scores)
    scores = pd.concat(frames, ignore_index=True)
    return scores[["Fold", "Feature", "mutual_information", "permutation", "tree",
                   "consensus"]]


def stored_selections(df: pd.DataFrame, context: str) -> list[tuple[str, int, dict]]:
    """(arm, held-out year, selection) for every arm and fold; a selection not yet in the
    store is fitted and stored first."""
    out = []
    for arm in ARMS:
        for fold in folds.leave_one_year_out(df):
            stored = store.load_selection_detail("loyo", arm, context, fold.year)
            if stored is None:
                train, _ = fold.split(df)
                started = time.perf_counter()
                kept, scores, sizes = reduce_features(train, arm, context)
                store.save_selection("loyo", arm, context, fold.year, kept, scores, sizes)
                io.log(f"{arm} {fold.year}: fitted in {time.perf_counter() - started:.0f} s")
                stored = store.load_selection_detail("loyo", arm, context, fold.year)
            out.append((arm, fold.year, stored))
    return out


def candidates(arm: str, context: str) -> tuple[list[str], list[str]]:
    """Candidate features of the internal core and of the enriched stage."""
    month = list(stages.MANDATORY_CATEGORICAL)
    core = stages.concepts(stages.stage_columns(1, arm, context)[0]) + month
    enriched = stages.concepts(stages.stage_columns(2, arm, context)[0]) + month
    return core, enriched


def selection_by_fold(selections: list, context: str) -> pd.DataFrame:
    """What each fold kept, and how much of it lies outside the internal core."""
    rows = []
    for arm, year, stored in selections:
        core, enriched = candidates(arm, context)
        external = [c for c in enriched if c not in core]
        kept = stages.concepts(stored["kept"])
        rows.append({
            "Context": context, "Arm": arm, "Fold": year,
            "Features kept": len(kept),
            "Candidates": len(enriched),
            "External candidates": len(external),
            "External kept": sum(1 for c in kept if c in external),
            "Outside the internal core": sum(1 for c in kept if c not in core),
            "Subset of the internal core": all(c in core for c in kept),
            "Kept": ", ".join(kept),
        })
    return pd.DataFrame(rows)


def selection_frequency(selections: list, context: str) -> pd.DataFrame:
    """In how many folds each candidate was kept, per arm."""
    kept = {(arm, year): stages.concepts(stored["kept"]) for arm, year, stored in selections}
    years = sorted({year for _, year, _ in selections})
    rows = []
    for arm in ARMS:
        core, enriched = candidates(arm, context)
        for feature in enriched:
            count = sum(1 for year in years if feature in kept[(arm, year)])
            source = stages.SOURCE.get(feature, "unknown")
            rows.append({
                "Context": context, "Arm": arm, "Feature": feature,
                "Origin": source,
                "Internal": source in stages.INTERNAL_SOURCES,
                "In the internal core": feature in core,
                "Folds kept": count, "Folds": len(years),
                "Fold-stable": count >= MAJORITY,
                "Structural": stages.is_mandatory(feature),
            })
    return pd.DataFrame(rows).sort_values(
        ["Arm", "Folds kept", "Origin", "Feature"], ascending=[True, False, True, True])


def ranking_by_fold(selections: list, context: str) -> pd.DataFrame:
    """The consensus score of every candidate, per arm and fold, highest first."""
    rows = [{"Context": context, "Arm": arm, "Fold": year, "Feature": stages.concept(column),
             "Consensus": value}
            for arm, year, stored in selections
            for column, value in stored["consensus"].items()]
    ranking = pd.DataFrame(rows)
    ranking["Origin"] = ranking["Feature"].map(stages.SOURCE).fillna("unknown")
    ranking["Internal"] = ranking["Origin"].isin(stages.INTERNAL_SOURCES)
    return ranking.sort_values(["Arm", "Fold", "Consensus"], ascending=[True, True, False])


def size_curve(selections: list, context: str) -> pd.DataFrame:
    """Inner validation sMAPE against the number of ranked features added, per fold."""
    rows = []
    for arm, year, stored in selections:
        for _, row in pd.DataFrame(stored["sizes"]).iterrows():
            rows.append({"Context": context, "Arm": arm, "Outer fold": year,
                         "Inner year": row["held_out"], "Features added": int(row["size"]),
                         "sMAPE": row["sMAPE"]})
    return pd.DataFrame(rows)
