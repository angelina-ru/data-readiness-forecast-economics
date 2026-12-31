"""Information stages and ablation arms, and the model matrix built from them.

The encoding of the matrix (categories, centring of the year) is fitted on the training
records of a fold only.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .features import DEGREE_DAYS, DEGREE_DAYS_RATIO, PROFILE_SHARE, SUNSHINE, TEMPERATURE

# Stage 1: the settlement record and the calendar. Stage 2 adds the external context.
STAGE_1_NUMERIC = [
    "balanced_per_day",
    "prev_balanced_per_day",
    "prev_billing_per_day",
    "prev_esq_per_day",
    "Periodlength (days)",
    "Prev_Periodlength (days)",
    "frac_winter",
    "frac_spring",
    "frac_summer",
    "frac_autumn",
    PROFILE_SHARE,
    "year_num",
]

STAGE_2_NUMERIC = STAGE_1_NUMERIC + [
    f"{TEMPERATURE}_max",
    f"{TEMPERATURE}_min",
    f"{TEMPERATURE}_mean",
    f"{TEMPERATURE}_std",
    SUNSHINE,
    "Day Ahead Price [EUR/kWh]",
    "Weighted Population",
    "Weighted GDP [Millions EUR]",
    "Weighted Number of companies",
    "Weighted Rate of unemployment [%]",
]

# Added to stage 1 in the variant "degree_days", instead of the weather of stage 2.
DEGREE_DAY_NUMERIC = (DEGREE_DAYS, DEGREE_DAYS_RATIO)

# One-hot encoded groups.
STAGE_1_CATEGORICAL = ("Month",)

STAGE_2_CATEGORICAL = ("Month",)

# Kept by every selection regardless of rank: the length of the period and its position in
# the year define the quantity being predicted, a sum over the period.
MANDATORY_NUMERIC = (
    "Periodlength (days)",
    "frac_winter",
    "frac_spring",
    "frac_summer",
    "frac_autumn",
    PROFILE_SHARE,
)

MANDATORY_CATEGORICAL = ("Month",)

# Derived from the allocation, removed in the arm "strict". The previous settled quantity is
# the previous allocation minus the previous metered quantity.
ALLOCATION_DERIVED = ["balanced_per_day", "prev_balanced_per_day", "prev_esq_per_day"]

# Right-skewed quantities, transformed with a sign-keeping log1p before scaling (the
# settled quantity can be negative).
SKEWED_COLUMNS = [
    "balanced_per_day",
    "prev_balanced_per_day",
    "prev_billing_per_day",
    "prev_esq_per_day",
    "Periodlength (days)",
    "Prev_Periodlength (days)",
]

# One value per calendar year; removed in the context "no_annual", the one reported, since
# with whole years held out they can only label the year.
ANNUAL_COVARIATES = [
    "year_num",
    "Weighted Population",
    "Weighted GDP [Millions EUR]",
    "Weighted Number of companies",
    "Weighted Rate of unemployment [%]",
]


def signed_log1p(values):
    """Log transform that keeps the sign, for quantities that can go either way."""
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.log1p(np.abs(values))


def stage_columns(
    stage: int, ablation: str = "with", context: str = "full"
) -> tuple[list[str], tuple[str, ...]]:
    """Numeric columns and categorical groups of a stage.

    `ablation`: "with" (all), "without" (no current allocation), "strict" (nothing derived
    from the allocation). `context`: "full" or "no_annual" (no covariate with one value per
    year).
    """
    if stage == 1:
        numeric, categorical = list(STAGE_1_NUMERIC), STAGE_1_CATEGORICAL
    elif stage == 2:
        numeric, categorical = list(STAGE_2_NUMERIC), STAGE_2_CATEGORICAL
    else:
        raise ValueError("stage must be 1 or 2")

    if ablation == "without":
        numeric = [c for c in numeric if c != "balanced_per_day"]
    elif ablation == "strict":
        numeric = [c for c in numeric if c not in ALLOCATION_DERIVED]
    elif ablation != "with":
        raise ValueError("ablation must be 'with', 'without' or 'strict'")

    if context == "no_annual":
        numeric = [c for c in numeric if c not in ANNUAL_COVARIATES]
    elif context != "full":
        raise ValueError("context must be 'full' or 'no_annual'")
    return numeric, categorical


def is_mandatory(readable: str) -> bool:
    """Whether a column is carried into a reduced set regardless of its rank."""
    return (readable in MANDATORY_NUMERIC
            or any(str(readable).startswith(f"{g}_") or readable == g
                   for g in MANDATORY_CATEGORICAL))


def fit_encoding(train: pd.DataFrame, categorical) -> dict:
    """The encoding of a fold, fitted on its training records: the categories that become
    columns, the centring and scaling of the year, and the columns that result."""
    years = train["End Date"].dt.year
    encoding = {
        "categorical": categorical,
        "categories": {c: sorted(train[c].dropna().unique().tolist())
                       for c in categorical if c in train},
        "year_mean": float(years.mean()),
        "year_std": float(years.std()) or 1.0,
    }
    encoding["columns"] = list(_dummies(train, encoding).columns)
    return encoding


def _dummies(df: pd.DataFrame, encoding: dict) -> pd.DataFrame:
    """The year centred and scaled, and one indicator column per category."""
    out = df.copy()
    years = out["End Date"].dt.year
    out["year_num"] = (years - encoding["year_mean"]) / encoding["year_std"]
    present = [c for c in encoding["categorical"] if c in out]
    for c in present:
        out[c] = pd.Categorical(out[c], categories=encoding["categories"].get(c, []))
    return pd.get_dummies(out, columns=present, prefix=present, drop_first=False)


def safe_name(name: str) -> str:
    """The column name with every character but letters and digits replaced by "_"; some
    boosting libraries reject brackets, slashes and non-ASCII names.
    """
    return re.sub(r"_+", "_", re.sub(r"[^0-9A-Za-z]+", "_", str(name))).strip("_")


def build_matrix(df: pd.DataFrame, stage: int, encoding: dict, ablation: str,
                 context: str, extra: tuple[str, ...] = ()
                 ) -> tuple[pd.DataFrame, dict[str, str]]:
    """The model matrix of one stage and the `extra` columns under a fold's encoding, and
    the map from its column names back to the readable ones."""
    numeric, categorical = stage_columns(stage, ablation, context)
    encoded = _dummies(df, encoding).reindex(columns=encoding["columns"], fill_value=False)

    # The table over the whole period has no profile share, so the matrix has none either.
    keep = [c for c in encoded.columns
            if c in numeric or c in extra or any(str(c).startswith(f"{g}_") for g in categorical)]
    X = encoded[keep].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    for column in SKEWED_COLUMNS:
        if column in X.columns:
            X[column] = signed_log1p(X[column])

    labels = {safe_name(c): c for c in X.columns}
    X.columns = [safe_name(c) for c in X.columns]
    return X, labels


def fold_matrices(train: pd.DataFrame, test: pd.DataFrame, stage: int, ablation: str,
                  context: str,
                  extra: tuple[str, ...] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model matrices of a fold's training and held-out records, both under the encoding
    fitted on the training records."""
    encoding = fit_encoding(train, stage_columns(stage, ablation, context)[1])
    X_train, _ = build_matrix(train, stage, encoding, ablation, context, extra)
    X_test, _ = build_matrix(test, stage, encoding, ablation, context, extra)
    return X_train, X_test


# Where each candidate feature comes from. "settlement record" and "calendar" are internal
# to the supplier; the rest is external context.
SOURCE = {
    "balanced_per_day": "settlement record",
    "prev_balanced_per_day": "settlement record",
    "prev_billing_per_day": "settlement record",
    "prev_esq_per_day": "settlement record",
    "Periodlength (days)": "settlement record",
    "Prev_Periodlength (days)": "settlement record",
    "frac_winter": "calendar",
    "frac_spring": "calendar",
    "frac_summer": "calendar",
    "frac_autumn": "calendar",
    PROFILE_SHARE: "calendar",
    "year_num": "calendar",
    "Month": "calendar",
    f"{TEMPERATURE}_max": "weather",
    f"{TEMPERATURE}_min": "weather",
    f"{TEMPERATURE}_mean": "weather",
    f"{TEMPERATURE}_std": "weather",
    SUNSHINE: "weather",
    "Day Ahead Price [EUR/kWh]": "market price",
    "Weighted Population": "regional statistics",
    "Weighted GDP [Millions EUR]": "regional statistics",
    "Weighted Number of companies": "regional statistics",
    "Weighted Rate of unemployment [%]": "regional statistics",
}
INTERNAL_SOURCES = ("settlement record", "calendar")


def concept(column: str) -> str:
    """The feature an indicator column encodes ("Month" for "Month_Jan"), else the column."""
    for name in MANDATORY_CATEGORICAL:
        if str(column).startswith(f"{name}_"):
            return name
    return column


def concepts(columns: list[str]) -> list[str]:
    return sorted({concept(c) for c in columns})
