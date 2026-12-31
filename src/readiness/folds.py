"""Train and test splits by settlement year, and samples and splits of a training pool.

Leave-one-year-out holds each study year out in turn and is the scheme reported. The
expanding window trains only on earlier years.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from . import config


@dataclass(frozen=True)
class Fold:
    """One train and test split, identified by the year held out."""

    year: int
    scheme: str
    train_index: np.ndarray
    test_index: np.ndarray

    @property
    def name(self) -> str:
        return f"{self.scheme}-{self.year}"

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        return df.loc[self.train_index], df.loc[self.test_index]


def leave_one_year_out(df: pd.DataFrame) -> list[Fold]:
    """Each study year in turn as the test set, the remaining years as training."""
    years = config.YEARS
    folds = []
    for year in years:
        test = df.index[df["EndYear"] == year].to_numpy()
        train = df.index[(df["EndYear"] != year) & df["EndYear"].isin(years)].to_numpy()
        folds.append(Fold(year=year, scheme="loyo", train_index=train, test_index=test))
    return folds


def expanding_window(df: pd.DataFrame) -> list[Fold]:
    """Train on every study year before the test year, so no future information is used."""
    years = config.YEARS
    folds = []
    for year in years[1:]:
        test = df.index[df["EndYear"] == year].to_numpy()
        train = df.index[df["EndYear"].isin([y for y in years if y < year])].to_numpy()
        folds.append(Fold(year=year, scheme="expanding", train_index=train, test_index=test))
    return folds


def stratified_sample(
    y: pd.Series,
    fraction: float,
    seed: int,
    groups: pd.Series | None = None,
) -> np.ndarray:
    """Draw `fraction` of the records (or of the locations), stratum by stratum.

    Strata are deciles of log1p of `y`; each stratum gives the same share of its members, so
    the distribution keeps its shape. With `groups` whole
    locations are drawn, each assigned to the stratum of its median record: a smaller sample
    then stands for a utility with fewer customers and the full history of each.
    """
    if fraction >= 1.0:
        return np.asarray(y.index)

    rng = np.random.default_rng(seed)
    strata = pd.qcut(np.log1p(y.to_numpy(float)), q=10, duplicates="drop", labels=False)

    if groups is None:
        chosen = []
        for level in pd.unique(strata):
            members = y.index[strata == level].to_numpy()
            size = max(1, int(round(len(members) * fraction)))
            chosen.append(rng.choice(members, size=size, replace=False))
        return np.concatenate(chosen)

    # One stratum per location, taken from its median record, so a location is drawn whole.
    frame = pd.DataFrame({"group": groups.to_numpy(), "stratum": strata}, index=y.index)
    per_group = frame.groupby("group")["stratum"].median().round().astype(int)

    keep = []
    for level in np.unique(per_group.to_numpy()):
        members = per_group.index[per_group == level].to_numpy()
        size = max(1, int(round(len(members) * fraction)))
        keep.append(rng.choice(members, size=size, replace=False))
    selected = set(np.concatenate(keep).tolist())
    return frame.index[frame["group"].isin(selected)].to_numpy()


def stopping_split(locations: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Row positions to fit on and to stop on: a random `config.EARLY_STOPPING_FRACTION` of
    the market locations, each with all its records, is held out to stop the training."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=config.EARLY_STOPPING_FRACTION,
                                 random_state=seed)
    return next(splitter.split(locations, groups=locations))
