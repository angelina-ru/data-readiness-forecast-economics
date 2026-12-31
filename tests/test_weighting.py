"""The feature selection under other weightings of the importance criteria."""

import numpy as np
import pandas as pd
import pytest

from readiness import selection, weighting


@pytest.fixture
def scores() -> pd.DataFrame:
    """Three candidates, each first under one criterion."""
    return pd.DataFrame({"mutual_information_share": [0.6, 0.3, 0.1],
                         "permutation_share": [0.0, 0.8, 0.2],
                         "tree_share": [0.1, 0.1, 0.8]}, index=["a", "b", "c"])


def test_seven_weightings_with_all_three_criteria_first():
    assert len(weighting.WEIGHTINGS) == 7
    assert next(iter(weighting.WEIGHTINGS.values())) == tuple(weighting.CRITERIA)
    assert sorted(map(len, weighting.WEIGHTINGS.values())) == [1, 1, 1, 2, 2, 2, 3]


def test_order_by_hand(scores):
    def order(*criteria):
        return "".join(weighting.weighted_order(scores, ["a", "b", "c"], criteria))

    assert order("mutual_information") == "abc"
    assert order("permutation") == "bca"
    assert order("tree")[0] == "c"
    assert order("mutual_information", "permutation") == "bac"      # 0.55, 0.30, 0.15
    assert order(*weighting.CRITERIA) == "bca"                      # 0.400, 0.367, 0.233


def test_shared_scores_leave_the_size_search_unchanged(monkeypatch):
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(400, 3)), columns=["a", "b", "c"])
    y = pd.Series(np.exp(6 + X["a"] + 0.3 * X["b"] + rng.normal(0, 0.1, 400)))
    blocks = pd.Series(np.repeat([2019, 2020], 200))
    alone = selection.score_selection_sizes(X, y, ["a", "b", "c"], [], blocks)

    known = {}
    selection.score_selection_sizes(X, y, ["b", "a", "c"], [], blocks, known)
    fits = []
    proxy = selection._proxy
    monkeypatch.setattr(selection, "_proxy", lambda seed: fits.append(seed) or proxy(seed))
    shared = selection.score_selection_sizes(X, y, ["a", "b", "c"], [], blocks, known)
    # Only the column "a" on its own is new; the sets of two and three were scored before,
    # with the columns in another order.
    assert len(fits) == 2
    assert shared[["held_out", "size"]].equals(alone[["held_out", "size"]])
    np.testing.assert_allclose(shared["sMAPE"], alone["sMAPE"], rtol=1e-3)


def test_external_candidates_are_counted():
    core, enriched = selection.candidates("with", "no_annual")
    external = [c for c in enriched if c not in core]
    names = list(weighting.WEIGHTINGS)
    kept = {name: core[:2] for name in names}
    kept[names[-1]] = [core[0], external[0]]
    results = {("with", year): {"criteria": {}, "kept": kept} for year in (2019, 2020)}

    table = weighting.by_weighting(weighting.by_fold(results, "no_annual"))
    table = table.set_index("Weighting")
    assert (table["Occasions"] == 2 * len(external)).all()
    assert table["External candidates kept"].tolist() == [0] * 6 + [2]
    assert table["Same features as with all three"].tolist() == [2] * 6 + [0]
    assert table["Which"].tolist() == [""] * 6 + [external[0]]
