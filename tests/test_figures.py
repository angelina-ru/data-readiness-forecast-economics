"""The year labels of figure A1 keep their order and their distance."""

import numpy as np

from readiness import figures


def test_labels_that_are_far_enough_apart_stay_where_they_are():
    assert figures._spread([42.0, 39.0, 35.0], 1.3) == [42.0, 39.0, 35.0]


def test_close_labels_are_spread_around_their_values():
    values = [42.5, 41.9, 41.2, 39.9, 37.3]
    placed = figures._spread(values, 1.3)
    assert np.all(-np.diff(placed) >= 1.3 - 1e-9)
    assert np.isclose(np.mean(placed), np.mean(values))
    assert placed[-1] == values[-1]
