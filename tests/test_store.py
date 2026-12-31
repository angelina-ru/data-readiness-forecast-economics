"""A stored variant stays out of the main tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from readiness import config, evaluation, store


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUN_DIR", tmp_path / "runs")


def save(variant: str = "main", stage: int = 1, factor: float = 1.1) -> None:
    actual = np.arange(1.0, 101.0)
    predictions = pd.DataFrame({
        "Actual [kWh]": actual, "Predicted [kWh]": factor * actual,
        config.ALLOCATED: 0.9 * actual, config.LOCATION_NUMBER: range(100)})
    unit = store.Unit("loyo", stage, "with", "LGBM", 2020, "no_annual", variant=variant)
    store.save(unit, {"bound_share": 0.01, "test_rows": 100}, predictions)


def main_tables() -> list[pd.DataFrame]:
    return [evaluation.per_fold("loyo", "no_annual"),
            evaluation.clip_binding("loyo", "no_annual")]


def test_variants_leave_the_main_tables_unchanged(run_dir):
    save()
    before = main_tables()
    save(variant="another", factor=2.0)
    for old, new in zip(before, main_tables()):
        pd.testing.assert_frame_equal(old, new)
    assert len(store.collect_predictions("loyo", 1, "with", "no_annual", "another")) == 100


def test_clip_binding_counts_the_reported_stages_only(run_dir):
    save()
    before = evaluation.clip_binding("loyo", "no_annual")
    save(stage=3)
    pd.testing.assert_frame_equal(before, evaluation.clip_binding("loyo", "no_annual"))
