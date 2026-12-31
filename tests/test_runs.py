"""The planned units of the run."""

from __future__ import annotations

from dataclasses import replace

from readiness import config, models, runs

UNITS = {"primary": 70, "ablation": 30, "ablation_core": 30, "svr_check": 10,
         "chronological": 54, "raw_target": 15, "degree_days": 45, "full_period": 90}


def test_default_blocks_plan_every_unit_once():
    names = list(models.CANDIDATES)
    assert {b: len(runs.plan([b], names)) for b in runs.DEFAULT_BLOCKS} == UNITS
    units = runs.plan(list(runs.DEFAULT_BLOCKS), names)
    assert len(units) == len(set(units)) == 344
    main = [u for u in units if u.variant == "main" and u.scheme == "loyo"]
    assert len(main) == 140


def test_blocks_and_models_split_the_run():
    whole = set(runs.plan(list(runs.DEFAULT_BLOCKS), list(models.CANDIDATES)))
    parts = [set(runs.plan([block], [name]))
             for block in runs.DEFAULT_BLOCKS for name in models.CANDIDATES]
    assert sum(len(p) for p in parts) == len(whole)
    assert set().union(*parts) == whole


def test_the_control_on_the_absolute_error_is_no_default_block():
    units = runs.plan(["absolute_error"], list(models.CANDIDATES))
    assert [(u.model, u.stage, u.ablation, u.variant) for u in units] == [
        ("LGBM", 1, arm, "absolute_error") for arm in ("with", "without", "strict")
        for _ in range(5)]
    repeats = runs.plan(["repeat_absolute_error"], list(models.CANDIDATES))
    assert len(repeats) == 10 and {u.seed for u in repeats} == set(runs.REPEAT_SEEDS)
    assert {replace(u, seed=config.RANDOM_SEED) for u in repeats} <= set(units)
    assert not set(units) & set(runs.plan(list(runs.DEFAULT_BLOCKS), list(models.CANDIDATES)))
