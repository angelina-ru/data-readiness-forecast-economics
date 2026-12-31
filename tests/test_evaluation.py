"""Repeats at further seeds: outside the main tables, and in a table of their own."""

import pandas as pd
import pytest

from readiness import config, evaluation

SEED = config.RANDOM_SEED


def folds(skill: dict[int, list[float]]) -> pd.DataFrame:
    """One row per seed and year, with the given skills and everything else constant."""
    return pd.DataFrame([
        {"Stage": 1, "Arm": "with", "Model": "LGBM", "Fold": year, "Seed": seed,
         "SkillMAE": value, "sMAPE": 25.0, "MAE": 1.0, "MBE": 0.0, "R2": 0.9, "WAPE": 20.0,
         "RMSE": 1.0, "SkillRMSE": 0.0, "Metered [kWh]": 100.0, "Forecast [kWh]": 90.0}
        for seed, values in skill.items() for year, value in zip(config.YEARS, values)])


BASE = [0.0, 0.1, 0.2, 0.3, 0.4]


def test_the_summary_is_that_of_the_base_seed():
    alone = evaluation.summarise(folds({SEED: BASE}))
    repeated = evaluation.summarise(folds({SEED: BASE, SEED + 1: [0.5] * 5}))
    pd.testing.assert_frame_equal(alone, repeated)
    assert alone["SkillMAE"].item() == pytest.approx(0.2)
    assert alone["VolumeDeviation"].item() == pytest.approx(-10)


def test_spread_over_seeds():
    table = evaluation.seed_spread(folds({SEED: BASE, SEED + 1: [0.1, 0.1, 0.1, 0.1, 0.1],
                                          SEED + 2: [0.2, 0.1, 0.0, 0.3, 0.4]}))
    skill = table[table["Metric"] == "SkillMAE"].set_index("Fold")
    first = skill.loc[config.YEARS[0]]
    assert [first["Base seed"], first["Lowest"], first["Highest"], first["Range"]] == \
        pytest.approx([0.0, 0.0, 0.2, 0.2])
    assert skill.loc["Median", ["Base seed", "Lowest", "Highest"]].tolist() == \
        pytest.approx([0.2, 0.1, 0.2])
    assert skill.loc["Mean", ["Base seed", "Lowest", "Highest"]].tolist() == \
        pytest.approx([0.2, 0.1, 0.2])
    assert (skill["Seeds"] == 3).all()


def test_a_seed_without_every_year_is_left_out_across_years():
    table = evaluation.seed_spread(folds({SEED: BASE, SEED + 1: [0.9, 0.9]}))
    skill = table[table["Metric"] == "SkillMAE"].set_index("Fold")
    assert skill.loc["Mean", "Highest"] == pytest.approx(0.2)
    assert skill.loc["Mean", "Seeds"] == 1 and skill.loc[config.YEARS[0], "Seeds"] == 2


def test_no_table_without_repeats():
    assert evaluation.seed_spread(folds({SEED: BASE})).empty
