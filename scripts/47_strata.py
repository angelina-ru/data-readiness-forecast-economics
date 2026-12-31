"""Accuracy by size of the customer, by the part of the period in the year it ends in and,
where the clearing register is at hand, by load profile class, for the main models at stage 1
and the simple forecasts.

The tables number the load profile classes; the class behind each number is only printed.

Reads   04_Fits/runs/main/, 03_Encoded/features_stage2.pkl, and where it exists
        02_Cleaned/clearing_data_cleaned.pkl or 01_Raw/BiLa_data_raw.csv
Writes  tables strata_description, strata_skill

Usage:  python scripts/47_strata.py [--context no_annual]
"""

from __future__ import annotations

import argparse

import pandas as pd

from readiness import benchmarks, config, evaluation, io, store, strata

MODELS = ("RF", "LGBM", "DNN")
STAGE = 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", default="no_annual")
    args = parser.parse_args()

    features = io.read_features()
    labels = strata.classes(features)
    register = io.read_clearing_register()
    if register is None:
        print("no clearing register found, records not grouped by load profile class\n")
    else:
        labels[strata.PROFILE], names = strata.profile_classes(features, register)
        print(", ".join(f"{name}: {profile}" for name, profile in names.items()), "\n")
    description = strata.describe(features, labels)
    io.write_table(description, "strata_description")

    simple = strata.attach(benchmarks.predictions(features, "loyo"), labels)
    errors = strata.errors_by_class(simple, ("main", "loyo", 0, "benchmark"))
    for arm in evaluation.ARM_ORDER:
        predictions = store.collect_predictions("loyo", STAGE, arm, args.context)
        if predictions.empty:
            raise SystemExit(f"no predictions for stage {STAGE}, arm {arm}")
        predictions = predictions[predictions["Model"].isin(MODELS)
                                  & (predictions["Seed"] == config.RANDOM_SEED)]
        predictions = strata.attach(predictions, labels)
        errors |= strata.errors_by_class(predictions, ("main", "loyo", STAGE, arm))
    skill = strata.skill_by_class(errors)
    io.write_table(skill, "strata_skill")

    pd.set_option("display.width", 250)
    print(description.round(1).to_string(index=False))
    print()
    order = pd.MultiIndex.from_frame(description[["Grouping", "Class"]])
    by_unit = skill.assign(Unit=skill["Arm"] + " " + skill["Model"])
    for column in ("SkillMAE", "Contribution to the skill"):
        print(column)
        print(by_unit.pivot(index=["Grouping", "Class"], columns="Unit", values=column)
              .reindex(order).round(3).to_string())
        print()


if __name__ == "__main__":
    main()
