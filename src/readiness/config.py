"""Paths, study period, column names and run settings.

The data root is read from the environment or a local `.env` file, so no path in the
repository points at the data.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")


def _required_dir(var: str) -> Path:
    value = os.getenv(var)
    if not value:
        raise RuntimeError(
            f"{var} is not set. Copy .env.example to .env and point {var} at the local "
            f"data directory."
        )
    path = Path(value).expanduser()
    if not path.is_dir():
        raise RuntimeError(f"{var} points at {path}, which is not a directory.")
    return path


DATA_ROOT = _required_dir("DATA_ROOT")

SOURCES_DIR = DATA_ROOT / "00_Sources"    # files obtained by hand, see data/README.md
RAW_DIR = DATA_ROOT / "01_Raw"
CLEANED_DIR = DATA_ROOT / "02_Cleaned"
ENCODED_DIR = DATA_ROOT / "03_Encoded"
RESULTS_DIR = DATA_ROOT / "04_Fits"

OUTPUT_DIR = REPO_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

# Settlement years studied. 2018 holds 1.5 % of the records: the data begin in 2018 and a
# period runs about a year, so few periods end in it.
YEARS = tuple(range(2019, 2024))
TEST_YEAR = 2023    # held-out year of the learning curve unless others are given

# Columns used throughout.
METERED = "Billing/Consumed Amount [kWh]"    # metered consumption, the forecast target
ALLOCATED = "Balanced Amount [kWh]"          # standard load profile allocation, the baseline
LOCATION = "MaLo"                            # market location
LOCATION_NUMBER = "Location number"          # running number that stands for the location

RANDOM_SEED = 17

# Run profile. "full" produces the reported results. "smoke" makes every search and
# ensemble small, for the run on synthetic data (tests/run_chain.py).

RUN_PROFILE = os.getenv("RUN_PROFILE", "full")
if RUN_PROFILE not in ("full", "smoke"):
    raise RuntimeError(f"RUN_PROFILE must be 'full' or 'smoke', not {RUN_PROFILE!r}")
SMOKE = RUN_PROFILE == "smoke"

# Hyperparameter search, nested in each fold: it sees only the fold's training years, on a
# stratified sample of them; the chosen configuration is refitted on all of them.
SEARCH_SAMPLE_FRACTION = 0.20
SEARCH_CV_FOLDS = 3
# Draws per model and fold. Thirty draws reach the best decile of the space with probability
# 1 - 0.9^30 = 0.958 (Bergstra and Bengio 2012).
SEARCH_N_ITER = 2 if SMOKE else 30

# Boosting and the network stop when a held-out part of the rows the fit receives stops
# improving.
EARLY_STOPPING_ROUNDS = 50
EARLY_STOPPING_FRACTION = 0.15
BOOSTING_MAX_ROUNDS = 150 if SMOKE else 3000

# Random forest: a smaller ensemble ranks configurations, the larger one is reported.
RF_TREES_SEARCH = 10 if SMOKE else 100
RF_TREES_FINAL = 20 if SMOKE else 300

# Neural network: early stopping bounds the epochs.
DNN_MAX_EPOCHS = 4 if SMOKE else 200
DNN_PATIENCE = 10
DNN_BATCH_SIZE = 512

# Learning curve: shares of the training locations, and the draws at each share.
SUBSAMPLE_FRACTIONS = (0.2, 1.0) if SMOKE else (0.01, 0.02, 0.05, 0.10, 0.20, 0.60, 1.00)
SEEDS = (17, 18) if SMOKE else (17, 18, 19)
