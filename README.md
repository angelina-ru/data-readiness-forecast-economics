# Data readiness, forecast accuracy and settlement economics

Analysis code for the manuscript

> A. Rubow, N. Sommerfeldt, H. Madani: *Limits of machine learning for electricity demand
> forecasting from billing-period data: data readiness and settlement economics at a German
> municipal utility.*

The study compares eight machine learning models with the allocation by standard load profile,
for customers whose meters are read about once a year (settlement years 2019 to 2023). It asks
how far the available data limit the accuracy of the models, and what a more accurate forecast is
worth under the German settlement of excess and shortfall quantities.

## Software versions

| Software | Version | Used for |
|---|---|---|
| Python | 3.12.9 | |
| NumPy | 2.0.2 | arrays |
| pandas | 2.2.3 | tables |
| SciPy | 1.15.2 | search distributions, t intervals |
| scikit-learn | 1.6.1 | LR, kNN, DT, RF, SVR, search, feature selection |
| LightGBM | 4.7.0 | LGBM, choice of the number of features |
| XGBoost | 3.3.0 | XGB |
| TensorFlow | 2.18.0 | DNN |
| Keras | 3.8.0 | DNN |
| Matplotlib | 3.10.1 | figures |
| openpyxl | 3.1.5 | reading the Excel lists |
| pyarrow | 27.0.0 | storing the predictions |
| pypdf | 7.4.2 | checking the figure files |
| python-dotenv | 1.2.5 | reading `.env` |
| pytest | 9.2.0 | tests |

`requirements.txt` pins the same versions. The versions from Python to Matplotlib are those behind
the reported results. The packages below Matplotlib read, store and check files; for them the table
gives the versions this release was tested with.

## Installation

```bash
git clone https://github.com/angelina-ru/data-readiness-forecast-economics.git
cd data-readiness-forecast-economics
pip install -r requirements.txt
pip install -e .
```

## Data

The settlement records of the utility are confidential and **not part of this repository**. The
weather series and the regional statistics are left out as well, because they would reveal the
location. The published price series are not redistributed.

- `data/README.md` describes every file: source, retrieval, license, columns and units, and the
  treatment of missing values.
- `example/sources/` holds invented data with the same structure. All values are made up, also
  those of files whose originals are public.

## Run the example

```bash
python example/run_example.py
```

This runs all steps on the invented data, from the settlement lists to the tables and figures of the
manuscript, and compares the tables with those in `example/expected/`. It takes half an hour to two
hours on one processor core and needs about 8 GB of memory. **The numbers have no meaning and do not
reproduce the results of the manuscript.** See `example/README.md`.

## Run on the original data

This needs the confidential records. Copy `.env.example` to `.env`, set `DATA_ROOT` to the data
folder, place the sources in `DATA_ROOT/00_Sources` as described in `data/README.md`, and run

```bash
python scripts/run_all.py --fit    # fits all models, takes days
python scripts/run_all.py          # tables and figures from the stored fits
```

The tables are written to `outputs/tables/`, the figures to `outputs/figures/`.

## Documentation

| File | Content |
|---|---|
| `docs/method.md` | Filter rules with thresholds, feature definitions, splits, search spaces, cost model |
| `docs/selected_configurations.csv` | The configuration the search chose for every model and held-out year |
| `data/README.md` | Data dictionary |
| `example/README.md` | The example data and how the comparison works |

## Code

| Folder | Content |
|---|---|
| `scripts/` | One script per step, run in numeric order by `run_all.py` |
| `src/readiness/` | The analysis code that the scripts call |
| `tools/` | Reading the futures prices from published charts, comparing two sets of tables, listing the chosen configurations |
| `tests/` | Tests and the generator of the invented data |
| `example/` | Invented input data and the tables expected from them |

| Script | Step |
|---|---|
| `00_combine_settlement_lists.py` | Combine the settlement lists into one table |
| `05_prepare_sources.py` | Prepare prices, weather, regional statistics and the household load profile |
| `10_clean.py` | Clean the settlement records and count what each filter removes |
| `15_describe_sample.py` | Describe the sample |
| `20_features.py` | Build the features |
| `25_selection.py` | Select features in each fold |
| `26_selection_weighting.py` | Repeat the selection with other weightings of its criteria |
| `30_models.py` | Search the hyperparameters and fit the models |
| `40_evaluation.py` | Accuracy per held-out year and over all years |
| `45_uncertainty.py` | Confidence intervals |
| `47_strata.py` | Accuracy by group of customers |
| `50_economics.py` | Cost of each forecast |
| `52_retransformation.py` | Accuracy and cost under other ways back from the log target to kWh |
| `55_procurement.py` | Cost under other purchase schedules |
| `70_learning_curve.py` | Accuracy against the amount of training data |
| `80_tables.py`, `85_figures.py` | Tables and figures of the manuscript |

The tests run with `pytest`.

## License

The code is under the MIT License (`LICENSE`). The data sources named in `data/README.md` have
their own terms.
