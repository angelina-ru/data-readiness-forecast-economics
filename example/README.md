# Example data

Invented input data with the structure of the confidential ones, and the tables the chain
produces from them. They show that the code runs from the settlement lists to the manuscript
tables. **The numbers mean nothing and reproduce no figure of the paper.**

## Run

Python 3.12, from the root of the repository; no `.env` is needed.

```bash
pip install -r requirements.txt
python example/run_example.py
```

The run takes half an hour to two hours, depending on the computer. It uses one processor core,
about 8 GB of memory and a small hyperparameter search. It works in `local/example_run` and leaves `outputs/` untouched; the log is
`local/example_run/run.log`.
At the end it compares the tables with `expected/`:

- **Tables without models** (cleaning, sample, prices, procurement of the allocated quantities)
  have to agree within 1e-9. If one does not, the run ends with an error.
- **Tables with model results** agree when the run is repeated on the same computer. On another
  processor or operating system they can deviate; the run lists those that do.

## Contents

`sources/` has the layout of `DATA_ROOT/00_Sources`; `data/README.md` describes every file and
column. All files are invented, also those whose originals are public.

| File | Content |
|---|---|
| `settlement_lists/<year>/*.xlsx` | 2,120 records of 300 market locations, one list per application year, with defects for every step of the cleaning |
| `weather_data_raw.csv` | Hourly weather with a yearly and a daily cycle |
| `statistical_data_raw.csv` | Annual regional statistics |
| `load_profileH0.csv` | Household load profile |
| `front_year_base_quotes.csv`, `Day-ahead-prices/`, `Mehr-Mindermengen-Preise-Strom_02-2025.csv` | Prices along one invented path with a peak in 2022 |

The market location numbers have eleven digits like real ones, but a wrong check digit, so none
can belong to an existing location. The register of load profile classes is not part of the
example; the grouping by class (table A13) is therefore left out.

`tests/synthetic_data.py` writes the sources from a fixed seed. After a change to the code or the
generator, `python example/run_example.py --update` writes `sources/` and `expected/` anew.
