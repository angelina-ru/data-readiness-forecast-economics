# Method reference

The settings of the analysis, with the place in the code where each is set. The manuscript gives the
reasons.

## 1. Filter rules

`src/readiness/cleaning.py`, applied in this order. `outputs/tables/cleaning_steps.csv` lists how many
records each rule removes.

| # | Rule | Threshold |
|---|---|---|
| 1 | Drop the application year that the extract covers only in part | 2024 |
| 2 | Keep one record per market location, start date and end date: the one with the highest cross-reference number, which is the latest correction. Records with an unreadable date are lost here | |
| 3 | Metered quantity above zero | > 0 kWh |
| 4 | Allocated quantity above a rounding artefact | > 1 kWh |
| 5 | The sign of the settled amount fits the quantities: negative if the allocation is above the metered quantity, positive if it is below, zero if both are equal | |
| 6 | Allocated quantity not implausibly large | ≤ 1,000 times the median |
| 7 | Length of the settlement period | ≤ 500 days |
| 8 | An earlier period of the same market location exists that ended before this one began | |
| 9 | The period ends in the study period | 2019 to 2023 |

## 2. Period of the quantities

The start and end dates describe the whole period between two meter readings. The quantities of a
record cover only the part from 1 January of the year in which the period ends. The code calls this
part the effective period (`src/readiness/periods.py`). It starts on 1 January or on the start date,
whichever is later. Lengths, calendar shares, weather and the start of the purchases refer to it. The
day-ahead price refers to the month in which the recorded period starts.

## 3. Target and features

The target is the metered quantity of the period in kWh. The benchmark is the quantity allocated by
standard load profile. The features are built in `src/readiness/features.py`, the feature sets in
`src/readiness/stages.py`.

| Feature | Column | Unit | Definition | Stage |
|---|---|---|---|---|
| Allocated quantity | `balanced_per_day` | kWh/day | Allocated quantity divided by the days of the period | 1, 2 |
| Allocated quantity, previous period | `prev_balanced_per_day` | kWh/day | The same for the previous period | 1, 2 |
| Metered quantity, previous period | `prev_billing_per_day` | kWh/day | Metered quantity of the previous period divided by its days | 1, 2 |
| Settled quantity, previous period | `prev_esq_per_day` | kWh/day | Allocated minus metered quantity of the previous period, divided by its days | 1, 2 |
| Length of the period | `Periodlength (days)` | days | First and last day included | 1, 2 |
| Length of the previous period | `Prev_Periodlength (days)` | days | First and last day included | 1, 2 |
| Seasonal shares | `frac_winter`, `frac_spring`, `frac_summer`, `frac_autumn` | share | Share of the days in December to February, March to May, June to August, September to November. The month of a day is approximated with 30.4375 days per month | 1, 2 |
| Household load profile in the period | `profile_share` | share | Share of the annual energy that the household profile H0 puts into the period | 1, 2 |
| Closing month | `Month_*` | 0/1 | Twelve indicators for the month in which the period ends | 1, 2 |
| Temperature | `Temperature (°C)_max`, `_min`, `_mean`, `_std` | °C | Maximum and minimum over the period; mean and standard deviation of the daily means | 2 |
| Sunshine | `Sunshine Duration (min/day)` | min/day | Mean daily sunshine duration | 2 |
| Day-ahead price | `Day Ahead Price [EUR/kWh]` | EUR/kWh | Mean price of the month in which the recorded period starts | 2 |
| Calendar year | `year_num` | | Year of the end date, centered and scaled on the training years | annual |
| Regional statistics | `Weighted …` | | Population, gross domestic product, number of companies, unemployment rate; weighted by the days of the period in each year | annual |

The features marked "annual" take almost one value per year. When a whole year is held out, they can
only label the year. No reported forecast uses them (context `no_annual`); only the feature selection
is also shown with them (context `full`).

**Arms.** `with` uses all features of the stage. `without` removes the allocated quantity of the current
period. `strict` removes everything derived from an allocation: `balanced_per_day`,
`prev_balanced_per_day` and `prev_esq_per_day`.

**Transformations.** The four quantities per day and the two period lengths pass through
sign(x) · log(1 + |x|). Features are scaled to [0, 1] on the training records for LR, kNN, SVR and DNN.
Missing feature values are set to zero. The target is fitted as log(1 + y), scaled to [0, 1]. The
prediction is held within the range of the training target and transformed back.

**Variants.** `degree_days` adds heating degree days per day (base 15 °C) and their ratio to the
previous period to stage 1. `raw_target` fits the target in kWh. `absolute_error` fits LGBM on the
absolute error. `full_period` builds the features over the whole recorded period.

## 4. Feature selection

`src/readiness/selection.py`, on the training years of each fold only.

1. Mutual information, permutation importance (three repeats) and the split importance of a random
   forest with 100 trees are computed on up to 20,000 training records. Each is normalized to sum to
   one. The ranking uses their mean.
2. For every number of ranked features, a fixed LightGBM model (200 trees, learning rate 0.1, 31 leaves,
   at least 50 records per leaf, row share 0.8) is scored by sMAPE. Each training year is held out in
   turn, with up to 100,000 training records.
3. The smallest number is kept whose mean difference to the best is at most one standard error of that
   difference.

The length of the period, the seasonal shares, the household load profile share and the closing month
are always kept.

## 5. Training and test data

- **Leave one year out** (`loyo`, the main results): each settlement year from 2019 to 2023 is held out
  once, and the models are trained on the other four.
- **Expanding window** (`expanding`): the models are trained only on the years before the held-out one,
  2020 to 2023.
- All splits inside the training years keep the records of a market location together: the folds of the
  search and the records that decide when training stops.
- The base seed is 17. Repeats use the seeds 18 and 19 with the configuration chosen at the base seed.

## 6. Hyperparameter search

`src/readiness/models.py` and `src/readiness/config.py`. For every model and fold, 30 configurations are
drawn at random and compared by the squared error on the log scale in a threefold cross-validation. The
variant `absolute_error` uses the absolute error instead. The search runs on a share of the training
records, stratified by consumption. The chosen configuration is then fitted on all training records of
the fold.

| Model | Parameter | Search space |
|---|---|---|
| LR (ridge) | `alpha` | log-uniform 0.001 to 1,000 |
| kNN | `n_neighbors` | 5, 10, 20, 50, 100, 200 |
| | `weights` | uniform, distance |
| | `p` | 1, 2 |
| DT | `max_depth` | none, 8, 12, 16, 20, 30 |
| | `min_samples_leaf` | 1, 5, 20, 50, 100, 200 |
| | `min_samples_split` | 2, 10, 50, 200 |
| | `max_features` | all, 0.7, 0.5, square root |
| RF | `max_depth` | none, 12, 20, 30 |
| | `min_samples_leaf` | 1, 5, 20, 50, 100 |
| | `max_features` | 1.0, 0.7, 0.5, 0.3, square root |
| | `max_samples` | 1.0, 0.5, 0.3 |
| LGBM | `learning_rate` | log-uniform 0.01 to 0.3 |
| | `num_leaves` | 15, 31, 63, 127, 255 |
| | `min_child_samples` | 20, 50, 100, 200, 500 |
| | `colsample_bytree` | uniform 0.5 to 1.0 |
| | `subsample` | uniform 0.6 to 1.0, redrawn for every tree |
| | `reg_alpha`, `reg_lambda` | log-uniform 1e-8 to 10 |
| XGB | `max_depth` | integers 4 to 12 |
| | `learning_rate` | log-uniform 0.01 to 0.3 |
| | `subsample` | uniform 0.6 to 1.0 |
| | `colsample_bytree` | uniform 0.5 to 1.0 |
| | `min_child_weight` | log-uniform 1 to 100 |
| | `reg_alpha`, `reg_lambda` | log-uniform 1e-8 to 10 |
| SVR | `C` | log-uniform 0.1 to 100 |
| | `epsilon` | log-uniform 0.001 to 0.1 |
| | `kernel` | rbf, linear |
| | `gamma` | scale, auto |
| DNN | `hidden_layers` | 1, 2, 3, 4 |
| | `units` per layer | 32, 64, 128, 256 |
| | `dropout` | 0, 0.1, 0.2, 0.3, 0.4, 0.5 |
| | `learning_rate` | log-uniform 0.0001 to 0.01 |

| Fixed setting | Value |
|---|---|
| Share of the training records used in the search | 20 %; DNN 5 %; SVR 5 % of its training sample |
| Training records of SVR | 20 % of the training years |
| Trees of RF | 100 in the search, 300 in the final fit |
| Largest number of trees of LGBM and XGB | 3,000 |
| Early stopping of LGBM and XGB | after 50 rounds without improvement |
| DNN | ReLU layers, Adam, batch size 512, at most 200 epochs, stop after 10 epochs without improvement |
| Records held out for early stopping | 15 % of the market locations |

`docs/selected_configurations.csv` lists the configuration chosen for every model and held-out year.

## 7. Evaluation

- **Accuracy** (`metrics.py`): sMAPE on the scale from 0 to 200 %, MAE, RMSE, WAPE and the deviation of
  the total volume. The skill is one minus the error of the forecast divided by the error of the
  allocation. Zero means as good as the allocation.
- **Intervals** (`inference.py`): within a year or a set of years, 2,000 bootstrap draws of market
  locations, each with all its records. Across years, a 95 % t interval with one value per year.
- **Learning curve** (`learning_curve.py`): 1, 2, 5, 10, 20, 60 and 100 % of the training market
  locations, each drawn with the seeds 17, 18 and 19.

## 8. Cost model

`src/readiness/economics.py` and `src/readiness/prices.py`, for every record:

```
total cost             = forecast · p_purchase + (metered − forecast) · p_settlement
mis-procurement cost   = |forecast − metered| · |p_purchase − p_settlement|
```

- **Settlement price:** the published monthly price for excess and shortfall quantities in the month in
  which the period ends.
- **Purchase price:** the mean of the monthly baseload futures prices over the purchase window. The
  reference schedule buys equal amounts every month from 21 to 4 months before the delivery starts.
  Purchases two calendar years before the delivery year are priced with the future for that year, all
  others with the future for the next year. For purchases in 2020 only the next-year price was
  available.
- **Other schedules:** more weight on early months; 24 to 7 months ahead; 18 to 1 months ahead.
