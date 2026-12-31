# Data

No real input data is stored in this repository. Invented data of the same structure are in
`example/sources/`. Every file below lies under the folder named by
`DATA_ROOT` in `.env`. Files in `00_Sources/` are obtained by hand; every other file is
written by a script of the chain.

## Layout

```
DATA_ROOT/
  00_Sources/                         obtained by hand
    settlement_lists/                 Excel lists of the settlement, confidential
    Mehr-Mindermengen-Preise-Strom_02-2025.csv
    Day-ahead-prices/                 one CSV per year
    load_profileH0.csv
    weather_data_raw.csv
    statistical_data_raw.csv
  01_Raw/MMMA_data_raw.csv            00_combine_settlement_lists.py
  MMMA_prices.csv                     05_prepare_sources.py
  02_Cleaned/                         05_prepare_sources.py, 10_clean.py
  03_Encoded/features_*.pkl           20_features.py
  04_Fits/                            25_selection.py, 26_selection_weighting.py,
                                      30_models.py, 70_learning_curve.py
```

## Sources (`00_Sources/`)

### Settlement lists: `settlement_lists/**/*.xlsx`, `settlement_lists/exclude.txt`

- **What:** the excess and shortfall quantity settlement between the distribution system
  operator and the supplier, one record per market location and settlement period.
  Confidential and not published.
- **Retrieval:** exported from the utility's billing system, one or more lists per
  application year.
- **Format:** sheet `Tabelle1`, two header rows. A column is named `top_bottom`
  (`Bilanzierte Menge_KWH`) or `bottom` where the top cell is empty (`MaLo`).
- **Columns used:** `MaLo` (market location, text), `IDE: Crossreferenznummer` (text,
  `MMM` + 12 digits; a higher number is a later correction), `Anwendungsjahr MeMi`
  (application year), `Beginndatum …`, `Endedatum Mehr- und Mindermengenabrechnung` (text,
  `DD.MM.YYYY`), `Bilanzierte Menge_KWH` (allocated quantity, kWh), `Auslösende
  Abr.menge_KWH` (metered quantity, kWh), `Menge MeMi_KWH` (settled quantity, kWh),
  `Bruttobetrag MeMi_EUR` (settled amount, EUR). Dropped as redundant: `Sparte`,
  `Nettobetrag Abrechnung_EUR`, `Steuerbasisbetrag_EUR`, `Nettobetrag Energies_EUR`,
  `Steuerbetrag MeMi_EUR`.
- **Period of the quantities:** the start and end dates describe the whole reading period.
  The allocated, metered and settled quantities cover only its part in the application
  year, from 1 January, or the start date if later, to the reading. The lists are filtered
  on the application year and on an end date in that year, so the part of a period before
  1 January is in no list. About 85 % of the records begin in the year before.
- **`exclude.txt`:** names of the lists that are not read, one per line: one list repeats
  another, and in one list the sheet `Tabelle1` holds a single row (the file has a second
  sheet). Kept beside the lists and not tracked, because the file names name the parties.
- **Read by:** `00_combine_settlement_lists.py`.

### Settlement prices: `Mehr-Mindermengen-Preise-Strom_02-2025.csv`

- **What:** the published monthly price for excess and shortfall quantities, electricity,
  EUR/kWh, January 2014 to March 2025. The same for all of Germany.
- **Retrieval:** manual download from the electricity industry association BDEW,
  https://www.bdew.de/energie/mehr-mindermengenabrechnung-strom/, file as of February 2025.
- **License:** none stated by the publisher; the file is described here, not published.
- **Format:** `;`-separated, decimal comma. Columns `Anwendungsmonat` (German month
  abbreviation and two-digit year, `Mrz 14`), `Mehr-/Mindermengenpreis Strom [Euro/kWh]`.
- **Read by:** `05_prepare_sources.py`.

### Day-ahead prices: `Day-ahead-prices/energy-charts_Stromproduktion_und_Börsenstrompreise_in_Deutschland_<year>.csv`

- **What:** hourly day-ahead auction price for Germany, EUR/MWh, 2016 to March 2025.
  Bidding zone DE-AT-LU up to 30 September 2018, DE-LU from 1 October 2018.
- **Retrieval:** manual download from Energy-Charts (Fraunhofer ISE), one file per year,
  March 2025. The files do not name the bidding zone; it follows from the Energy-Charts
  interface (`https://api.energy-charts.info/price?bzn=DE-LU`), which returns the same
  prices for the zones above.
- **License:** CC BY 4.0, source Bundesnetzagentur | SMARD.de, as stated by Energy-Charts for
  both zones.
- **Format:** UTF-8 with byte order mark. Columns `Date (MEZ)` (local time with UTC offset,
  `2018-01-01T00:00+01:00`), `Day Ahead Price (EUR/MWh)`.
- **Read by:** `05_prepare_sources.py`.

### Weather: `weather_data_raw.csv`

- **What:** hourly observations for one point of the service area, 2018 to 2024, UTC.
  Meteostat interpolates the point from nearby stations; it is not a single station.
- **Retrieval:** Meteostat Python library 1.6.8, `Hourly(Point(lat, lon, alt),
  datetime(2018, 1, 1), datetime(2024, 12, 31)).fetch()`, written with
  `to_csv(index_label="DateTime")`. The coordinates identify the service area and are not
  in the repository.
- **License:** CC BY 4.0; credit goes to Meteostat and the weather services behind it.
- **Columns:** Meteostat's hourly layout: `DateTime`, `temp` (°C), `dwpt`, `rhum`, `prcp`,
  `snow`, `wdir`, `wspd`, `wpgt`, `pres`, `tsun` (sunshine, minutes in the hour), `coco`.
  Only `temp` and `tsun` are used.
- **Read by:** `05_prepare_sources.py`. Not published, because it locates the service area.

### Regional statistics: `statistical_data_raw.csv`

- **What:** annual figures for the region of the service area, 2001 to 2023.
- **Retrieval:** compiled by hand from GENESIS, the database of the Federal Statistical
  Office (Destatis). The tables and the regional key are not named, because they
  would identify the region.
- **License:** Data license Germany, attribution, version 2.0 (dl-de/by-2-0).
- **Format:** `;`-separated, decimal comma. Columns `Year`, `Population` (persons),
  `GDP [Millions EUR]`, `Number of companies`, `Rate of unemployment [%]`.
- **Read by:** `05_prepare_sources.py`. Not published, because the series would
  identify the region.

### Household load profile: `load_profileH0.csv`

- **What:** the standard load profile H0 of the electricity industry association (BDEW,
  formerly VDEW), static, W per quarter hour, scaled to 1,000 kWh a year.
- **Retrieval:** manual download.
- **Format:** UTF-8 with byte order mark, `;`-separated, decimal comma, 96 rows. Columns
  `Time` (end of the quarter hour, `00:15` to `00:00`) and one per season and type of day
  (`Winter_Saturday`, …, `Transition_WorkingDay`).
- **Read by:** `05_prepare_sources.py`.

### Forward quotes: `data/front_year_base_quotes.csv`

- **What:** daily price of the EEX baseload future for delivery in the following calendar
  year, market area Germany, EUR/MWh, 2017 to 2023. In 2017 the contract is Phelix-DE/AT,
  from 2018 on Phelix-DE.
- **Source:** the charts in the monitoring reports 2018 to 2024 of the Federal Network Agency
  and the Federal Cartel Office (https://data.bundesnetzagentur.de), whose lines are vector
  graphics. `tools/read_futures_charts.py` reads them; file and page of each chart stand
  there. The values printed in the reports, annual means included, are met within 1 %.
- **Format:** `;`-separated, decimal comma and thousands dot, newest first. Columns `Datum`
  (`DD.MM.YYYY`), `Schluss`. The last days of December are missing where the chart ends
  earlier.
- **Retrieval:** download the reports into one folder, then run
  `python tools/read_futures_charts.py FOLDER`, which writes the file. The daily prices belong to
  the exchange, so they are described here and not published.
- **Read by:** `prices.daily_quotes` (scripts 45, 50, 52, 55, 85). A file of the same name in
  `00_Sources` comes first; the example uses this for its invented prices.

### Forward quotes, year after next: `data/second_year_base_quotes.csv`

- **What:** daily price of the EEX baseload future for delivery in the calendar year after
  next, EUR/MWh, trading years 2017, 2018, 2019 and 2021. No chart was found for 2020.
- **Source:** vector charts in Agora Energiewende, Die Energiewende im Stromsektor: Stand der
  Dinge 2017 (p. 36) and 2018 (p. 40) and the slides for 2019 (p. 47), and in BDEW,
  Strompreisanalyse Juli 2022 (slide 49). `tools/read_second_year_charts.py` reads them. The
  next-year future drawn in the same charts meets `front_year_base_quotes.csv` within 0.7 %
  (median per trading year), which also confirms that series from two further publishers.
- **Retrieval:** as above, with `python tools/read_second_year_charts.py FOLDER`, after the first
  file has been written.
- **Use:** prices the tranches bought two calendar years before the delivery year, so that
  each is priced with the future of its delivery year. For 2020 the next-year future stands
  in; it was slightly cheaper than the one for 2022.
- **Format:** as above.
- **Read by:** `prices.second_year_quotes`, from the folder of the first file. The example has
  none and prices every tranche with the next-year future.

### Clearing register, optional: `02_Cleaned/clearing_data_cleaned.pkl` or `01_Raw/BiLa_data_raw.csv`

- **What:** the market locations of the network with their load profile class, for the last
  two study years. Confidential and not published.
- **Columns used:** market location (`MaLo` or `Marktlokation`), load profile class (`Profile`
  or `ProfilBezeichnung Extern`).
- **Read by:** `47_strata.py`, which groups the records by class. The classes carry the network
  operator's abbreviations, so the result tables number them instead. Without the file these
  rows are left out.

## Files written by the chain

| File | Written by | Read by | Content |
|---|---|---|---|
| `01_Raw/MMMA_data_raw.csv` | 00 | 10 | all settlement lists one after the other, with `SourceFile` (name of the list); nothing joined or cleaned |
| `MMMA_prices.csv` | 05 | 45, 50, 52, 55, 85 | `Application Month` (`Jan 14`, English abbreviations), `Excess/Shortfall Quantity Price [EUR/kWh]` |
| `02_Cleaned/dayaheadprice_data_cleaned.pkl` | 05 | 20 | `Month` (`Jan 18`), `Day Ahead Price [EUR/kWh]`; mean of each calendar month in Berlin time, 2018 to 2023 |
| `02_Cleaned/meteorological_data_cleaned.pkl` | 05 | 20 | `DateTime` (UTC day), `Temperature (°C)_max`, `_min`, `_mean`, `_std`, `Sunshine Duration (min)_sum`; 2018 to 2024 |
| `02_Cleaned/statistical_data_cleaned.pkl` | 05 | 20 | `Year`, `Population`, `GDP [Millions EUR]`, `Number of companies`, `Rate of unemployment [%]`; 2018 to 2023. Every column except `Year` becomes a feature |
| `02_Cleaned/household_profile_cleaned.pkl` | 05 | 20 | `DateTime` (day), `Household profile (kWh/day)`; dynamized profile H0, 2018 to 2024 |
| `02_Cleaned/mmma_data_cleaned.pkl` | 10 | 15, 20, 55, 85 | cleaned settlement records with the preceding period attached; all settlement years |
| `03_Encoded/features_stage2.pkl` | 20 | 25, 26, 30, 40, 45, 47, 50, 70 | the records of 2019 to 2023 with every feature of both information stages, over the effective period: the part of a settlement period from 1 January of the year it ends in, which is the part its quantities refer to |
| `03_Encoded/features_full_period.pkl` | 20 | 30 | the same records with the features over the whole settlement period, without the profile share |
| `04_Fits/selections/*.json` | 25 | 25 | the fold-wise feature selection |
| `04_Fits/selection_weightings/*.json` | 26 | 26 | the same selection under other weightings of its criteria, with the criteria of every candidate |
| `04_Fits/runs/<variant>/*.json`, `*.parquet` | 30 | 40, 45, 47, 50, 52, 70 | hyperparameters and held-out predictions per model unit, with a running number for the market location; one folder per variant of the design |
| `04_Fits/curve/*.json` | 70 | 70 | learning-curve fits |

## How the sources are prepared

`05_prepare_sources.py` (functions in `src/readiness/sources.py`):

- **Settlement prices:** columns renamed; German month abbreviations (`Mrz`, `Mai`, `Okt`,
  `Dez`) replaced by English ones.
- **Day-ahead price:** yearly files concatenated; prices of the same time stamp averaged;
  converted to EUR/kWh; restricted to the stamps of 2018 to 2023 as written in the files;
  converted to Berlin time; unweighted mean per calendar month.
- **Weather:** missing sunshine hours take the median of their calendar month over all
  hours and years; missing temperatures stay missing; daily maximum, minimum, mean and
  standard deviation of the hourly temperature and the daily sum of sunshine, on UTC days.
- **Regional statistics:** GDP of a year without a figure repeats the previous year (2023);
  the number of companies in 2019 is replaced by the rounded mean of 2018 and 2020;
  restricted to 2018 to 2023.
- **Household profile:** energy per day by season (winter 1 November to 20 March, summer
  15 May to 14 September, transition otherwise) and type of day, multiplied by the
  dynamization factor of the day of the year (VDEW 2000, "Anwendung der Repräsentativen
  VDEW-Lastprofile Step-by-step", p. 19), rounded to four decimals. Public holidays are
  treated as the weekday they fall on.

`00_combine_settlement_lists.py` reads every list below `settlement_lists/` (folders and
files in alphabetical order, ignoring case), except those named in `exclude.txt`, and
appends them. Deduplication and every other cleaning step happen in `10_clean.py`.

## Details of the preparation that shape the features

1. **Weather days are UTC days**, not local days; a day runs from 01:00 or 02:00 local time.
2. **Missing sunshine is in effect set to zero.** The month median over all hours is zero
   in ten of twelve months (night hours), so a missing daytime hour also becomes zero.
3. **Time stamps with a wrong UTC offset** in the day-ahead files are read as written.
   Where one then coincides with a neighboring stamp, the two prices are averaged; the
   hour it should have filled stays empty.
4. **The day-ahead period is cut on text**, comparing stamps such as
   `2018-01-01 00:00:00+01:00` with `"2018-01-01"` and `"2024-01-01"`, before the
   conversion to Berlin time.
5. **The monthly day-ahead price is an unweighted mean** of the hours, not weighted by
   consumption.
6. **Two values of the regional statistics are set by hand** (GDP 2023, companies 2019).
7. **Unreadable dates in the settlement lists** become missing values and the record is
   later dropped without its own step in the cleaning cascade (it disappears in
   "deduplicated").
8. **Two settlement lists are excluded by name.** One repeats another; the check that it is
   a complete duplicate is not part of the code. The other has a single row on the sheet
   `Tabelle1`; its second sheet is not read.
