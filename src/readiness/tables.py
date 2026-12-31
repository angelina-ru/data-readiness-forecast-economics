"""The manuscript tables in LaTeX, built from the result tables.

Written for the journal's class: `tabular*` across the text width, `\\botrule`, the note in
`\\footnotetext` inside the float. No comma in numbers (a thin space separates thousands),
emphasis in bold only. Values and counts in the notes are read from the result tables;
statements made in words (such as "a quarter of the periods") are not.
"""

from __future__ import annotations

import re
from itertools import product
from pathlib import Path

import pandas as pd

from . import (benchmarks, config, features, io, procurement, retransformation, stages, strata,
               weighting)

LATEX_DIR = config.TABLE_DIR / "latex"
MAIN_MODELS = ["LGBM", "RF", "DNN"]
APPENDIX_MODELS = ["XGB", "kNN", "DT", "SVR", "LR"]
ARMS = [("with", "allocation available"), ("without", "allocation removed"),
        ("strict", "allocation and lags removed")]

# The categorical predictor, which `stages.stage_columns` lists separately.
MONTH = "Month"
SOURCE_ORDER = ("settlement record", "calendar", "weather", "wholesale market")

# LaTeX fragments used by several tables.
ROW_END = r"\\"
DASH = r"\multicolumn{1}{c}{---}"
ITALIC = r"\textit"
BOLD = r"\textbf"
PERCENT = r"\%"


def group_row(span: int, heading: str) -> str:
    """A sub-heading that runs across the table rather than sitting in the first column."""
    return r"\multicolumn{" + str(span) + "}{l}{" + ITALIC + "{" + heading + "}}"


def write(frame: pd.DataFrame, name: str, column_format: str,
          caption: str = "", label: str = "", note: str = "",
          rule_before_last: bool = False, header: list[str] | None = None,
          gap_after: set[int] | None = None, column_gap: int | None = None) -> Path:
    """Write one table float. `header` gives the head as finished lines where it spans two
    levels; `gap_after` adds space after the given body rows; `column_gap` sets the space
    beside each column in points, for wide tables.
    """
    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    path = LATEX_DIR / f"{name}.tex"

    def cell(value) -> str:
        """A per cent sign starts a comment in LaTeX, so it has to be escaped."""
        if pd.isna(value):
            return ""
        text = str(value)
        return text.replace("%", "\\%") if "\\%" not in text else text

    end = " \\\\"
    head = header or [" & ".join(cell(c) for c in frame.columns) + end]
    body = []
    for index, row in enumerate(frame.to_numpy()):
        first = cell(row[0])
        line = (first if first.startswith("\\multicolumn")
                else " & ".join(cell(v) for v in row))
        body.append(line + end + ("[0.4em]" if index in (gap_after or ()) else ""))
    if rule_before_last and len(body) > 1:
        body.insert(len(body) - 1, "\\midrule")

    lines = ["\\begin{table}[h]"]
    if caption:
        lines.append("\\caption{" + caption + "}\\label{" + (label or name) + "}")
    if column_gap is not None:
        lines.append("\\setlength{\\tabcolsep}{" + f"{column_gap}pt" + "}")
    lines += [
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}" + column_format + "}",
        "\\toprule%",
        *head,
        "\\midrule",
        *body,
        "\\botrule",
        "\\end{tabular*}",
    ]
    if note:
        lines.append("\\footnotetext{Note: " + note + "}")
    lines.append("\\end{table}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  {path.name:36s} {len(frame):3d} rows")
    return path


def pad(value, digits: int = 2) -> str:
    """`number`, with the integer part padded with a LaTeX phantom to two digits, so that a
    column aligns on the decimal point.
    """
    text = number(value, digits)
    missing = 2 - len(text.split(".")[0])
    return (r"\phantom{" + "0" * missing + "}" + text) if missing > 0 else text


WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve")


def words(count: int) -> str:
    """A small count written out, as the notes use it."""
    return WORDS[int(count)]


def day(date: str) -> str:
    """A date written out: "2021-12-06" gives "6 December 2021"."""
    stamp = pd.Timestamp(date)
    return f"{stamp.day} {stamp:%B %Y}"


def number(value, digits: int = 2, signed: bool = False) -> str:
    """Fixed decimals, a thin space between thousands, empty for a missing value; signed
    and negative values in maths mode, so the minus prints as such.
    """
    if pd.isna(value):
        return ""
    text = f"{value:+,.{digits}f}" if signed else f"{value:,.{digits}f}"
    text = text.replace(",", "\\,")
    return "$" + text + "$" if signed or value < 0 else text


def span(low, high, digits: int = 2) -> str:
    """The range from a low to a high value."""
    return f"{number(low, digits)} to {number(high, digits)}"


def interval(low, high, digits: int = 3) -> str:
    """A 95 per cent interval, both limits signed."""
    return f"{number(low, digits, signed=True)} to {number(high, digits, signed=True)}"


def listing(names: list[str]) -> str:
    """Names as they stand in a sentence: "A, B and C"."""
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


# Table 2 starts at this step of `cleaning_steps.csv`, found by name.
CASCADE_START = "raw, excluding the partial year"

QUALITY_STEPS = (
    "deduplicated", "billed amount above zero", "balanced amount above threshold",
    "sign of settled amount consistent", "implausible single record removed",
    "settlement period at most 500 days",
)


def preprocessing() -> None:
    """Table 2: the cleaning cascade from the extract without the partial year, grouped into
    quality filters and the scope of the forecast; shares of that extract.
    """
    steps = io.read_table("cleaning_steps")
    begins = steps.index[steps["Step"] == CASCADE_START]
    if len(begins) != 1:
        raise SystemExit(f"the cleaning cascade has no single step named {CASCADE_START!r}")
    steps = steps.loc[begins[0]:].reset_index(drop=True)
    raw = int(steps["Records"].iloc[0])
    quality = steps[steps["Step"].isin(QUALITY_STEPS)]
    scope = steps[~steps["Step"].isin(QUALITY_STEPS)].iloc[1:]

    previous = steps.loc[steps["Step"] == "preceding period available", "Removed"].iloc[0]

    def share(removed) -> str:
        value = 100 * removed / raw
        return ("$<0.01$" + PERCENT) if value < 0.01 else (number(value, 2) + PERCENT)

    def percent(removed) -> str:
        return f"{100 * removed / raw:.1f}"

    def block(part, heading, rows):
        rows.append({"Step": group_row(4, heading)})
        for _, r in part.iterrows():
            rows.append({"Step": r["Step"][0].upper() + r["Step"][1:],
                         "Removed": number(-r["Removed"], 0, signed=True),
                         "Share": share(r["Removed"]),
                         "Remaining": number(r["Records"], 0)})

    rows = [{"Step": "Raw extract, excluding the partial final year",
             "Removed": DASH, "Share": DASH, "Remaining": number(raw, 0)}]
    gaps = {0}
    block(quality, "Quality and plausibility filters", rows)
    rows.append({"Step": ITALIC + "{Subtotal}",
                 "Removed": number(-quality["Removed"].sum(), 0, signed=True),
                 "Share": share(quality["Removed"].sum()),
                 "Remaining": number(steps.loc[quality.index[-1], "Records"], 0)})
    gaps.add(len(rows) - 1)
    block(scope, "Scope of the forecasting problem", rows)
    rows.append({"Step": BOLD + "{Analysed sample}", "Removed": DASH, "Share": DASH,
                 "Remaining": BOLD + "{" + number(steps["Records"].iloc[-1], 0) + "}"})

    write(pd.DataFrame(rows).fillna(""), "table2_preprocessing", "l rrr",
          caption="From the raw extract to the analysed sample",
          label="tab:preprocessing", rule_before_last=True, gap_after=gaps,
          header=["Step & Removed & Share & Remaining " + ROW_END],
          note=f"Shares are of the raw extract. Quality and plausibility filters remove "
               f"{percent(quality['Removed'].sum())} per cent of it. The remaining exclusions "
               f"follow from the forecasting problem rather than from any defect: a "
               f"settlement period without a predecessor carries none of the lagged "
               f"predictors the models use, which is the largest single reduction at "
               f"{percent(previous)} per cent, and the study period removes a further "
               f"{percent(steps['Removed'].iloc[-1])} per cent.")


def sample_composition() -> None:
    """Tables 3 and 4: the sample by settlement year, and the distribution of the metered
    quantity.
    """
    by_year = io.read_table("sample_by_year")
    panel = pd.DataFrame({
        "Year": by_year["Settlement year"].astype(str),
        "Records": by_year["Settlement records"].map(lambda v: number(v, 0)),
        "Locations": by_year["Market locations"].map(lambda v: number(v, 0)),
        "Consumption": by_year["Median consumption [kWh]"].map(lambda v: number(v, 0)),
        "Length": by_year["Median period length [days]"].map(lambda v: number(v, 0))})
    head = [
        " & & Market & Median consumption & Median period length " + ROW_END,
        "Year & Records & locations & (kWh) & (days) " + ROW_END,
    ]
    write(panel, "table3_sample_by_year", "l rrrr",
          caption="Sample by settlement year",
          label="tab:sample-by-year", rule_before_last=True, header=head,
          note="A market location contributes about one settlement record per year, so the "
               "two counts are of similar magnitude. Market locations in the closing row are "
               "distinct locations across the whole period and are therefore fewer than the "
               "sum of the yearly counts.")

    # The metered quantity only; the period structure is in the text.
    distributions = io.read_table("sample_distributions")
    records = int(by_year["Settlement records"].iloc[-1])
    quantity = distributions[distributions["Group"] == "Metered quantity per record"]
    rows, closing = [], set()
    for _, r in quantity.iterrows():
        unit = r["Unit"] if pd.notna(r["Unit"]) else ""
        digits = 0 if unit == "kWh" else 2
        rows.append({"Statistic": r["Statistic"] + (f" ({unit})" if unit else ""),
                     "Value": number(r["Value"], digits)})
        # The last two rows describe the whole sample.
        if r["Statistic"] == "Maximum":
            closing.add(len(rows) - 1)
    write(pd.DataFrame(rows), "table4_distributions", "l r",
          caption="Distribution of the metered quantity across settlement records",
          label="tab:distributions", gap_after=closing,
          header=["Statistic & Value " + ROW_END],
          note="A quarter of the records hold less than two hundred kilowatt hours, in the "
               "part of the period that falls in the year it ends in. Each of the first six rows summarises how the metered "
               f"quantity is distributed over the {number(records, 0)} settlement records, "
               "one record "
               "being one settlement period for one market location. The last two rows are "
               "of a different kind: the ratio is dimensionless and the volume is a sum over "
               "all records rather than a statistic of one.")


# Wording of each predictor in table 5.
PREDICTOR_NAMES = {
    "balanced_per_day": "allocated quantity per day",
    "prev_balanced_per_day": "allocated quantity per day, previous period",
    "prev_billing_per_day": "metered quantity per day, previous period",
    "prev_esq_per_day": "settled quantity per day, previous period",
    "Periodlength (days)": "length of the settlement period",
    "Prev_Periodlength (days)": "length of the previous period",
    "frac_winter": "share of the period falling in winter",
    "frac_spring": "share of the period falling in spring",
    "frac_summer": "share of the period falling in summer",
    "frac_autumn": "share of the period falling in autumn",
    features.PROFILE_SHARE: "share of the household profile falling in the period",
    f"{features.TEMPERATURE}_mean": "temperature over the period, mean",
    f"{features.TEMPERATURE}_min": "temperature over the period, minimum",
    f"{features.TEMPERATURE}_max": "temperature over the period, maximum",
    f"{features.TEMPERATURE}_std": "temperature over the period, standard deviation",
    features.SUNSHINE: "sunshine duration, mean per day",
    "Day Ahead Price [EUR/kWh]": "day-ahead price, month the period opens in",
    MONTH: "calendar month, twelve indicators",
}
PREDICTOR_NAMES |= {
    features.DEGREE_DAYS: "heating degree days per day of the period",
    features.DEGREE_DAYS_RATIO: "ratio of heating degree days to the previous period",
}
# Whether a predictor is known when the volume is bought, 21 to 4 months before 1 January of
# the year the period ends in.
PLANNED, PARTLY, UNKNOWN = "planned", "partly", "no"
KNOWN_AT_PURCHASE = {
    "balanced_per_day": PLANNED,
    "prev_balanced_per_day": PARTLY,
    "prev_billing_per_day": PARTLY,
    "prev_esq_per_day": PARTLY,
    "Periodlength (days)": PLANNED,
    "Prev_Periodlength (days)": PARTLY,
    "frac_winter": PLANNED,
    "frac_spring": PLANNED,
    "frac_summer": PLANNED,
    "frac_autumn": PLANNED,
    features.PROFILE_SHARE: PLANNED,
    MONTH: PLANNED,
    f"{features.TEMPERATURE}_mean": UNKNOWN,
    f"{features.TEMPERATURE}_min": UNKNOWN,
    f"{features.TEMPERATURE}_max": UNKNOWN,
    f"{features.TEMPERATURE}_std": UNKNOWN,
    features.SUNSHINE: UNKNOWN,
    "Day Ahead Price [EUR/kWh]": UNKNOWN,
    features.DEGREE_DAYS: UNKNOWN,
    features.DEGREE_DAYS_RATIO: UNKNOWN,
}
# Table 5 names the market price after its market.
SOURCE_NAMES = {"market price": "wholesale market"}


def predictor_source(column: str) -> str:
    source = stages.SOURCE.get(column, "calendar")
    return SOURCE_NAMES.get(source, source)


def mark(present: bool) -> str:
    return "$\\bullet$" if present else "$\\circ$"


def predictors() -> None:
    """Table 5: which predictor each stage and arm includes, in the context reported, and
    whether it is known when the volume is bought."""
    stage1 = set(stages.stage_columns(1, "with", "no_annual")[0]) | {MONTH}
    without = set(stages.stage_columns(2, "without", "no_annual")[0]) | {MONTH}
    strict = set(stages.stage_columns(2, "strict", "no_annual")[0]) | {MONTH}
    stage2 = list(stages.stage_columns(2, "with", "no_annual")[0]) + [MONTH]

    rows, gaps = [], set()
    for group in SOURCE_ORDER:
        members = [c for c in stage2 if predictor_source(c) == group]
        if not members:
            continue
        if rows:
            gaps.add(len(rows) - 1)
        rows.append({"Predictor": group_row(7, group.capitalize())})
        for column in members:
            rows.append({
                "Predictor": PREDICTOR_NAMES.get(column, column),
                "1": mark(column in stage1), "2": mark(True),
                "With": mark(True),
                "Without": mark(column in without),
                "Strict": mark(column in strict),
                "Known": KNOWN_AT_PURCHASE[column]})
    gaps.add(len(rows) - 1)
    rows.append({"Predictor": group_row(7, "Heating degree days, added to stage 1 in a variant")})
    for column in stages.DEGREE_DAY_NUMERIC:
        rows.append({"Predictor": PREDICTOR_NAMES[column], "1": mark(False), "2": mark(False),
                     "With": mark(True), "Without": mark(True), "Strict": mark(True),
                     "Known": KNOWN_AT_PURCHASE[column]})

    head = [
        " & \\multicolumn{2}{c}{Stage} & \\multicolumn{3}{c}{Arm} & Known at \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-6}",
        "Predictor & 1 & 2 & With & Without & Strict & purchase \\\\",
    ]
    write(pd.DataFrame(rows).fillna(""), "table5_predictors", "l cc ccc c",
          caption="Predictors by information stage and ablation arm",
          label="tab:predictors", header=head, gap_after=gaps, column_gap=4,
          note="$\\bullet$ = included, $\\circ$ = excluded. Quantities enter as rates per "
               "day because settlement periods differ in length. Stage 2 adds the same "
               f"{words(len(stage2) - len(stage1))} "
               "contextual predictors to every arm. Covariates taking a single value per "
               "calendar year are excluded from the primary specification, because a "
               "year-wise evaluation cannot separate them from a label for the year. "
               "The last column refers to the purchase of the volume, 21 to 4 months before "
               "1 January of the year the period ends in. Planned: known as a plan, from the "
               "yearly reading cycle and the shape of the profile, not in its realised value; "
               "the level of the allocation follows from the preceding reading. Partly: known "
               "only for purchases made after the reading that closes the preceding period. "
               "No: values that occur after the purchases, except that the latest purchases can "
               "follow the month whose day-ahead price is used. The stages are therefore an "
               "upper bound on what the information can contribute.")


def accuracy(models: list[str], name: str, label: str, caption: str, note: str) -> None:
    """Tables 6 and A1: median sMAPE and MAE skill per model, stage and arm."""
    summary = io.read_table("accuracy_summary_loyo")
    rows, gaps = [], set()
    for position, model in enumerate(models):
        smape = {"Model": model, "Metric": "sMAPE"}
        skill = {"Model": "", "Metric": "Skill"}
        for arm, _ in ARMS:
            for stage in (1, 2):
                part = summary[(summary["Stage"] == stage) & (summary["Arm"] == arm)
                               & (summary["Model"] == model)]
                key = f"S{stage} {arm}"
                if len(part):
                    smape[key] = number(part.iloc[0]["sMAPE"])
                    skill[key] = number(part.iloc[0]["SkillMAE"], 3, signed=True)
                else:
                    smape[key] = ABSENT
                    skill[key] = ABSENT
        rows.append(smape)
        rows.append(skill)
        if position < len(models) - 1:
            gaps.add(len(rows) - 1)

    head = [
        " & & \\multicolumn{2}{c}{With} & \\multicolumn{2}{c}{Without} "
        "& \\multicolumn{2}{c}{Strict} \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}",
        "Model & Metric & Stage 1 & Stage 2 & Stage 1 & Stage 2 & Stage 1 & Stage 2 \\\\",
    ]
    write(pd.DataFrame(rows), name, "l c cccccc",
          caption=caption, label=label, header=head, gap_after=gaps, note=note)


def quotes_have_a_gap() -> bool:
    return (config.TABLE_DIR / "price_gap_coverage.csv").is_file()


def quote_gap_note() -> str:
    """The sentence on the interruption of the quotes; empty if there is none."""
    if not quotes_have_a_gap():
        return ""
    gap = io.read_table("price_gap_coverage").iloc[0]
    before, after = day(gap["Last quote before the gap"]), day(gap["First quote after the gap"])
    return (f" The quote series carries no observation between {before} and {after}; that "
            "interruption was bridged linearly on the daily quotes of the same instrument.")


def prices_by_year() -> None:
    """Table 8: prices, the marginal cost of forecast volume, its robustness and the share of
    the mis-procurement cost, per year.
    """
    derivative = io.read_table("cost_derivative_by_year").set_index("Year")
    robust = io.read_table("procurement_sign_robustness").set_index("Year")
    share = io.read_table("economics_misprocurement_by_year_loyo_s1_with")
    schedules = words(robust["Schedules tested"].iloc[0])
    share = share[share["Scenario"] == "Allocation"].set_index("Year")

    rows = []
    for year in derivative.index:
        rows.append({
            "Year": str(year),
            "Procurement price": number(
                derivative.loc[year, "Procurement price [EUR/kWh]"], 4),
            "Settlement price": number(
                derivative.loc[year, "Settlement price [EUR/kWh]"], 4),
            "$\\partial C/\\partial V$": number(
                derivative.loc[year, "Marginal cost of forecast volume [EUR/kWh]"], 4,
                signed=True),
            "Same sign": ("$\\bullet$"
                          if robust.loc[year, "Same sign under every schedule"]
                          else "$\\circ$"),
            "Share": pad(share.loc[year, "Share of the scenario total [%]"], 1)})
    head = [
        " & \\multicolumn{3}{c}{Prices (EUR/kWh)} & Robustness & Mis-procurement \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-5} \\cmidrule(lr){6-6}",
        "Year & Procurement & Settlement & $\\partial C/\\partial V$ & Same sign "
        "& Share (\\%) \\\\",
    ]
    write(pd.DataFrame(rows), "table8_prices_by_year", "l ccc cc",
          caption="Prices, the marginal cost of forecast volume and its robustness, by year",
          label="tab:prices-by-year", header=head,
          note="$\\bullet$ = robust, $\\circ$ = not robust. "
               "Prices are weighted by metered volume and given in EUR per kilowatt hour. "
               "The marginal cost of forecast volume is the difference between the two "
               "prices and constitutes, by construction, the entire difference between "
               f"forecast scenarios in total cost. Robustness is assessed against {schedules} "
               "procurement schedules varying the weighting and the window bounds. A year "
               f"counts as robust only where all {schedules} agree on the direction."
               + quote_gap_note())


def cost_by_scenario() -> None:
    """Table 7: accuracy, costs and ranks of each scenario, stage 1 with the allocation."""
    concordance = io.read_table("economics_concordance_loyo_s1_with").sort_values("sMAPE")
    detail = io.read_table("economics_loyo_s1_with").set_index("Scenario")

    rows = []
    for _, r in concordance.iterrows():
        name = r["Scenario"]
        rows.append({
            "Scenario": "SLP" if name == "Allocation" else name,
            "sMAPE": number(r["sMAPE"]),
            "Volume dev. [GWh]": number(
                detail.loc[name, "Volume Deviation [kWh]"] / 1e6, 1, signed=True),
            "Total cost [MEUR]": number(r["Total cost [EUR]"] / 1e6, 3),
            "Regret [MEUR]": number(
                detail.loc[name, "Signed Regret [EUR]"] / 1e6, 3, signed=True),
            "Mis-proc. [MEUR]": number(r["Mis-procurement cost [EUR]"] / 1e6, 3),
            "Rank acc.": int(r["Rank by accuracy"]),
            "Rank cost": int(r["Rank by total cost"]),
            "Rank mis-proc.": int(r["Rank by mis-procurement"])})
    ideal = detail.loc["Ideal"]
    rows.append({
        "Scenario": "Perfect forecast", "sMAPE": "0.00",
        "Volume dev. [GWh]": "$+0.0$",
        "Total cost [MEUR]": number(ideal["Total Cost [EUR]"] / 1e6, 3),
        "Regret [MEUR]": "$+0.000$", "Mis-proc. [MEUR]": "0.000",
        "Rank acc.": "", "Rank cost": "", "Rank mis-proc.": ""})
    head = [
        " & & Volume dev. & \\multicolumn{3}{c}{Costs (MEUR)} "
        "& \\multicolumn{3}{c}{Ranks} \\\\",
        "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9}",
        "Scenario & sMAPE & (GWh) & Total & Regret & Mis-proc. & Acc. & Cost "
        "& Mis-proc. \\\\",
    ]
    write(pd.DataFrame(rows), "table7_cost_by_scenario", "l cc ccc ccc",
          caption="Cost of each forecast scenario under the settlement mechanism",
          label="tab:cost-by-scenario", rule_before_last=True, header=head,
          note="Results for the internal predictor set with the allocated quantity "
               "available, over 2019 to 2023. Total cost is the forward purchase plus the "
               "settlement of the deviation from metered consumption. Regret is the "
               "difference in total cost to a perfect forecast; a negative value means the "
               "scenario cost less than forecasting without error. Mis-procurement cost "
               "charges every scenario the volume of a perfect forecast and prices only the "
               "forecast error at the realised spread, so a perfect forecast scores zero by "
               "construction. SLP is the standard load profile, the incumbent method. "
               f"Ranks run within the {words(len(concordance))} scenarios above the rule.")


ORIGIN_ORDER = ("calendar", "settlement record", "weather", "market price",
                "regional statistics")
ABSENT = "---"


def candidate(name: str) -> str:
    """A column name as LaTeX text (underscore and degree sign escaped)."""
    return name.replace("_", "\\_").replace("°", "$^{\\circ}$")


def selection_frequency() -> None:
    """Table A2: folds in which each candidate was kept, per arm, in both contexts. A dash
    marks a candidate not in that pool; a dagger the structural columns.
    """
    frames, present = [], {}
    for context, label in [("no_annual", "primary"), ("full", "full pool")]:
        part = io.read_table(f"importance_selection_frequency_{context}")
        wide = part.pivot_table(index=["Origin", "Feature"], columns="Arm",
                                values="Folds kept")
        wide.columns = [f"{label}: {c}" for c in wide.columns]
        frames.append(wide)
        present[label] = set(part["Feature"])

    joined = pd.concat(frames, axis=1)
    structural = set(io.read_table("importance_selection_frequency_full")
                     .query("Structural")["Feature"])

    rows = []
    for origin in ORIGIN_ORDER:
        block = joined.loc[origin] if origin in joined.index.get_level_values(0) else None
        if block is None:
            continue
        rows.append({"Candidate": group_row(7, origin.capitalize())})
        for feature, values in block.sort_index().iterrows():
            row = {"Candidate": candidate(feature)
                   + ("$^{\\dagger}$" if feature in structural else "")}
            for column, value in values.items():
                row[column] = ABSENT if pd.isna(value) else f"{int(value)}"
            rows.append(row)

    frame = pd.DataFrame(rows).fillna("")
    write(frame, "tableA2_selection_frequency", "l" + "c" * (frame.shape[1] - 1),
          caption="Folds in which each candidate survived the reduction, out of "
                  f"{words(len(config.YEARS))}",
          label="tab:selection-frequency",
          note="The reduction is fitted inside each fold on its training years alone and is "
               "told nothing about where a candidate came from. A dash marks a candidate "
               "absent from that pool rather than one the reduction rejected: the primary "
               "pool excludes covariates taking a single value per calendar year, which the "
               "full pool admits. $\\dagger$ marks the structural columns, which are carried "
               "regardless of their rank. The month of the period end is among them, and each "
               "of its twelve indicators scores below every other candidate of the primary "
               "pool in all three arms; in the full pool only the covariates taking a single "
               "value per calendar year score lower. "
               f"Its count of {words(len(config.YEARS))} therefore records that it was "
               "never eligible to be "
               "dropped, not that it was strongly selected.")


# The purchase schedules as the tables name them.
SCHEDULE_COLUMNS = [
    ("monthly, equal, 21 to 4 months ahead", "Equal monthly"),
    ("front-loaded", "Front-loaded"),
    ("window shifted earlier, 24 to 7", "Earlier (24--7)"),
    ("window shifted later, 18 to 1", "Later (18--1)"),
]


def procurement_schedules() -> None:
    """Table A3: the marginal cost of forecast volume under each schedule, per year."""
    part = io.read_table("procurement_sensitivity")
    robust = io.read_table("procurement_sign_robustness")["Same sign under every schedule"]
    wide = part.pivot(index="Year", columns="Schedule",
                      values="Marginal cost of forecast volume [EUR/kWh]")
    rows = []
    for year in wide.index:
        row = {"Year": str(year)}
        for key, label in SCHEDULE_COLUMNS:
            row[label] = number(wide.loc[year, key], 4, signed=True)
        rows.append(row)

    head = [
        r" & \multicolumn{2}{c}{Tranche scheme, window 21--4} & "
        r"\multicolumn{2}{c}{Window, equal tranches} " + ROW_END,
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        "Year & Equal monthly & Front-loaded & Earlier (24--7) & Later (18--1) " + ROW_END,
    ]
    write(pd.DataFrame(rows), "tableA3_procurement_schedules", "l rrrr",
          caption="Marginal cost of forecast volume under alternative procurement schedules",
          label="tab:procurement-schedules", header=head,
          note="Values in EUR per kilowatt hour, weighted by metered volume. The first two "
               "columns vary how the tranches are weighted over the reference window of 21 "
               "to 4 months before delivery; the last two vary the window itself at equal "
               "weighting. The settlement price is regulated and is never varied. A year can "
               "carry an argument about the direction of the spread only where every "
               f"schedule agrees on it, which is the case in {words(robust.sum())} of the "
               f"{words(len(robust))}.")


def learning_curve() -> None:
    """Table A4: gap to the profile and gain per doubling with their ranges, and the data
    multiplier, per arm and model; only models with a curve in every held-out year.
    """
    # Only models with a curve in every held-out year.
    folds = len(config.YEARS)
    rows, gaps, names = [], set(), []
    for position, (arm, description) in enumerate(ARMS):
        summary = io.read_table(f"learning_curve_summary_s1_{arm}").sort_values("Model")
        summary = summary[summary["Folds"] == folds]
        if summary.empty:
            continue
        if rows:
            gaps.add(len(rows) - 1)
        rows.append({"Model": group_row(
            7, "Arm: " + arm.capitalize() + " (" + description + ")")})
        for _, r in summary.iterrows():
            multiplier = r["Median data multiplier, log10"]
            names.append(r["Model"])
            rows.append({
                "Model": r["Model"],
                "Folds": f"{int(r['Folds already at the baseline'])} of {int(r['Folds'])}",
                "Gap": number(r["Median gap to the baseline"]),
                "Gap range": span(r["Lowest gap to the baseline"],
                                  r["Highest gap to the baseline"]),
                "Gain": number(r["Median gain per doubling"]),
                "Gain range": span(r["Lowest gain per doubling"],
                                   r["Highest gain per doubling"]),
                "Multiplier": DASH if pd.isna(multiplier) else number(multiplier, 1)})

    head = [r" & Folds at or & \multicolumn{2}{c}{Gap} & \multicolumn{2}{c}{Gain per doubling} "
            "& Data multiplier " + ROW_END,
            r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
            r"Model & past the profile & Median & Range & Median & Range & ($\log_{10}$) "
            + ROW_END]
    write(pd.DataFrame(rows).fillna(""), "tableA4_learning_curve", "l c rcrc r",
          caption="Marginal return to training data at full sample size",
          label="tab:learning-curve", header=head, gap_after=gaps, column_gap=4,
          note="The gap and the gain are in sMAPE points; both are medians across the "
               f"{words(folds)} "
               "held-out years, with the lowest and the highest value over years and repeated "
               "samples beside them. The data multiplier extrapolates the gain measured over "
               "the last doubling to the remaining gap and is a heuristic. It is the median "
               "of the fold-wise "
               "multipliers and is deliberately not the multiplier computed from the "
               "columns beside it: a multiplier is a ratio, and the median of a set of ratios "
               "is not the ratio of their medians. It is formed only over the "
               "folds in which a gap remains and the last doubling still gained, so where "
               "most folds already match the standard load profile or no longer gain the "
               "figure rests on few of them; a dash means that there is none. Throughout it is an "
               "order of magnitude rather than a forecast, since it applies a locally "
               "fitted slope far outside the range that produced it. The curve is reported "
               f"for the models measured in all {words(folds)} folds, "
               f"{listing(sorted(set(names)))}.")


def regret_by_year() -> None:
    """Table A5: the allocation against a perfect forecast by year under each purchase
    schedule, and the sums without single years."""
    yearly = io.read_table("allocation_regret_by_schedule_and_year")
    sums = io.read_table("allocation_regret_without_years")
    contribution = yearly.pivot(index="Year", columns="Schedule",
                                values="Contribution [million EUR]")
    deviation = yearly.groupby("Year")["Allocation volume deviation [GWh]"].first()
    without = sums.pivot(index="Years left out", columns="Schedule",
                         values="Difference [million EUR]")

    def row(label, deviation, values) -> dict:
        return {"Year": label, "Deviation": deviation,
                **{key: number(values[key], 3, signed=True) for key, _ in SCHEDULE_COLUMNS}}

    rows = [row(str(year), number(deviation[year], 1, signed=True), contribution.loc[year])
            for year in contribution.index]
    rows.append(row("All years", number(deviation.sum(), 1, signed=True), without.loc["none"]))
    gaps = {len(rows) - 2, len(rows) - 1}
    kept = {str(year): deviation.drop(year).sum() for year in deviation.index}
    peak = " and ".join(map(str, procurement.PRICE_PEAK_YEARS))
    kept[peak] = deviation.drop(list(procurement.PRICE_PEAK_YEARS)).sum()
    rows += [row(f"Without {years}", number(value, 1, signed=True), without.loc[years])
             for years, value in kept.items()]

    head = [
        r" & Volume dev. & \multicolumn{2}{c}{Tranche scheme, window 21--4} & "
        r"\multicolumn{2}{c}{Window, equal tranches} " + ROW_END,
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
        "Year & (GWh) & " + " & ".join(label for _, label in SCHEDULE_COLUMNS)
        + " " + ROW_END,
    ]
    write(pd.DataFrame(rows), "tableA5_regret_by_year", "l r rrrr",
          caption="Cost of the allocation against a perfect forecast, by year and purchase "
                  "schedule",
          label="tab:regret-by-year", header=head, gap_after=gaps, column_gap=3,
          note="Costs in million EUR; a negative value means that the allocation cost less than "
               "a perfect forecast. The volume deviation is the allocated minus the metered "
               "volume and does not depend on the schedule. The lower rows leave single "
               "years, and both years of the price peak, out of the sum.")


def error_measures() -> None:
    """Table A6: every error measure for the profile, the simple forecasts and the eight
    models at stage 1 with the allocation."""
    summary = io.read_table("accuracy_summary_loyo")
    first = summary[(summary["Stage"] == 1) & (summary["Arm"] == "with")].set_index("Model")
    zero = summary[summary["Stage"] == 0].set_index("Model")

    def row(label: str, r: pd.Series) -> dict:
        return {"Forecast": label, "MAE": number(r["MAE"], 1),
                "Skill": number(r["SkillMAE"], 3, signed=True), "WAPE": number(r["WAPE"], 1),
                "sMAPE": number(r["sMAPE"]), "RMSE": number(r["RMSE"], 0),
                "RMSE skill": number(r["SkillRMSE"], 3, signed=True),
                "Volume": number(r["VolumeDeviation"], 1, signed=True)}

    rows = [row("Standard load profile", zero.loc["Baseline"])]
    rows += [row(name, zero.loc[name]) for name in benchmarks.NAMES]
    gaps = {0, len(rows) - 1}
    rows += [row(name, first.loc[name]) for name in MAIN_MODELS + APPENDIX_MODELS
             if name in first.index]
    head = [
        r" & \multicolumn{4}{c}{Absolute error} & \multicolumn{2}{c}{Squared error} "
        r"& Volume " + ROW_END,
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-7}",
        "Forecast & MAE & Skill & WAPE & sMAPE & RMSE & Skill & deviation " + ROW_END,
    ]
    write(pd.DataFrame(rows), "tableA6_error_measures", "l rrrr rr r",
          caption="Error measures of the profile, simple forecasts and the models",
          label="tab:error-measures", header=head, gap_after=gaps, column_gap=4,
          note="Models of stage 1 with the allocated quantity available. MAE and RMSE are in "
               "kilowatt hours, WAPE, sMAPE and the volume deviation in per cent. "
               "Values are the median "
               f"across the {words(len(config.YEARS))} held-out years, except the volume "
               "deviation, which compares the volumes of all years together. Quantities refer "
               "to the part of a settlement period in the year it ends in. WAPE is the sum of "
               "the absolute errors over the metered volume. Persistence repeats the metered "
               "quantity of the preceding period, once unchanged and once as a daily rate over "
               "the length of the current period; the recalibrated allocation is a straight "
               "line in the allocated quantity, fitted on the training years.")


def skill_by_year() -> None:
    """Table A7: the skill of the main models in each year, its mean with the interval across
    years, and the upper limit as a quantity."""
    skills = io.read_table("skill_intervals")
    across = io.read_table("skill_across_years")
    chosen = {"Variant": "main", "Scheme": "loyo"}
    skills, across = (t[(t[list(chosen)] == pd.Series(chosen)).all(axis=1)]
                      for t in (skills, across))
    rows, gaps = [], set()
    for arm, description in ARMS:
        if rows:
            gaps.add(len(rows) - 1)
        rows.append({"Model": group_row(
            11, "Arm: " + arm.capitalize() + " (" + description + ")")})
        for stage in (1, 2):
            for model in MAIN_MODELS:
                def of(table):
                    return table[(table["Arm"] == arm) & (table["Stage"] == stage)
                                 & (table["Model"] == model)]
                if of(across).empty:
                    continue
                yearly, mean = of(skills).set_index("Years")["SkillMAE"], of(across).iloc[0]
                rows.append({
                    "Model": model, "Stage": str(stage),
                    **{str(year): number(yearly[str(year)], 3, signed=True)
                       for year in config.YEARS},
                    "Mean": number(mean["Mean"], 3, signed=True),
                    "Interval": interval(mean["Low"], mean["High"]),
                    "Above": str(int(mean["Years above zero"])),
                    "Upper": number(mean["High [kWh per location and year]"], 1, signed=True)})
    single = skills[skills["Years"].isin(map(str, config.YEARS))
                    & skills["Model"].isin(MAIN_MODELS)]
    widest = (single["SkillMAE high"] - single["SkillMAE low"]).max() / 2
    head = [
        r" & & \multicolumn{5}{c}{MAE skill in the held-out year} "
        r"& \multicolumn{3}{c}{Across years} & Upper " + ROW_END,
        r"\cmidrule(lr){3-7} \cmidrule(lr){8-10}",
        "Model & Stage & " + " & ".join(map(str, config.YEARS))
        + r" & Mean & 95\% interval & Pos. & limit " + ROW_END,
    ]
    write(pd.DataFrame(rows).fillna(""), "tableA7_skill_by_year", "l c rrrrr rcc r",
          caption="Skill against the standard load profile by year, and its interval across years",
          label="tab:skill-by-year", header=head, gap_after=gaps, column_gap=2,
          note="The interval across years is a t interval with "
               f"{words(len(config.YEARS) - 1)} degrees of freedom around the mean of the "
               "yearly skills. Within a year, a paired bootstrap over market locations gives "
               f"95{PERCENT} intervals of at most {number(widest, 3)} to either side. Pos. is "
               "the number of years with a positive skill. The upper "
               "limit translates the upper end of the interval into the absolute error saved, in "
               "kilowatt hours "
               "per market location and year, for the part of a settlement period in the year "
               "it ends in.")


def chronological() -> None:
    """Table A8: the skill of the main models trained on earlier years only, beside the
    leave-one-year-out skill of the same years."""
    pairs = io.read_table("skill_differences")
    pairs = pairs[pairs["Scheme"] == "expanding"]
    across = io.read_table("skill_differences_across_years")
    across = across[across["Scheme"] == "expanding"]
    years = config.YEARS[1:]
    rows, gaps = [], set()
    for arm, description in ARMS:
        if rows:
            gaps.add(len(rows) - 1)
        rows.append({"Stage": group_row(
            9, "Arm: " + arm.capitalize() + " (" + description + ")")})
        for stage, model in product((1, 2), MAIN_MODELS):
            def of(table):
                return table[(table["Stage"] == stage) & (table["Arm"] == arm)
                             & (table["Model"] == model)]
            part = of(pairs).set_index("Years")
            if part.empty:
                continue
            mean = of(across).iloc[0]
            for label, column in [("earlier", "SkillMAE"), ("all other",
                                                            "SkillMAE compared with")]:
                values = part.loc[[str(year) for year in years], column]
                first = label == "earlier"
                rows.append({
                    "Stage": str(stage) if first and model == MAIN_MODELS[0] else "",
                    "Model": model if first else "", "Trained on": label,
                    **{str(year): number(values[str(year)], 3, signed=True) for year in years},
                    "Mean": number(values.mean(), 3, signed=True),
                    "Difference": (number(mean["Mean"], 3, signed=True)
                                   if first else "")})
    head = [
        r" & & Trained on & \multicolumn{" + str(len(years)) + "}{c}{MAE skill in the held-out "
        r"year} & & Mean " + ROW_END,
        r"\cmidrule(lr){4-" + str(3 + len(years)) + "}",
        "Stage & Model & years & " + " & ".join(map(str, years)) + " & Mean & difference "
        + ROW_END,
    ]
    write(pd.DataFrame(rows).fillna(""), "tableA8_chronological", "c l l rrrr r r",
          caption="Skill of models trained on earlier years only",
          label="tab:chronological", header=head, gap_after=gaps,
          note="For each held-out year the models are trained once on the earlier "
               "years only and once on all other years, as in the main results. For "
               f"{years[-1]} the two are the same fit, because all other years are earlier "
               "ones, and the mean difference leaves that year out. "
               f"For {years[0]} a single training year is available.")


# The smearing factor shown in the manuscript table; the result table holds both.
REPORTED_SMEARING = retransformation.SMEARED_OTHER


def returns_from_the_log() -> None:
    """Table A9: accuracy, volume and cost of every model under each return to kWh, and of the
    simple forecasts."""
    table = io.read_table("retransformation")
    accuracy = io.read_table("accuracy_summary_loyo")
    simple = io.read_table("economics_benchmarks")
    simple = simple[simple["Scheme"] == "loyo"].set_index("Scenario")
    metered = simple.loc["Ideal", "Volume Forecast [kWh]"]

    def row(label: str, r: pd.Series, deviation: float) -> dict:
        return {"Forecast": label, "sMAPE": number(r["sMAPE"]),
                "Skill": number(r["SkillMAE"], 3, signed=True),
                "GWh": number(r["Volume Deviation [kWh]"] / 1e6, 1, signed=True),
                "Per cent": number(deviation, 1, signed=True),
                "Total": number(r["Total Cost [EUR]"] / 1e6, 3),
                "Regret": number(r["Signed Regret [EUR]"] / 1e6, 3, signed=True),
                "Mis-proc.": number(r["Mis-procurement Cost [EUR]"] / 1e6, 3)}

    rows, gaps = [], set()
    for name, heading in [(retransformation.LOG, "Log target, as reported"),
                          (REPORTED_SMEARING, "Log target with smearing"),
                          (retransformation.RAW, "Target in kilowatt hours"),
                          (retransformation.ABSOLUTE, "Log target, fitted on the absolute error")]:
        part = table[(table["Return to kWh"] == name) & (table["Model"] != "Allocation")]
        if part.empty:
            continue
        rows.append({"Forecast": group_row(8, heading)})
        rows += [row(r["Model"], r, r["Volume Deviation [%]"]) for _, r in part.iterrows()]
        gaps.add(len(rows) - 1)

    rows.append({"Forecast": group_row(8, "Without a model")})
    measures = accuracy[accuracy["Stage"] == 0].set_index("Model")
    for name, label in [("Allocation", "Standard load profile"),
                        *((name, name) for name in benchmarks.NAMES)]:
        r = pd.concat([simple.loc[name],
                       measures.loc["Baseline" if name == "Allocation" else name]])
        rows.append(row(label, r, 100 * r["Volume Deviation [kWh]"] / metered))
    head = [
        r" & & & \multicolumn{2}{c}{Volume deviation} & \multicolumn{3}{c}{Costs (MEUR)} "
        + ROW_END,
        r"\cmidrule(lr){4-5} \cmidrule(lr){6-8}",
        r"Forecast & sMAPE & Skill & (GWh) & (\%) & Total & Regret & Mis-proc. " + ROW_END,
    ]
    write(pd.DataFrame(rows).fillna(""), "tableA9_retransformation", "l cr rr rrr",
          caption="Accuracy, volume and cost under different returns from the log scale",
          label="tab:retransformation", header=head, gap_after=gaps,
          note="Stage 1 with the allocated quantity available. sMAPE and skill are medians "
               "across the held-out years. Smearing multiplies the forecast by the mean of the "
               "exponentiated residuals, estimated for each held-out year on the residuals of "
               "the same model in the other held-out years. The models with a target in "
               "kilowatt hours and the model fitted on the absolute error have a "
               "hyperparameter search of their own. Regret is the difference in total cost to a "
               "perfect forecast.")


def degree_days() -> None:
    """Table A10: the main models at stage 1, with heating degree days added, and at stage 2."""
    skills = io.read_table("skill_intervals")
    across = io.read_table("skill_across_years")
    differences = io.read_table("skill_differences_across_years")
    pooled = f"{config.YEARS[0]} to {config.YEARS[-1]}"
    rows, gaps = [], set()
    for arm, description in ARMS:
        if rows:
            gaps.add(len(rows) - 1)
        rows.append({"Model": group_row(
            8, "Arm: " + arm.capitalize() + " (" + description + ")")})
        for model, (label, variant, stage) in product(MAIN_MODELS, [
                ("Stage 1", "main", 1), ("Stage 1 and degree days", "degree_days", 1),
                ("Stage 2", "main", 2)]):
            def of(table):
                return table[(table["Variant"] == variant) & (table["Scheme"] == "loyo")
                             & (table["Stage"] == stage) & (table["Arm"] == arm)
                             & (table["Model"] == model) & (table["Years"] == pooled)]
            if of(across).empty:
                continue
            within, mean, change = of(skills).iloc[0], of(across).iloc[0], of(differences)
            rows.append({
                "Model": model if (variant, stage) == ("main", 1) else "",
                "Predictors": label,
                "sMAPE": number(within["sMAPE difference"], 2, signed=True),
                "sMAPE interval": interval(within["sMAPE difference low"],
                                           within["sMAPE difference high"], 2),
                "Mean": number(mean["Mean"], 3, signed=True),
                "Interval": interval(mean["Low"], mean["High"]),
                "Above": str(int(mean["Years above zero"])),
                "Change": (number(change.iloc[0]["Mean"], 3, signed=True)
                           if len(change) else DASH)})
    head = [
        r" & & \multicolumn{2}{c}{sMAPE difference} & \multicolumn{3}{c}{MAE skill across years} "
        "& Change to " + ROW_END,
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-7}",
        r"Model & Predictors & Points & 95\% interval & Mean & 95\% interval & Pos. & stage 1 "
        + ROW_END,
    ]
    write(pd.DataFrame(rows).fillna(""), "tableA10_degree_days", "ll rc rcc r",
          caption="Heating degree days as an additional predictor",
          label="tab:degree-days", header=head, gap_after=gaps, column_gap=3,
          note="The degree days per day of the settlement period and their ratio to those of "
               "the preceding period are formed from the weather that occurred. It is not known "
               "when a forecast is made, so these rows are an optimistic test of the information. "
               "The sMAPE difference to the standard load profile pools all years, with a "
               "bootstrap interval over market locations; the interval of the skill is a t "
               "interval across the yearly values, and Pos. the number of years with a positive "
               "skill.")


def skill_by_group() -> None:
    """Table A11: the skill of the main models by size of the customer, by the covered part of
    the period and by load profile class."""
    description = io.read_table("strata_description")
    skill = io.read_table("strata_skill")
    columns = [("with", model) for model in MAIN_MODELS] + [
        ("benchmark", benchmarks.RECALIBRATED)]
    rows, gaps = [], set()
    for grouping, heading in [(strata.SIZE, "Allocated quantity of a whole year"),
                              (strata.COVERAGE, "Share of the period in the year it ends in"),
                              (strata.PROFILE, "Load profile class")]:
        if not (description["Grouping"] == grouping).any():
            continue        # without the clearing register there are no load profile classes
        if rows:
            gaps.add(len(rows) - 1)
        rows.append({"Group": group_row(4 + len(columns), heading)})
        for _, r in description[description["Grouping"] == grouping].iterrows():
            name = re.sub(r"\d{4,}", lambda found: number(int(found[0]), 0), r["Class"])
            row = {"Group": name[0].upper() + name[1:],
                   "Records": number(r["Records [%]"], 1),
                   "Volume": number(r["Metered volume [%]"], 1),
                   "sMAPE": number(r["sMAPE of the allocation"], 1)}
            for arm, model in columns:
                part = skill[(skill["Grouping"] == grouping) & (skill["Class"] == r["Class"])
                             & (skill["Arm"] == arm) & (skill["Model"] == model)]
                row[model] = ABSENT if part.empty else (
                    number(part.iloc[0]["SkillMAE"], 3, signed=True)
                    + f" ({int(part.iloc[0]['Years above zero'])})")
            rows.append(row)
    labels = [*MAIN_MODELS, "Recalibrated"]
    head = [
        r" & \multicolumn{2}{c}{Share (\%)} & Profile & \multicolumn{" + str(len(labels))
        + "}{c}{MAE skill (years with a positive skill)} " + ROW_END,
        r"\cmidrule(lr){2-3} \cmidrule(lr){5-" + str(4 + len(labels)) + "}",
        "Group & Records & Volume & sMAPE & " + " & ".join(labels) + " " + ROW_END,
    ]
    write(pd.DataFrame(rows).fillna(""), "tableA11_skill_by_group",
          "l rr r " + "r" * len(labels),
          caption="Skill by size of the customer, covered part of the settlement period and load "
                  "profile class",
          label="tab:skill-by-group", header=head, gap_after=gaps, column_gap=1,
          note="Stage 1 with the allocated quantity available, all "
               f"{words(len(config.YEARS))} held-out years together. Recalibrated is the "
               "recalibrated allocation. The size is the allocated quantity divided by the "
               "share of the household profile that falls in the period, so that it does not "
               "depend on the month of the reading. The quantities of a record cover its "
               "period from 1 January of the year it ends in. Periods that lie almost entirely "
               f"in that year are split at a length of {strata.WHOLE_YEAR_DAYS} days."
               + (" The load profile classes are those of Table~\\ref{tab:load-profile-classes}."
                  if (description["Grouping"] == strata.PROFILE).any() else ""))


def selection_weightings() -> None:
    """Table A12: how often a contextual predictor is kept under each weighting."""
    table = io.read_table("selection_weighting")
    criteria = len(weighting.CRITERIA)
    labels = {"mutual_information": "Mutual inf.", "permutation": "Permutation",
              "tree": "Split"}
    rows = []
    for _, r in table.iterrows():
        chosen = weighting.WEIGHTINGS[r["Weighting"]]
        rows.append({
            "Weighting": ("All three" if len(chosen) == criteria
                          else ", ".join(labels[name] for name in chosen)),
            "Kept": f"{int(r['External candidates kept'])} of {int(r['Occasions'])}",
            "Selections": f"{int(r['Selections with an external candidate'])} of "
                          f"{int(r['Selections'])}",
            "Median": number(r["Median features kept"], 0),
            "Range": f"{int(r['Fewest features kept'])} to {int(r['Most features kept'])}",
            "Same": f"{int(r['Same features as with all three'])} of {int(r['Selections'])}"})
    head = [
        r" & \multicolumn{2}{c}{Contextual predictors} & \multicolumn{2}{c}{Predictors kept} "
        "& Same set as " + ROW_END,
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        "Criteria & Kept & Selections & Median & Range & with all three " + ROW_END,
    ]
    write(pd.DataFrame(rows), "tableA12_selection_weighting", "l cc cc c",
          caption="Feature selection under other weightings of the importance criteria",
          label="tab:selection-weighting", header=head, gap_after={0, criteria}, column_gap=4,
          note="The criteria are mutual information, permutation importance and the split "
               "importance of a random forest, each named criterion with equal weight; all "
               "three together are the selection reported. "
               f"One selection per arm and held-out year, {int(table['Selections'].iloc[0])} "
               "in all, from the primary pool; the second column counts those that kept any "
               "contextual predictor. Ranking and number of predictors are determined "
               "again for each weighting on the training years of the fold.")


def load_profile_classes() -> None:
    """Table A13: the sample by load profile class, where the clearing register was there."""
    table = io.read_table("strata_description")
    table = table[table["Grouping"] == strata.PROFILE]
    if table.empty:
        print("  no load profile classes in strata_description, table A13 skipped")
        return
    rows = [{"Class": r["Class"], "Locations": number(r["Locations"], 0),
             "Share": number(r["Locations [%]"], 1), "Records": number(r["Records [%]"], 1),
             "Volume": number(r["Metered volume [%]"], 1),
             "Median": number(r["Median allocation of a whole year [kWh]"], 0)}
            for _, r in table.iterrows()]
    head = [
        r" & & \multicolumn{3}{c}{Share (\%)} & Median allocation " + ROW_END,
        r"\cmidrule(lr){3-5}",
        "Load profile class & Locations & Locations & Records & Volume "
        "& of a whole year (kWh) " + ROW_END,
    ]
    write(pd.DataFrame(rows), "tableA13_load_profile_classes", "l r rrr r",
          caption="Market locations by load profile class",
          label="tab:load-profile-classes", header=head,
          note="The classes are those of the network operator, numbered by size; their "
               "definitions are not published. The clearing register covers the last two "
               "study years, so locations that left before are not in it.")


def skill_over_seeds() -> None:
    """Table A14: the skill of the main models as reported and its range over the seeds, where
    they were fitted at several."""
    if not (config.TABLE_DIR / "accuracy_seed_spread_loyo.csv").exists():
        print("  no repeats at further seeds, table A14 skipped")
        return
    table = io.read_table("accuracy_seed_spread_loyo")
    table = table[table["Metric"] == "SkillMAE"]
    columns = [*map(str, config.YEARS), "Median", "Mean"]
    rows, gaps = [], set()
    for arm, description in ARMS:
        if rows:
            gaps.add(len(rows) - 1)
        rows.append({"Stage": group_row(
            3 + len(columns), "Arm: " + arm.capitalize() + " (" + description + ")")})
        for stage, model in product((1, 2), MAIN_MODELS):
            part = table[(table["Arm"] == arm) & (table["Stage"] == stage)
                         & (table["Model"] == model)].set_index("Fold")
            if part.empty:
                continue
            rows.append({"Stage": str(stage) if model == MAIN_MODELS[0] else "",
                         "Model": model, "Value": "reported",
                         **{c: number(part.loc[c, "Base seed"], 3, signed=True)
                            for c in columns}})
            rows.append({"Stage": "", "Model": "", "Value": "range",
                         **{c: number(part.loc[c, "Range"], 3) for c in columns}})
    head = [
        r" & & & \multicolumn{" + str(len(config.YEARS))
        + "}{c}{MAE skill in the held-out year} "
        r"& \multicolumn{2}{c}{Across years} " + ROW_END,
        r"\cmidrule(lr){4-" + str(3 + len(config.YEARS)) + "} "
        r"\cmidrule(lr){" + f"{4 + len(config.YEARS)}-{5 + len(config.YEARS)}" + "}",
        "Stage & Model & & " + " & ".join(columns) + " " + ROW_END,
    ]
    write(pd.DataFrame(rows).fillna(""), "tableA14_seeds", "c l l rrrrr rr",
          caption="Skill of the main models fitted at several seeds",
          label="tab:seeds", header=head, gap_after=gaps, column_gap=4,
          note="Reported is the fit of the main results. The range is the distance between the "
               f"lowest and the highest value over {words(table['Seeds'].max())} seeds. The seed "
               "draws the rows and predictors of each tree, the starting weights of the network "
               "and the market locations held out to stop the training. All seeds share the "
               "hyperparameters chosen at the first.")


def excluded_records() -> None:
    """Table A15: the analysed records beside those left out for want of a preceding period."""
    table = io.read_table("previous_period_comparison")
    table = table[table["Settlement year"] == "All years"].set_index("Preceding period")
    analysed, excluded = table.loc[True], table.loc[False]
    lines = [("Settlement records", "Records", 0, False),
             ("Market locations", "Locations", 0, False),
             ("Median metered quantity (kWh)", "Median metered quantity [kWh]", 0, False),
             ("Median days the quantity refers to", "Median days in the year", 0, False),
             ("Median metered quantity per day (kWh)",
              "Median metered quantity per day [kWh]", 2, False),
             ("Mean metered quantity per day (kWh)",
              "Mean metered quantity per day [kWh]", 2, False)]
    error = [("MAE (kWh)", "MAE of the allocation [kWh]", 1, False),
             ("WAPE (%)", "WAPE of the allocation [%]", 1, False),
             ("sMAPE (%)", "sMAPE of the allocation", 1, False),
             ("Volume deviation (%)", "Volume deviation of the allocation [%]", 1, True)]
    profile = [(f"{column.removesuffix(' [%]')} (%)", column, 1, False)
               for column in table.columns if re.fullmatch(r"Class \d+ \[%\]", column)]

    rows, gaps = [], set()
    for heading, block in [("Consumption", lines), ("Error of the standard load profile", error),
                           ("Load profile class", profile)]:
        if not block:
            continue
        if rows:
            gaps.add(len(rows) - 1)
        rows.append({"Characteristic": group_row(3, heading)})
        for label, column, digits, signed in block:
            rows.append({"Characteristic": label,
                         "Analysed": number(analysed[column], digits, signed=signed),
                         "Without": number(excluded[column], digits, signed=signed)})
    note = (f"Records settled in {config.YEARS[0]} to {config.YEARS[-1]} that pass every other "
            "filter. A market location can appear in both columns, first without and later "
            "with a preceding period. Quantities refer to the part of a period in the year it "
            "ends in.")
    if profile:
        column = "Records in the register [%]"
        note += (" The load profile classes are those of "
                 "Table~\\ref{tab:load-profile-classes}; their shares are of the records whose "
                 f"location is in the clearing register, {number(analysed[column], 1)} per cent "
                 f"of the analysed and {number(excluded[column], 1)} per cent of the other "
                 "records.")
    write(pd.DataFrame(rows).fillna(""), "tableA15_excluded_records", "l rr",
          caption="Analysed records and records without a preceding settlement period",
          label="tab:excluded-records", gap_after=gaps,
          header=["Characteristic & Analysed & No preceding period " + ROW_END], note=note)


def price_gap() -> None:
    """Table A16: how far the way the gap in the quotes is bridged moves the cost of the
    allocation against a perfect forecast. Only for a series with a gap."""
    if not quotes_have_a_gap():
        return
    bounds = io.read_table("price_gap_bounds")
    reach = io.read_table("price_gap_coverage_by_year").set_index("Settlement year")["Share [%]"]
    gap = io.read_table("price_gap_coverage").iloc[0]
    fills = {"Bridged linearly": "Linear", "At the last quote before the gap": "Last before",
             "At the first quote after the gap": "First after"}
    rows = [{"Year": str(r["Year"]), "Reach": number(reach[str(r["Year"])], 1),
             **{label: number(r[f"{fill} [million EUR]"], 3, signed=True)
                for fill, label in fills.items()}}
            for _, r in bounds.iterrows()]
    head = [
        r" & Records reaching & \multicolumn{3}{c}{Quotes in the gap} " + ROW_END,
        r"\cmidrule(lr){3-5}",
        r"Year & the gap (\%) & " + " & ".join(fills.values()) + " " + ROW_END,
    ]
    write(pd.DataFrame(rows), "tableA16_price_gap", "l r rrr",
          caption="Influence of the gap in the forward quotes on the cost of the allocation",
          label="tab:price-gap", header=head, rule_before_last=True,
          note="Cost of the allocation against a perfect forecast in million EUR under the "
               "reference purchase schedule; a negative value means that the allocation cost "
               f"less. The series has no quote between {day(gap['Last quote before the gap'])} "
               f"and {day(gap['First quote after the gap'])}. The main results bridge the days "
               "between by a straight line; the last two columns set all of them to the last "
               "quote before or to the first quote after the gap, the two ends of that line.")


def absolute_error() -> None:
    """Table A17: LGBM fitted on the squared and on the absolute error of the log target, by
    arm, and the range of the control over the seeds."""
    chosen = {"Scheme": "loyo", "Stage": 1, "Model": "LGBM"}
    skills, across, differences = (
        t[(t[list(chosen)] == pd.Series(chosen)).all(axis=1)] for t in map(io.read_table, (
            "skill_intervals", "skill_across_years", "skill_differences_across_years")))
    if "absolute_error" not in set(across["Variant"]):
        print("  no fits on the absolute error, table A17 skipped")
        return
    years = [str(year) for year in config.YEARS]
    spread = config.TABLE_DIR / "accuracy_seed_spread_loyo_absolute_error.csv"
    repeats = pd.read_csv(spread) if spread.exists() else None
    rows, gaps = [], set()
    for arm, description in ARMS:
        def of(table, variant):
            return table[(table["Arm"] == arm) & (table["Variant"] == variant)]
        yearly = of(skills, "absolute_error").set_index("Years")
        if not set(years) <= set(yearly.index):    # an arm without all its fits
            continue
        if rows:
            gaps.add(len(rows) - 1)
        rows.append({"Fitted on": group_row(
            5 + len(years), "Arm: " + arm.capitalize() + " (" + description + ")")})
        for label, variant in [("Squared error", "main"), ("Absolute error", "absolute_error")]:
            yearly = of(skills, variant).set_index("Years").loc[years]
            mean = of(across, variant).iloc[0]
            rows.append({"Fitted on": label,
                         **{y: number(yearly.loc[y, "SkillMAE"], 3, signed=True) for y in years},
                         "Mean": number(mean["Mean"], 3, signed=True),
                         "Interval": interval(mean["Low"], mean["High"]),
                         "MAE": str(int(mean["Years above zero"])),
                         "sMAPE": str(int((yearly["sMAPE difference"] < 0).sum()))})
        change = of(differences, "absolute_error").iloc[0]
        rows.append({"Fitted on": "Difference", "Mean": number(change["Mean"], 3, signed=True),
                     "Interval": interval(change["Low"], change["High"])})
        if repeats is not None:
            part = repeats[(repeats["Arm"] == arm)
                           & (repeats["Metric"] == "SkillMAE")].set_index("Fold")
            if len(part):
                rows.append({"Fitted on": "Range over seeds",
                             **{y: number(part.loc[y, "Range"], 3) for y in years},
                             "Mean": number(part.loc["Mean", "Range"], 3)})
    head = [
        r" & \multicolumn{" + str(len(years)) + "}{c}{MAE skill in the held-out year} "
        r"& \multicolumn{2}{c}{Across years} & \multicolumn{2}{c}{Years ahead} " + ROW_END,
        r"\cmidrule(lr){2-" + str(1 + len(years)) + "} "
        r"\cmidrule(lr){" + f"{2 + len(years)}-{3 + len(years)}" + "} "
        r"\cmidrule(lr){" + f"{4 + len(years)}-{5 + len(years)}" + "}",
        "Fitted on & " + " & ".join(years) + r" & Mean & 95\% interval & MAE & sMAPE " + ROW_END,
    ]
    seeds = "" if repeats is None else (
        " The range is the distance between the lowest and the highest value over "
        f"{words(repeats['Seeds'].max())} seeds, which share the hyperparameters chosen at the "
        "first.")
    write(pd.DataFrame(rows).fillna(""), "tableA17_absolute_error", "l rrrrr rc rr",
          caption="LGBM fitted on the squared and on the absolute error",
          label="tab:absolute-error", header=head, gap_after=gaps, column_gap=3,
          note="Stage 1. Both fits have the target on the logarithmic scale and a hyperparameter "
               "search of their own; the squared error is that of the main results. The interval "
               "is a t interval across the yearly values. Years ahead counts the held-out years "
               "in which the model has a lower error than the standard load profile." + seeds)


def main_accuracy_note() -> str:
    summary = io.read_table("accuracy_summary_loyo")
    profile = summary[summary["Model"] == "Baseline"].iloc[0]
    return (f"Values are the median across the {words(len(config.YEARS))} "
            "leave-one-year-out folds. Skill is "
            r"defined as $1 - (\text{MAE}_{\text{model}} / \text{MAE}_{\text{profile}})$, "
            "so a positive value indicates an improvement on the incumbent method. The "
            f"profile attains an sMAPE of {profile['sMAPE']:.2f} and a mean absolute error of "
            f"{profile['MAE']:.1f} kWh. Hyperparameters were searched separately within each "
            "fold on its training years, as was the encoding of categorical predictors.")


def appendix_accuracy_note() -> str:
    summary = io.read_table("accuracy_summary_loyo")
    core = summary[(summary["Stage"] == 1) & (summary["Arm"] == "with")].set_index("Model")
    smape = core["sMAPE"]
    rest = [m for m in APPENDIX_MODELS if m != "XGB"]
    trail = smape[rest] - smape[MAIN_MODELS].min()
    return ("Read as in the corresponding table of the main text. "
            f"{words(len(smape)).capitalize()} models compete in the arm that retains the "
            "allocated quantity. The second boosting implementation performs comparably to "
            f"the retained one, {smape['XGB']:.2f} against {smape['LGBM']:.2f} sMAPE, and was "
            "left out of the ablation arms as redundant with it rather than as inferior; the "
            f"remaining {words(len(rest))} trail the best retained model by "
            f"{trail.min():.1f} to {trail.max():.1f} sMAPE points. A dash marks a "
            "cell that was not evaluated.")


def write_all() -> None:
    preprocessing()
    sample_composition()
    predictors()
    accuracy(MAIN_MODELS, "table6_accuracy", "tab:accuracy",
             "Forecast accuracy by model, information stage and ablation arm",
             main_accuracy_note())
    cost_by_scenario()
    prices_by_year()
    accuracy(APPENDIX_MODELS, "tableA1_accuracy_appendix", "tab:accuracy-appendix",
             "Forecast accuracy of the models reported in the appendix",
             appendix_accuracy_note())
    selection_frequency()
    procurement_schedules()
    learning_curve()
    regret_by_year()
    error_measures()
    skill_by_year()
    chronological()
    returns_from_the_log()
    degree_days()
    skill_by_group()
    selection_weightings()
    load_profile_classes()
    skill_over_seeds()
    excluded_records()
    price_gap()
    absolute_error()
