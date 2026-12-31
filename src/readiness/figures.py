"""The four figures of the manuscript, drawn at the size the journal prints them.

Every figure is built from the result tables (the price figure from the cleaned records and
the prices); the look comes from `style`. Legends sit below the plotting area; no figure has
a title of its own.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import io, stages, style

ARMS = ("with", "without", "strict")
ARM_LABELS = {"with": "With", "without": "Without", "strict": "Strict"}
CURVE_MODELS = ("LGBM", "RF")
BASELINE_NAME = "Standard load profile"
LABEL_SPACING = 1.3
STRUCTURAL = (*stages.MANDATORY_NUMERIC, *stages.MANDATORY_CATEGORICAL)

# Printed height per figure, in millimetres. The width is always the full page.
HEIGHT_MM = {
    "fig2_learning_curve": 75.0,
    "fig3_prices": 72.0,
    "fig4_accuracy_against_cost": 125.0,
    "figA1_selection_size": 100.0,
}

# Colour of the chosen size in figure A1; it marks a decision, not a model.
HIGHLIGHT = style.SERIES["LGBM"]["color"]


# Figure 2: the learning curve

def learning_curves():
    """Figure 2: sMAPE minus the standard load profile's sMAPE of the same held-out year,
    against the training locations, one panel per arm. Line: median over the held-out years;
    band: their range.
    """
    fig, axes = plt.subplots(
        1, 3,
        figsize=(style.WIDTH_2COL, HEIGHT_MM["fig2_learning_curve"] * style.MM_TO_INCH),
        sharey=True, sharex=True)

    for ax, arm in zip(axes, ARMS):
        curve = io.read_table(f"learning_curve_s1_{arm}")
        baseline = io.read_table(f"learning_curve_baseline_s1_{arm}").set_index("fold")["sMAPE"]
        curve["delta"] = curve["sMAPE_median"] - curve["fold"].map(baseline)

        # The standard load profile.
        ax.axhline(0.0, color=style.REFERENCE_COLOR,
                   linestyle=style.SERIES["Baseline"]["linestyle"],
                   linewidth=style.LW_REFERENCE, zorder=1)

        for name in CURVE_MODELS:
            part = curve[curve["model"] == name]
            if part.empty:
                continue
            grouped = part.groupby("fraction")
            locations = grouped["locations"].median()
            look = style.series_style(name)
            ax.fill_between(locations, grouped["delta"].min(), grouped["delta"].max(),
                            color=look["color"], alpha=0.13, linewidth=0, zorder=2)
            ax.plot(locations, grouped["delta"].median(), label=name,
                    markersize=style.MARKER_SIZE, zorder=3, **look)

        ax.set_xscale("log")
        # The arm of the panel, above it.
        ax.text(0.5, 1.02, ARM_LABELS[arm], transform=ax.transAxes, ha="center",
                va="bottom", fontsize=style.FONT_ANNOTATION, style="italic",
                color=style.ANNOTATION_COLOR)

    axes[0].set_ylabel("ΔsMAPE relative to SLP")
    # One label for the three panels that share the axis.
    axes[1].set_xlabel("Market locations in training")

    for letter, ax in zip("abc", axes):
        style.panel_label(ax, letter)
    style.legend_below(fig, *axes[0].get_legend_handles_labels(), ncol=2)
    return fig


# Figure 3: the two prices

def prices_figure(monthly: pd.DataFrame):
    """Figure 3: procurement and settlement price per settlement month, weighted by metered
    volume (`prices.monthly_by_settlement`), with the region between them tinted by the sign
    of the spread.
    """
    fig, ax = style.figure(HEIGHT_MM["fig3_prices"], width="2col")

    above = monthly["procurement"] > monthly["settlement"]
    ax.fill_between(monthly["month"], monthly["settlement"], monthly["procurement"],
                    where=above, interpolate=True, color=style.FILL_ABOVE,
                    linewidth=0, zorder=1)
    ax.fill_between(monthly["month"], monthly["settlement"], monthly["procurement"],
                    where=~above, interpolate=True, color=style.FILL_BELOW,
                    linewidth=0, zorder=1)

    settlement_look = style.series_style("Baseline")
    procurement_look = style.series_style("RF")
    ax.plot(monthly["month"], monthly["settlement"], markersize=0, zorder=3,
            **settlement_look)
    ax.plot(monthly["month"], monthly["procurement"], markersize=0, zorder=3,
            **procurement_look)

    ax.set_ylabel("Price (EUR/kWh)")

    keys = [
        Line2D([], [], color=procurement_look["color"],
               linestyle=procurement_look["linestyle"], linewidth=style.LW_SERIES,
               label="Procurement price"),
        Line2D([], [], color=settlement_look["color"],
               linestyle=settlement_look["linestyle"], linewidth=style.LW_SERIES,
               label="Settlement price"),
        Patch(facecolor=style.FILL_ABOVE, edgecolor="none",
              label=r"$p_{\mathrm{proc}} > p_{\mathrm{set}}$"),
        Patch(facecolor=style.FILL_BELOW, edgecolor="none",
              label=r"$p_{\mathrm{proc}} < p_{\mathrm{set}}$"),
    ]
    style.legend_below(fig, keys, [k.get_label() for k in keys], ncol=4)
    return fig


# Figure 4: accuracy against cost

# Offset of each label from its point (dx, dy in points, alignment, leader line), per panel.
NUDGE = {
    "cost": {
        "RF": (0.0, -11.0, "center", False),
        "kNN": (-5.0, -2.0, "right", False),
        "DNN": (-5.0, -2.0, "right", False),
        "DT": (5.0, -2.0, "left", False),
        "XGB": (-9.0, 13.0, "right", True),
        "LGBM": (9.0, 13.0, "left", True),
        "SVR": (5.0, 1.0, "left", False),
        "LR": (5.0, 0.0, "left", False),
        "Allocation": (-6.0, -1.5, "right", False),
    },
    "misprocurement": {
        "LGBM": (4.0, -8.0, "left", False),
        "XGB": (4.0, 2.0, "left", False),
        "RF": (4.0, 1.0, "left", False),
        "kNN": (5.0, -5.0, "left", False),
        "DNN": (5.0, -1.0, "left", False),
        "SVR": (-5.0, -2.0, "right", False),
        "DT": (-4.0, 1.0, "right", False),
        "Allocation": (5.0, -1.5, "left", False),
    },
}


def _scatter(ax, frame, x, y, xlabel, ylabel):
    """Draw the scenarios, each named beside its point (no legend)."""
    offsets = NUDGE[x]
    for _, row in frame.iterrows():
        special = row["Scenario"] == "Allocation"
        colour = style.REFERENCE_COLOR if special else style.ANNOTATION_COLOR
        ax.scatter(row[x], row[y], s=26 if special else 16, color=colour,
                   marker="s" if special else "o", zorder=3, linewidths=0)
        dx, dy, ha, leader = offsets.get(row["Scenario"], (3.4, 2.4, "left", False))
        ax.annotate(BASELINE_NAME if special else row["Scenario"], xy=(row[x], row[y]),
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=style.FONT_ANNOTATION, ha=ha,
                    fontweight="bold" if special else "normal", color=colour,
                    arrowprops=(dict(arrowstyle="-", linewidth=style.LW_MIN,
                                     color=colour) if leader else None))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def accuracy_against_cost():
    """Figure 4: (a) forecast volume against total cost, (b) sMAPE against mis-procurement,
    per scenario of stage 1 with the allocation.
    """
    data = io.read_table("economics_concordance_loyo_s1_with")
    data = data[data["Scenario"] != "Ideal"].copy()
    ideal = io.read_table("economics_loyo_s1_with").set_index("Scenario").loc["Ideal"]

    data["volume"] = data["Forecast volume [kWh]"] / 1e9
    data["cost"] = data["Total cost [EUR]"] / 1e6
    data["misprocurement"] = data["Mis-procurement cost [EUR]"] / 1e6

    # The perfect forecast procures the metered volume.
    perfect_volume = float(ideal["Volume Forecast [kWh]"]) / 1e9
    perfect_cost = float(ideal["Total Cost [EUR]"]) / 1e6

    fig, axes = plt.subplots(
        2, 1,
        figsize=(style.WIDTH_2COL,
                 HEIGHT_MM["fig4_accuracy_against_cost"] * style.MM_TO_INCH))

    # Cost on the horizontal axis in both panels.
    _scatter(axes[0], data, "cost", "volume",
             "Modeled cost (million EUR)", "Forecast volume (TWh)")
    axes[0].axvline(perfect_cost, color=style.SERIES["Ideal"]["color"],
                    linestyle=style.SERIES["Ideal"]["linestyle"],
                    linewidth=style.LW_REFERENCE, zorder=1)
    axes[0].plot([perfect_cost], [perfect_volume], marker="D",
                 markersize=style.MARKER_SIZE + 1.8, markerfacecolor="none",
                 markeredgecolor=style.REFERENCE_COLOR,
                 markeredgewidth=style.MARKER_EDGE, linestyle="none", zorder=4)
    axes[0].annotate("Perfect forecast", xy=(perfect_cost, perfect_volume),
                     xytext=(7, 7), textcoords="offset points", ha="left", va="bottom",
                     fontsize=style.FONT_ANNOTATION, color=style.REFERENCE_COLOR,
                     arrowprops=dict(arrowstyle="-", linewidth=style.LW_MIN,
                                     color=style.REFERENCE_COLOR))
    axes[0].margins(x=0.08, y=0.16)

    # Scenarios above 35 sMAPE are left out of panel (b), and named in it.
    _scatter(axes[1], data[data["sMAPE"] <= 35], "misprocurement", "sMAPE",
             "Mis-procurement exp. (million EUR)", "sMAPE")
    axes[1].margins(x=0.10, y=0.16)
    omitted = list(data.loc[data["sMAPE"] > 35, "Scenario"])
    if omitted:
        names = " and ".join(filter(None, [", ".join(omitted[:-1]), omitted[-1]]))
        axes[1].text(0.985, 0.04, f"{names} omitted", transform=axes[1].transAxes,
                     ha="right", va="bottom", fontsize=style.FONT_ANNOTATION,
                     color=style.ANNOTATION_COLOR)

    for letter, ax in zip("ab", axes):
        style.panel_label(ax, letter)
    return fig


# Figure A1: where the selection stops

# Horizontal offset of each fold's marker, so that markers at the same size stay visible.
JITTER = {2019: -0.16, 2020: -0.08, 2021: 0.0, 2022: 0.08, 2023: 0.16}


def _fold_curves(top, bottom, grouped: pd.DataFrame, ranking: pd.DataFrame,
                 chosen: pd.Series) -> dict:
    """Each held-out year's curve on both halves of the broken axis, and its last value."""
    ends = {}
    for fold, part in grouped.groupby("Outer fold"):
        part = part.sort_values("Features added")
        order = (ranking[ranking["Fold"] == fold]
                 .sort_values("Consensus", ascending=False).reset_index(drop=True))
        first_contextual = int(order.index[~order["Internal"]][0]) + 1

        internal = part[part["Features added"] <= first_contextual - 1]
        rest = part[part["Features added"] >= first_contextual - 1]
        size = int(chosen[fold])
        value = part.loc[part["Features added"] == size, "sMAPE"].iloc[0]

        # Drawn on both halves of the broken axis; each half clips to its own limits.
        for ax in (top, bottom):
            ax.plot(internal["Features added"], internal["sMAPE"],
                    linewidth=style.LW_SERIES, marker="o", markersize=2.6,
                    color=style.ANNOTATION_COLOR, zorder=3)
            ax.plot(rest["Features added"], rest["sMAPE"],
                    linewidth=style.LW_BAND_EDGE, marker="o", markersize=2.2,
                    color=style.ANNOTATION_COLOR, alpha=0.38, zorder=2)
            ax.plot([size + JITTER[int(fold)]], [value], marker="s", markersize=4.6,
                    markerfacecolor="none", markeredgecolor=HIGHLIGHT,
                    markeredgewidth=style.MARKER_EDGE, linestyle="none", zorder=4)

        ends[int(fold)] = part["sMAPE"].iloc[-1]
    return ends


def _spread(values: list[float], gap: float) -> list[float]:
    """Positions for descending values, at least `gap` apart and as close to them as
    possible: values that are too close form a block that is centred on them."""
    blocks: list[list[float]] = []    # sum of the values shifted by their rank, and count
    for rank, value in enumerate(values):
        blocks.append([value + rank * gap, 1])
        while len(blocks) > 1 and (blocks[-1][0] / blocks[-1][1]
                                   > blocks[-2][0] / blocks[-2][1]):
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    centres = [total / count for total, count in blocks for _ in range(count)]
    return [centre - rank * gap for rank, centre in enumerate(centres)]


def _year_labels(bottom, ends: dict, widest: int) -> None:
    """Year labels at the right end, at least LABEL_SPACING apart, each joined to the last
    point of its curve."""
    folds = sorted(ends, key=lambda fold: -ends[fold])
    for fold, height in zip(folds, _spread([ends[fold] for fold in folds], LABEL_SPACING)):
        bottom.plot([widest + 0.08, widest + 0.32], [ends[fold], height],
                    linewidth=style.LW_MIN, color=style.ANNOTATION_COLOR, zorder=1)
        bottom.annotate(str(fold), xy=(widest + 0.32, height), xytext=(2.0, 0),
                        textcoords="offset points", fontsize=style.FONT_ANNOTATION,
                        va="center", color=style.ANNOTATION_COLOR)


def _break_marks(top, bottom) -> None:
    """The break: no facing spines, and diagonal ticks on the left spine."""
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    marks = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=6, linestyle="none",
                 color=style.ANNOTATION_COLOR, mec=style.ANNOTATION_COLOR,
                 mew=style.LW_SPINE, clip_on=False)
    top.plot([0], [0], transform=top.transAxes, **marks)
    bottom.plot([0], [1], transform=bottom.transAxes, **marks)


def _selection_keys() -> list:
    return [
        Line2D([], [], marker="s", markersize=4.6, linestyle="none",
               markerfacecolor="none", markeredgecolor=HIGHLIGHT,
               markeredgewidth=style.MARKER_EDGE, label="Chosen size"),
        Line2D([], [], linewidth=style.LW_SERIES, color=style.ANNOTATION_COLOR,
               label="Internal only"),
        Line2D([], [], linewidth=style.LW_BAND_EDGE, color=style.ANNOTATION_COLOR,
               alpha=0.38, label="Contextual added"),
    ]


def selection_size():
    """Figure A1: inner validation sMAPE against the ranked features added, per held-out year,
    arm "strict"; solid while the features added are internal, faint after the first
    external one; the chosen size marked. The vertical axis is broken: with no feature added
    every fold sits far above the rest.
    """
    sizes = io.read_table("importance_selection_size_no_annual")
    sizes = sizes[sizes["Arm"] == "strict"]
    grouped = (sizes.groupby(["Outer fold", "Features added"])["sMAPE"]
               .median().reset_index())
    widest = int(grouped["Features added"].max())

    ranking = io.read_table("importance_ranking_by_fold_no_annual")
    ranking = ranking[(ranking["Arm"] == "strict")
                      & (~ranking["Feature"].isin(STRUCTURAL))]
    chosen = (io.read_table("importance_selection_by_fold_no_annual")
              .query("Arm == 'strict'").set_index("Fold")["Features kept"] - len(STRUCTURAL))

    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, height_ratios=[1, 5],
        figsize=(style.WIDTH_2COL,
                 HEIGHT_MM["figA1_selection_size"] * style.MM_TO_INCH))
    fig.get_layout_engine().set(hspace=0.03, h_pad=0.01)

    ends = _fold_curves(top, bottom, grouped, ranking, chosen)
    _year_labels(bottom, ends, widest)

    # Limits from the values, so that no point falls into the break or below the axis.
    empty = grouped["Features added"] == 0
    start, rest = grouped.loc[empty, "sMAPE"], grouped.loc[~empty, "sMAPE"]
    low, high = int(np.floor(start.min() - 0.2)), int(np.ceil(start.max() + 0.2))
    top.set_ylim(low, high)
    top.set_yticks(range(low, high + 1))
    bottom.set_ylim(np.floor(rest.min() - 0.5), max(54, np.ceil(rest.max() + 0.5)))

    _break_marks(top, bottom)

    keys = _selection_keys()
    style.legend_below(fig, keys, [k.get_label() for k in keys], ncol=3)

    bottom.set_xlabel("Additional ranked features retained")
    fig.supylabel("Inner validation sMAPE", fontsize=style.FONT_AXIS_LABEL)
    bottom.set_xlim(-0.5, widest + 1.2)
    bottom.set_xticks(range(0, widest + 1, 2))
    return fig


def measure(fig) -> tuple[float, float]:
    """Smallest type size and thinnest visible line anywhere in a figure."""
    fonts, lines = [], []
    for ax in fig.axes:
        for text in ax.texts + [ax.xaxis.label, ax.yaxis.label]:
            if text.get_text():
                fonts.append(text.get_fontsize())
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            if label.get_text():
                fonts.append(label.get_fontsize())
        for line in ax.lines:
            if line.get_linestyle() != "none" and line.get_linewidth() > 0:
                lines.append(line.get_linewidth())
        lines.append(ax.spines["left"].get_linewidth())
    for legend in fig.legends:
        for text in legend.get_texts():
            fonts.append(text.get_fontsize())
    for text in fig.texts:
        if text.get_text():
            fonts.append(text.get_fontsize())
    return min(fonts), min(lines)


def write_all(monthly: pd.DataFrame) -> list[tuple[str, dict, float, float]]:
    """Draw and write every figure; per figure its name, the check of the written files,
    and the smallest type and thinnest line in it. `monthly` is
    `prices.monthly_by_settlement`."""
    style.apply()
    return [
        write_figure(learning_curves(), "fig2_learning_curve"),
        write_figure(prices_figure(monthly), "fig3_prices"),
        write_figure(accuracy_against_cost(), "fig4_accuracy_against_cost"),
        write_figure(selection_size(), "figA1_selection_size"),
    ]


def write_figure(fig, name: str) -> tuple[str, dict, float, float]:
    """Write one figure and close it; its name, the check of the files, the smallest type
    and the thinnest line."""
    font, line = measure(fig)
    pdf, png = style.save(fig, name)
    plt.close(fig)
    return name, style.validate(pdf, png, style.WIDTH_2COL_MM), font, line
