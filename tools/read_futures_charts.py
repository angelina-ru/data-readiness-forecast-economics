"""Read the daily prices of the front-year baseload future from the charts of the Federal
Network Agency's monitoring reports.

The reports (Monitoringbericht 2018 to 2024) plot the daily EEX prices of the baseload and
the peakload future for delivery in the following year as vector graphics. The two lines are
taken from the PDF, the horizontal axis is set by the first and the last trading day drawn,
and the vertical axis by a straight line through the values printed in the report: the labels
in the chart, the annual means and, for 2022, the maxima given in the text.

The reports are fetched by hand from https://data.bundesnetzagentur.de (see data/README.md)
into one folder. Needs `pdftocairo` (poppler). Writes data/front_year_base_quotes.csv and
prints how closely the calibrated lines meet the printed values.

Usage:  python tools/read_futures_charts.py FOLDER
"""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "front_year_base_quotes.csv"
BASE, PEAK = "rgb(23.", "rgb(53."    # line colours, up to rounding
SAME_LINE = 20                       # points from which a path is data and not a legend entry

# Per year of trading: file, page of the PDF, first and last day drawn, and the printed
# values in EUR/MWh as (line, statistic, value).
CHARTS = {
    2017: ("monitoringbericht2018.pdf", 242, "2017-01-02", "2017-12-29", [
        ("base", "first", 30.08), ("base", "last", 37.72), ("base", "mean", 32.38),
        ("peak", "first", 38.30), ("peak", "last", 46.85), ("peak", "mean", 40.51)]),
    2018: ("monitoringbericht_energie2019.pdf", 260, "2018-01-02", "2018-12-27", [
        ("base", "first", 36.84), ("base", "last", 54.44), ("base", "mean", 43.84),
        ("peak", "first", 46.25), ("peak", "last", 66.26), ("peak", "mean", 53.95)]),
    2019: ("monitoringbericht_energie2020.pdf", 246, "2019-01-02", "2019-12-27", [
        ("base", "first", 50.74), ("base", "last", 41.33), ("base", "mean", 47.82),
        ("peak", "first", 62.98), ("peak", "last", 49.95), ("peak", "mean", 57.67)]),
    2020: ("monitoringbericht_energie2021.pdf", 257, "2020-01-02", "2020-12-29", [
        ("base", "first", 43.85), ("base", "last", 48.15), ("base", "mean", 40.17),
        ("peak", "first", 53.02), ("peak", "last", 57.54), ("peak", "mean", 49.04)]),
    2021: ("monitoringberichtenergie2022.pdf", 271, "2021-01-04", "2021-12-27", [
        ("base", "mean", 88.42), ("peak", "first", 61.00), ("peak", "mean", 107.23)]),
    2022: ("monitoringberichtenergie2023.pdf", 160, "2022-01-03", "2022-12-23", [
        ("base", "first", 121.63), ("base", "last", 244.85), ("base", "max", 985.0),
        ("base", "mean", 298.86), ("peak", "max", 1295.0), ("peak", "mean", 400.17)]),
    2023: ("MonitoringberichtEnergie2024.pdf", 167, "2023-01-02", "2023-12-27", [
        ("base", "last", 95.72), ("base", "mean", 137.51),
        ("peak", "first", 282.90), ("peak", "mean", 164.77)]),
}
STATISTICS = {"first": lambda v: v[0], "last": lambda v: v[-1], "max": np.max, "mean": np.mean}


def chart_lines(pdf: Path, page: int) -> dict[str, np.ndarray]:
    """The points of the two price lines in page coordinates, height counted upwards."""
    with tempfile.TemporaryDirectory() as folder:
        svg = Path(folder) / "page.svg"
        subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), str(pdf),
                        str(svg)], check=True)
        text = svg.read_text(encoding="utf-8")
    parts: dict[str, list[np.ndarray]] = {"base": [], "peak": []}
    for path in re.findall(r"<path[^>]*?>", text):
        colour = re.search(r'stroke="([^"]*)"', path)
        points = re.findall(r"(-?[\d.]+) (-?[\d.]+)", re.search(r' d="([^"]*)"', path).group(1))
        if colour is None or len(points) < SAME_LINE:
            continue
        name = {BASE: "base", PEAK: "peak"}.get(colour.group(1)[:7])
        if name is None:
            continue
        a, b, c, d, e, f = (float(v) for v in re.split(
            r"[ ,]+", re.search(r"matrix\(([^)]*)\)", path).group(1)))
        x, y = np.array(points, dtype=float).T
        parts[name].append(np.column_stack([a * x + c * y + e, -(b * x + d * y + f)]))
    return {name: np.concatenate(sorted(part, key=lambda p: p[0, 0]))
            for name, part in parts.items()}


def read_chart(folder: Path, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both prices per weekday, and the printed values beside the ones read."""
    file, page, first, last, printed = CHARTS[year]
    days = pd.bdate_range(first, last)
    offset = (days - days[0]).days.to_numpy()
    height = {}
    for name, line in chart_lines(folder / file, page).items():
        position = (line[:, 0] - line[0, 0]) / (line[-1, 0] - line[0, 0]) * offset[-1]
        height[name] = np.interp(offset, position, line[:, 1])

    read = np.array([STATISTICS[what](height[name]) for name, what, _ in printed])
    value = np.array([v for _, _, v in printed])
    slope, intercept = np.polyfit(read, value, 1, w=1 / value)
    fitted = slope * read + intercept
    check = pd.DataFrame({"Year": year, "Line": [p[0] for p in printed],
                          "Value": [p[1] for p in printed], "Printed": value,
                          "Read": fitted, "Deviation [%]": 100 * (fitted / value - 1)})
    return pd.DataFrame({k: slope * v + intercept for k, v in height.items()}, index=days), check


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder

    prices, checks = zip(*(read_chart(folder, year) for year in CHARTS))
    base = pd.concat(prices)["base"]
    lines = ["Datum;Schluss"] + [f"{day:%d.%m.%Y};{value:.2f}".replace(".", ",")
                                 .replace(",", ".", 2)
                                 for day, value in base.iloc[::-1].items()]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(pd.concat(checks).round(2).to_string(index=False))
    print(f"\n{len(base)} days written to {OUTPUT}")


if __name__ == "__main__":
    main()
