"""Read the daily prices of the baseload future for delivery in the year after next.

The charts show, for each trading day, the EEX baseload futures for several delivery years as
vector graphics: Agora Energiewende (trading years 2017 to 2019) and BDEW (2021). In each the
first line is the future for the next year, whose prices are known from the reports of the
Federal Network Agency (`data/front_year_base_quotes.csv`, see `read_futures_charts.py`). It
sets the vertical scale by a straight line, and how closely it is met is printed as the check.
The second line, read on that scale, is the future for the year after next. No chart was found
for trading year 2020.

The files are fetched by hand into one folder (see data/README.md). Needs `pdftocairo`.
Writes data/second_year_base_quotes.csv.

Usage:  python tools/read_second_year_charts.py FOLDER
"""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
FRONT_YEAR = DATA / "front_year_base_quotes.csv"
OUTPUT = DATA / "second_year_base_quotes.csv"
DATA_LINE = 200    # points from which a path is a line of daily prices

# Per year of trading: file, page of the PDF, first and last day of the first line. The days
# are those with the smallest deviation from the known prices.
CHARTS = {
    2017: ("Agora_Jahresauswertung-2017.pdf", 36, "2017-01-02", "2017-12-29"),
    2018: ("125_Agora-JAW-2018_WEB.pdf", 40, "2018-01-02", "2018-12-21"),
    2019: ("A-EW_Die-Energiewende-im-Stromsektor-2019_Foliensatz-2.pdf", 47,
           "2019-01-02", "2019-12-27"),
    2021: ("220727_BDEW-Strompreisanalyse_Juli_2022.pdf", 49, "2021-01-04", "2021-12-29"),
}


def chart_lines(pdf: Path, page: int) -> list[np.ndarray]:
    """The lines of daily prices in the order drawn, in page coordinates, height upwards."""
    with tempfile.TemporaryDirectory() as folder:
        svg = Path(folder) / "page.svg"
        subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), str(pdf),
                        str(svg)], check=True, stderr=subprocess.DEVNULL)
        text = svg.read_text(encoding="utf-8")
    lines = []
    for path in re.findall(r"<path[^>]*?>", text):
        points = re.findall(r"(-?[\d.]+) (-?[\d.]+)", re.search(r' d="([^"]*)"', path).group(1))
        if len(points) < DATA_LINE or 'stroke="rgb' not in path:
            continue
        a, b, c, d, e, f = (float(v) for v in re.split(
            r"[ ,]+", re.search(r"matrix\(([^)]*)\)", path).group(1)))
        x, y = np.array(points, dtype=float).T
        lines.append(np.column_stack([a * x + c * y + e, -(b * x + d * y + f)]))
    return lines


def known_prices() -> pd.Series:
    df = pd.read_csv(FRONT_YEAR, sep=";", thousands=".", decimal=",",
                     dtype={"Datum": str})
    return pd.Series(df["Schluss"].to_numpy(float),
                     index=pd.to_datetime(df["Datum"], dayfirst=True)).sort_index()


def read_chart(folder: Path, year: int, known: pd.Series) -> tuple[pd.Series, dict]:
    """The price for the year after next per weekday, and the check on the next year."""
    file, page, first, last = CHARTS[year]
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    known = known[first:last]
    offset = (known.index - first).days.to_numpy()
    front, second = chart_lines(folder / file, page)[:2]
    left, width = front[0, 0], front[-1, 0] - front[0, 0]
    height = [np.interp(offset, (line[:, 0] - left) / width * (last - first).days, line[:, 1])
              for line in (front, second)]

    slope, intercept = np.polyfit(height[0], known, 1, w=1 / known)
    deviation = 100 * ((slope * height[0] + intercept) / known - 1)
    price = pd.Series(slope * height[1] + intercept, index=known.index)
    monthly = deviation.groupby(deviation.index.month).mean().abs().max()
    return price, {"Year": year, "Days": len(known),
                   "Median deviation, next year [%]": deviation.abs().median(),
                   "Largest monthly deviation [%]": monthly,
                   "Mean, next year": known.mean(), "Mean, year after next": price.mean()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder

    prices, checks = zip(*(read_chart(folder, year, known_prices()) for year in CHARTS))
    series = pd.concat(prices)
    lines = ["Datum;Schluss"] + [f"{day:%d.%m.%Y};" + f"{value:.2f}".replace(".", ",")
                                 for day, value in series.iloc[::-1].items()]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(pd.DataFrame(checks).round(2).to_string(index=False))
    print(f"\n{len(series)} days written to {OUTPUT}")


if __name__ == "__main__":
    main()
