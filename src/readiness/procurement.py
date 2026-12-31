"""How much of the economic result rests on the modelled purchase schedule.

Total cost depends on the forecast only through (V_pred - V_act) * (p_proc - p_set), so the
spread p_proc - p_set is the marginal cost of forecast volume. The settlement price is
regulated; the procurement price depends on a purchase schedule that is not in the data.
Here the schedule is varied: the spread per year, whether its sign holds under every
schedule, what the allocation saved against a perfect forecast under each and without
single years, how many records draw on the interruption of the forward quotes, and how far
the way it is bridged can move the result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, periods, prices

PRICE_PEAK_YEARS = (2022, 2023)


def study_records(cleaned: pd.DataFrame) -> pd.DataFrame:
    """The records of the study period with the settlement price and the start of the
    delivery of each."""
    df = cleaned[cleaned["EndYear"].isin(config.YEARS)][
        ["Start Date", "End Date", "EndYear", config.METERED, config.ALLOCATED]].copy()
    df["Settlement"] = prices.settlement_price(df["End Date"])
    df["Delivery Start"] = periods.effective_start(df["Start Date"], df["End Date"])
    return df.reset_index(drop=True)


def procurement_by_schedule(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """The procurement price of each record under every schedule, quotes bridged."""
    quotes = prices.monthly_quotes(fill="interpolate")
    second_year = prices.second_year_quotes()
    return {name: prices.procurement_price(df["Delivery Start"], quotes,
                                           second_year=second_year, **schedule)
            for name, schedule in prices.SCHEDULES.items()}


def sensitivity(df: pd.DataFrame, procurement: dict[str, np.ndarray]) -> pd.DataFrame:
    """Prices and their spread per schedule and settlement year, weighted by metered volume."""
    volume = df[config.METERED].to_numpy(float)
    settle = df["Settlement"].to_numpy()
    rows = []
    for name, forward in procurement.items():
        spread = forward - settle
        for year, index in df.groupby("EndYear").groups.items():
            position = df.index.get_indexer(index)
            weight = volume[position] / volume[position].sum()
            average = float(np.nansum(spread[position] * weight))
            rows.append({
                "Schedule": name,
                "Year": int(year),
                "Procurement price [EUR/kWh]": float(np.nansum(forward[position] * weight)),
                "Settlement price [EUR/kWh]": float(np.nansum(settle[position] * weight)),
                "Marginal cost of forecast volume [EUR/kWh]": average,
                "Sign": "positive" if average > 0 else "negative",
                "Records with a positive spread [%]": float(
                    100 * np.nanmean(spread[position] > 0)),
            })
    return pd.DataFrame(rows)


def cost_derivative_by_year(table: pd.DataFrame) -> pd.DataFrame:
    """The rows of the reference schedule."""
    reference = table[table["Schedule"] == prices.REFERENCE_SCHEDULE].set_index("Year")
    return reference[["Procurement price [EUR/kWh]", "Settlement price [EUR/kWh]",
                      "Marginal cost of forecast volume [EUR/kWh]", "Sign"]].reset_index()


def sign_robustness(table: pd.DataFrame) -> pd.DataFrame:
    """Per year, whether every schedule gives the spread the same sign."""
    reference = table[table["Schedule"] == prices.REFERENCE_SCHEDULE].set_index("Year")
    agreement = table.pivot(index="Year", columns="Schedule", values="Sign")
    return pd.DataFrame({
        "Year": agreement.index,
        "Sign under the reference schedule":
            reference["Sign"].reindex(agreement.index).to_numpy(),
        "Same sign under every schedule":
            agreement.apply(lambda row: row.nunique() == 1, axis=1).to_numpy(),
        "Schedules tested": agreement.shape[1],
    })


def allocation_regret(df: pd.DataFrame, procurement: dict[str, np.ndarray]
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Allocation against a perfect forecast, (A - V) * (p_proc - p_set) summed, per
    schedule and per schedule and year. Negative: the allocation cost less."""
    metered = df[config.METERED].to_numpy(float)
    error = df[config.ALLOCATED].to_numpy(float) - metered
    settle = df["Settlement"].to_numpy(float)
    year = df["EndYear"].to_numpy()

    totals, yearly = [], []
    for name, forward in procurement.items():
        spread = forward - settle
        delta = error * spread
        total = float(np.nansum(delta))
        totals.append({"Schedule": name,
                       "Difference [EUR]": total,
                       "Difference [million EUR]": total / 1e6,
                       "Sign": "negative" if total < 0 else "positive",
                       "Records priced": int(np.isfinite(spread).sum())})
        for value in sorted(set(year)):
            inside = year == value
            yearly.append({
                "Schedule": name, "Year": int(value),
                "Allocation volume deviation [GWh]": float(error[inside].sum()) / 1e6,
                "Contribution [million EUR]": float(np.nansum(delta[inside])) / 1e6,
                "Marginal cost of forecast volume [EUR/kWh]": float(
                    np.nansum(spread[inside] * metered[inside]) / metered[inside].sum()),
            })
    return pd.DataFrame(totals), pd.DataFrame(yearly)


def regret_without_years(by_year: pd.DataFrame) -> pd.DataFrame:
    """The difference between the allocation and a perfect forecast summed over the study
    years, per schedule: all years, each year left out, and the years of the price peak left
    out."""
    rows = []
    for name, part in by_year.groupby("Schedule", sort=False):
        contribution = part.set_index("Year")["Contribution [million EUR]"]
        for left_out in [(), *((year,) for year in contribution.index), PRICE_PEAK_YEARS]:
            rows.append({
                "Schedule": name,
                "Years left out": " and ".join(map(str, left_out)) or "none",
                "Difference [million EUR]": float(contribution.drop(list(left_out)).sum()),
            })
    return pd.DataFrame(rows)


def _month_label(month: int) -> str:
    return f"{month // 12}-{month % 12 + 1:02d}"


def quote_gap() -> tuple[list[int], pd.Timestamp, pd.Timestamp] | None:
    """The months without a quote (one contiguous run is expected), and the quotes on
    either side of them; None if every month has one."""
    quoted = prices.monthly_quotes(fill="none")
    span = range(int(quoted.index.min()), int(quoted.index.max()) + 1)
    gap = [m for m in span if m not in quoted.index]
    if not gap:
        return None
    if gap != list(range(gap[0], gap[-1] + 1)):
        raise SystemExit(f"the missing months are not contiguous: "
                         f"{[_month_label(m) for m in gap]}")
    daily = prices.daily_quotes(fill="none")
    first_day = pd.Timestamp(year=gap[0] // 12, month=gap[0] % 12 + 1, day=1)
    last_day = pd.Timestamp(year=gap[-1] // 12, month=gap[-1] % 12 + 1,
                            day=1) + pd.offsets.MonthEnd(0)
    return gap, daily.index[daily.index < first_day][-1], daily.index[daily.index > last_day][0]


def window_length(df: pd.DataFrame) -> pd.DataFrame:
    """Records by the number of monthly quotes in the reference purchase window: one more
    where the delivery starts on the first of a month."""
    first, last = prices.window_bounds(df["Delivery Start"])
    count = pd.Series(last - first + 1).value_counts().sort_index()
    return pd.DataFrame({"Monthly quotes in the window": count.index,
                         "Records": count.to_numpy(),
                         "Share [%]": 100 * count.to_numpy() / len(df)})


def gap_coverage(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Records whose reference purchase window reaches the months without a quote, in
    total and per settlement year."""
    gap, before, after = quote_gap()
    first, last = prices.window_bounds(df["Delivery Start"])
    reaches = (first <= gap[-1]) & (last >= gap[0])

    total, affected = len(df), int(reaches.sum())
    summary = pd.DataFrame([{
        "Records": total,
        "Records whose window reaches the gap": affected,
        "Share [%]": round(100 * affected / total, 4),
        "Gap start": _month_label(gap[0]),
        "Gap end": _month_label(gap[-1]),
        "Last quote before the gap": before.date().isoformat(),
        "First quote after the gap": after.date().isoformat(),
    }])

    year = df["EndYear"].to_numpy()
    rows = []
    for value in sorted(set(year)):
        inside = year == value
        hit = int((reaches & inside).sum())
        rows.append({"Settlement year": int(value), "Records": int(inside.sum()),
                     "Records whose window reaches the gap": hit,
                     "Share [%]": round(100 * hit / int(inside.sum()), 4)})
    rows.append({"Settlement year": "All years", "Records": total,
                 "Records whose window reaches the gap": affected,
                 "Share [%]": round(100 * affected / total, 4)})
    return summary, pd.DataFrame(rows)


def gap_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """The contribution of each year under the reference schedule, with the bridged days as
    they are and with all of them at the last quote before or the first quote after the
    interruption, the two ends of the straight line that bridges it."""
    quoted = prices.daily_quotes(fill="none")
    bridged = prices.daily_quotes(fill="interpolate")
    days = bridged.index.difference(quoted.index)
    ends = {"Bridged linearly": bridged[days],
            "At the last quote before the gap": quoted[quoted.index < days[0]].iloc[-1],
            "At the first quote after the gap": quoted[quoted.index > days[-1]].iloc[0]}

    error = df[config.ALLOCATED].to_numpy(float) - df[config.METERED].to_numpy(float)
    table = {}
    for label, value in ends.items():
        daily = bridged.copy()
        daily[days] = value
        forward = prices.procurement_price(
            df["Delivery Start"], prices.monthly_means(daily),
            second_year=prices.second_year_quotes(),
            **prices.SCHEDULES[prices.REFERENCE_SCHEDULE])
        cost = pd.Series(error * (forward - df["Settlement"].to_numpy(float)))
        table[f"{label} [million EUR]"] = cost.groupby(df["EndYear"].to_numpy()).sum() / 1e6
    out = pd.DataFrame(table).rename_axis("Year")
    out.loc["All years"] = out.sum()
    return out.reset_index()
