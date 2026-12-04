"""Generate a clearly labelled SYNTHETIC weekly medicine-sales dataset.

Why synthetic?  Real pharmacy sales data is commercially sensitive and rarely
public.  We therefore simulate data whose *patterns* are realistic (seasonality,
flu outbreaks, promotions, growth of chronic-disease medicines, occasional
stockouts) so the whole pipeline can be built and tested end to end.
Every number produced here is invented. Nothing represents a real company.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def _seasonal_shape(season: str, week_of_year: np.ndarray) -> np.ndarray:
    """Return a log-scale seasonal effect for a medicine (0 = no effect)."""
    w = week_of_year
    if season == "fever":     # monsoon (Jul-Sep) and winter (Dec-Jan) fevers
        return 0.25 * np.exp(-((w - 33) / 5) ** 2) + 0.20 * np.exp(-(((w + 26) % 52 - 26) / 4) ** 2)
    if season == "winter":    # cough & cold peaks around week 1
        return 0.40 * np.exp(-(((w + 26) % 52 - 26) / 6) ** 2)
    if season == "allergy":   # spring pollen (Mar-Apr) + smaller post-monsoon bump
        return 0.35 * np.exp(-((w - 13) / 4) ** 2) + 0.15 * np.exp(-((w - 42) / 3) ** 2)
    if season == "summer":    # heat & diarrhoea season (Apr-Aug); heat handled separately too
        return 0.20 * np.exp(-((w - 26) / 7) ** 2)
    return np.zeros_like(w, dtype=float)


def generate_external_signals(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    """Shared weekly signals: temperature (deg C) and a 0-1 flu-activity index."""
    week = dates.isocalendar().week.to_numpy().astype(float)
    temperature = 25 + 9 * np.sin(2 * np.pi * (week - 10) / 52) + rng.normal(0, 1.5, len(dates))

    # Flu activity: seasonal peaks + random short outbreaks
    flu = 0.20 + 0.35 * np.exp(-((week - 33) / 5) ** 2) + 0.30 * np.exp(-(((week + 26) % 52 - 26) / 4) ** 2)
    outbreak = np.zeros(len(dates))
    for start in rng.choice(len(dates) - 6, size=4, replace=False):
        outbreak[start:start + 5] += np.array([0.1, 0.25, 0.35, 0.2, 0.1])
    flu = np.clip(flu + outbreak + rng.normal(0, 0.04, len(dates)), 0, 1)
    return pd.DataFrame({"date": dates, "temperature": temperature.round(1), "flu_index": flu.round(3)})


def generate_sales_data(seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Create the weekly sales table (one row per medicine per week)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(config.START_DATE, config.END_DATE, freq="W-MON")
    ext = generate_external_signals(dates, rng)
    week = dates.isocalendar().week.to_numpy().astype(float)
    years = (dates - dates[0]).days.to_numpy() / 365.25

    frames = []
    for med in config.MEDICINES:
        n = len(dates)
        promo = (rng.random(n) < 0.08).astype(int)
        # Price rises ~5% once a year (simple stepwise inflation) and is 10% lower in promo weeks
        price = med["price"] * (1.05 ** np.floor(years)) * np.where(promo == 1, 0.90, 1.0)

        log_mu = (
            np.log(med["base"])
            + med["trend"] * years
            + _seasonal_shape(med["season"], week)
            + med["flu"] * (ext["flu_index"].to_numpy() - 0.3) * 2
            + med["heat"] * (ext["temperature"].to_numpy() - 25) / 10
            + promo * rng.uniform(0.12, 0.25, n)
            - 0.3 * np.log(price / med["price"])      # mild price sensitivity
        )
        demand = rng.poisson(np.exp(log_mu) * rng.lognormal(0, 0.10, n))

        # Occasional historical stockouts: observed sales < true demand (censored)
        stockout = (rng.random(n) < 0.03).astype(int)
        sales = np.where(stockout == 1, np.floor(demand * rng.uniform(0.4, 0.8, n)), demand)

        frames.append(pd.DataFrame({
            "date": dates,
            "medicine": med["medicine"],
            "category": med["category"],
            "sales": sales.astype(int),
            "price": price.round(2),
            "promo": promo,
            "stockout_flag": stockout,
        }))

    df = pd.concat(frames, ignore_index=True).merge(ext, on="date", how="left")
    df["data_source"] = "SYNTHETIC"
    return df.sort_values(["medicine", "date"]).reset_index(drop=True)


def generate_inventory_snapshot(sales: pd.DataFrame, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Synthetic 'current stock' for each medicine at the last date in the data."""
    rng = np.random.default_rng(seed + 1)
    lead_lookup = {m["medicine"]: m["lead"] for m in config.MEDICINES}
    rows = []
    for med, g in sales.groupby("medicine"):
        recent = g.sort_values("date")["sales"].tail(8).mean()
        lead = lead_lookup.get(med, 2)
        cover_weeks = lead + 1 + rng.uniform(-1.0, 2.0)  # mix of well-stocked and tight items
        on_order = int(recent * rng.uniform(0, 1.5)) if rng.random() < 0.5 else 0
        rows.append({
            "medicine": med,
            "stock_on_hand": int(recent * cover_weeks),
            "on_order_qty": on_order,
            "on_order_eta_weeks": int(rng.integers(1, lead + 1)) if on_order else 0,
            "lead_time_weeks": lead,
            "unit_price": float(g["price"].iloc[-1]),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = generate_sales_data()
    print(data.head())
    print(data.shape, data["date"].min(), data["date"].max())
