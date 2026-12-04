"""Feature engineering: turn the sales table into model inputs.

Golden rule (prevents "data leakage"): every feature for week t may only use
information that would really be known *before* week t is forecast.
That is why lags, rolling means, flu and temperature are all shifted by >= 1 week.
Promotion and price are allowed for the same week because the business plans them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Human-friendly groups: used for explanations in the dashboard and interviews
FEATURE_GROUPS: dict[str, list[str]] = {
    "Recent sales (last 1-4 weeks)": ["lag_1", "lag_2", "lag_4", "roll_mean_4"],
    "Longer-term level (12-week avg)": ["roll_mean_12"],
    "Same season last year": ["lag_52", "ly_mean5", "ly_seasonal"],
    "Growth vs last year": ["yoy_growth"],
    "Time of year (season)": ["week_sin", "week_cos", "month"],
    "Flu activity (last week)": ["flu_lag1"],
    "Temperature (last week)": ["temp_lag1"],
    "Promotion this week": ["promo"],
    "Price vs usual": ["price_ratio"],
}
MEDICINE_GROUP = "Medicine identity"


def medicine_columns(medicines: list[str]) -> list[str]:
    return [f"med_{m}" for m in medicines]


def feature_columns(medicines: list[str]) -> list[str]:
    cols = [c for group in FEATURE_GROUPS.values() for c in group]
    return cols + medicine_columns(medicines)


def all_groups(medicines: list[str]) -> dict[str, list[str]]:
    groups = dict(FEATURE_GROUPS)
    groups[MEDICINE_GROUP] = medicine_columns(medicines)
    return groups


def build_features(df: pd.DataFrame, medicines: list[str]) -> pd.DataFrame:
    """Add model features. Works for history AND for future rows (sales = NaN)."""
    out = df.sort_values(["medicine", "date"]).reset_index(drop=True).copy()
    out["sales"] = out["sales"].astype(float)
    out["log_sales"] = np.log1p(out["sales"])

    g_log = out.groupby("medicine", sort=False)["log_sales"]
    for k in (1, 2, 4, 52):
        out[f"lag_{k}"] = g_log.shift(k)
    out["roll_mean_4"] = g_log.transform(lambda s: s.shift(1).rolling(4).mean())
    out["roll_mean_12"] = g_log.transform(lambda s: s.shift(1).rolling(12).mean())
    # Last year: smoothed same-season level (weeks 50-54 ago), its 12-week level,
    # last year's seasonal bump, and growth of this year's level vs last year's.
    out["ly_mean5"] = g_log.transform(lambda s: sum(s.shift(k) for k in range(50, 55)) / 5)
    ly_level12 = g_log.transform(lambda s: s.shift(52).rolling(12).mean())
    out["ly_seasonal"] = out["ly_mean5"] - ly_level12
    out["yoy_growth"] = out["roll_mean_12"] - ly_level12

    # Raw-unit versions, used only by the simple baselines
    g_raw = out.groupby("medicine", sort=False)["sales"]
    out["sales_lag1"] = g_raw.shift(1)
    out["sales_lag52"] = g_raw.shift(52)
    out["sales_roll4"] = g_raw.transform(lambda s: s.shift(1).rolling(4).mean())

    week = out["date"].dt.isocalendar().week.astype(int)
    out["week_sin"] = np.sin(2 * np.pi * week / 52.18)
    out["week_cos"] = np.cos(2 * np.pi * week / 52.18)
    out["month"] = out["date"].dt.month

    out["flu_lag1"] = out.groupby("medicine", sort=False)["flu_index"].shift(1)
    out["temp_lag1"] = out.groupby("medicine", sort=False)["temperature"].shift(1)
    out["price_ratio"] = out["price"] / out.groupby("medicine", sort=False)["price"].transform("median")
    out["promo"] = out["promo"].astype(int)

    for m, col in zip(medicines, medicine_columns(medicines)):
        out[col] = (out["medicine"] == m).astype(int)
    return out
