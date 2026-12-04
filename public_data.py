"""OPTIONAL loader for a public dataset: Kaggle "Pharma sales data".

Source: https://www.kaggle.com/datasets/milanzdravkovic/pharma-sales-data
Download `salesweekly.csv` and save it next to app.py as `salesweekly.csv`.

It contains weekly sales of 8 drug groups (ATC codes) from one pharmacy,
2014-2019.  It has no price, promotion, flu or temperature columns, so we fill
neutral constants.  The model then learns only from sales history + season.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ATC_NAMES = {
    "M01AB": "M01AB Anti-inflammatory (acetic acid derivs.)",
    "M01AE": "M01AE Anti-inflammatory (propionic acid derivs.)",
    "N02BA": "N02BA Analgesic (salicylic acid derivs.)",
    "N02BE": "N02BE Analgesic (pyrazolones/anilides)",
    "N05B": "N05B Anxiolytics",
    "N05C": "N05C Hypnotics & sedatives",
    "R03": "R03 Obstructive airway disease drugs",
    "R06": "R06 Antihistamines (systemic)",
}

DEFAULT_PATH = Path(__file__).resolve().parent / "salesweekly.csv"


def public_data_available(path: Path | None = None) -> bool:
    return Path(path or DEFAULT_PATH).exists()


def load_kaggle_pharma_weekly(path: Path | None = None) -> pd.DataFrame:
    """Convert the wide Kaggle file into PharmaLens' long format."""
    raw = pd.read_csv(path or DEFAULT_PATH)
    date_col = "datum" if "datum" in raw.columns else raw.columns[0]
    raw["date"] = pd.to_datetime(raw[date_col], format="mixed", dayfirst=False)
    codes = [c for c in raw.columns if c in ATC_NAMES]
    if not codes:
        raise ValueError("No ATC code columns (e.g. M01AB, N02BE) found in file.")

    long = raw.melt(id_vars="date", value_vars=codes, var_name="code", value_name="sales")
    long["sales"] = pd.to_numeric(long["sales"], errors="coerce").fillna(0).clip(lower=0).round().astype(int)
    # Align to week-start Mondays so lags line up exactly
    long["date"] = long["date"].dt.to_period("W-SUN").dt.start_time
    long = long.groupby(["date", "code"], as_index=False)["sales"].sum()

    long["medicine"] = long["code"].map(ATC_NAMES)
    long["category"] = long["code"].str[:3]
    long["price"] = 1.0
    long["promo"] = 0
    long["stockout_flag"] = 0
    long["temperature"] = 0.0
    long["flu_index"] = 0.0
    long["data_source"] = "PUBLIC (Kaggle pharma sales)"
    # Drop a possibly incomplete final week
    last = long["date"].max()
    long = long[long["date"] < last] if long["date"].nunique() > 60 else long
    cols = ["date", "medicine", "category", "sales", "price", "promo", "stockout_flag",
            "temperature", "flu_index", "data_source"]
    return long[cols].sort_values(["medicine", "date"]).reset_index(drop=True)


def make_inventory_for(sales: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Public data has no stock levels, so create clearly synthetic ones."""
    rng = np.random.default_rng(seed)
    rows = []
    for med, g in sales.groupby("medicine"):
        recent = max(g.sort_values("date")["sales"].tail(8).mean(), 1)
        rows.append({
            "medicine": med,
            "stock_on_hand": int(recent * rng.uniform(0.8, 5.0)),
            "on_order_qty": 0,
            "on_order_eta_weeks": 0,
            "lead_time_weeks": int(rng.integers(1, 4)),
            "unit_price": 1.0,
        })
    return pd.DataFrame(rows)
