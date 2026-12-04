"""Explainability without extra libraries.

1. Global: grouped permutation importance - shuffle one group of features and
   measure how much worse the forecast gets. Bigger damage = more important.
2. Local: "what if this factor were typical?" - replace one feature group with
   this medicine's usual values and see how the forecast changes.
   This is a simple sensitivity analysis, NOT SHAP; contributions do not add up exactly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from features import MEDICINE_GROUP
from model import metrics, predict_units


def grouped_permutation_importance(model, X: pd.DataFrame, y_units, groups: dict[str, list[str]],
                                   n_repeats: int = 5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_mae = metrics(y_units, predict_units(model, X))["MAE"]
    rows = []
    for name, cols in groups.items():
        scores = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(X))
            Xp = X.copy()
            Xp[cols] = X[cols].to_numpy()[perm]
            scores.append(metrics(y_units, predict_units(model, Xp))["MAE"])
        rows.append({"feature_group": name, "mae_increase": float(np.mean(scores) - base_mae)})
    out = pd.DataFrame(rows).sort_values("mae_increase", ascending=False).reset_index(drop=True)
    out["share_%"] = 100 * out["mae_increase"].clip(lower=0) / max(out["mae_increase"].clip(lower=0).sum(), 1e-9)
    out.attrs["base_mae"] = base_mae
    return out


def reference_row(train_feats: pd.DataFrame, medicine: str, feature_cols: list[str]) -> pd.Series:
    """'Typical week' for one medicine = its average feature values (no promotion)."""
    ref = train_feats.loc[train_feats["medicine"] == medicine, feature_cols].mean()
    ref["promo"] = 0
    return ref


def local_explanation(model, x_row: pd.DataFrame, ref: pd.Series, groups: dict[str, list[str]]):
    full = float(predict_units(model, x_row)[0])
    rows = []
    typical_x = x_row.copy()
    for name, cols in groups.items():
        if name == MEDICINE_GROUP:
            continue
        x2 = x_row.copy()
        x2[cols] = ref[cols].to_numpy()
        typical_x[cols] = ref[cols].to_numpy()
        rows.append({"feature_group": name, "effect_units": full - float(predict_units(model, x2)[0])})
    typical = float(predict_units(model, typical_x)[0])
    df = pd.DataFrame(rows).sort_values("effect_units", key=np.abs, ascending=False).reset_index(drop=True)
    return df, full, typical


def explanation_text(contrib: pd.DataFrame, full: float, typical: float, medicine: str, top_n: int = 3) -> list[str]:
    diff = full - typical
    direction = "higher" if diff >= 0 else "lower"
    lines = [f"Next week's forecast for **{medicine}** is **{full:,.0f} units**, about "
             f"**{abs(diff):,.0f} units {direction}** than a typical week for this medicine ({typical:,.0f})."]
    for _, r in contrib.head(top_n).iterrows():
        if abs(r["effect_units"]) < 0.5:
            continue
        verb = "pushes it up" if r["effect_units"] > 0 else "pulls it down"
        lines.append(f"- **{r['feature_group']}** {verb} by ~{abs(r['effect_units']):,.0f} units.")
    lines.append("_Method: each factor is reset to its typical value one at a time; "
                 "effects are approximate and need not add up exactly._")
    return lines
