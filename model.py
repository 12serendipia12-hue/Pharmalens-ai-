"""Model training, evaluation and recursive forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from features import build_features


# ----------------------------------------------------------------- models
def model_candidates(seed: int = config.RANDOM_SEED) -> dict:
    """Three ML models of increasing flexibility. All predict log(1 + sales)."""
    return {
        "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=seed),
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, min_samples_leaf=10, random_state=seed),
    }


def predict_units(model, X: pd.DataFrame) -> np.ndarray:
    """Model works in log space; convert back to units and never go below zero."""
    return np.clip(np.expm1(model.predict(X)), 0, None)


# ----------------------------------------------------------------- metrics
def metrics(actual, pred) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = pred - actual
    total = max(np.abs(actual).sum(), 1e-9)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "WAPE %": float(100 * np.abs(err).sum() / total),
        "Bias %": float(100 * err.sum() / total),
    }


# ----------------------------------------------------------------- splitting
def split_dates(df: pd.DataFrame):
    """Time-based split. Returns (cross-validation fold start dates, test start date).

    Folds are consecutive 13-week blocks covering the year before the test set.
    For each fold the model trains ONLY on weeks before that fold (no peeking).
    """
    dates = np.sort(df["date"].unique())
    test_start = pd.Timestamp(dates[-config.TEST_WEEKS])
    folds = [pd.Timestamp(dates[-(config.TEST_WEEKS + config.VALIDATION_WEEKS * k)])
             for k in range(config.CV_FOLDS, 0, -1)]
    return folds, test_start


def trainable_rows(feat: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Rows usable for training/evaluation.

    We drop weeks with a known stockout: sales were capped by empty shelves, so
    they understate true demand and would teach the model to under-forecast.
    """
    ok = feat[feature_cols].notna().all(axis=1) & feat["sales"].notna() & (feat["stockout_flag"] == 0)
    return feat[ok]


# ----------------------------------------------------------------- evaluation
BASELINES = {
    "Baseline: last week (naive)": "sales_lag1",
    "Baseline: same week last year": "sales_lag52",
    "Baseline: 4-week moving average": "sales_roll4",
}


def evaluate_models(feat: pd.DataFrame, feature_cols: list[str], seed: int = config.RANDOM_SEED) -> dict:
    """Rolling cross-validation picks the model; the untouched test set reports final scores."""
    rows = trainable_rows(feat, feature_cols)
    folds, test_start = split_dates(feat)
    bounds = list(zip(folds, folds[1:] + [test_start]))
    cv_rows = rows[(rows["date"] >= folds[0]) & (rows["date"] < test_start)]
    train_val = rows[rows["date"] < test_start]
    test = rows[rows["date"] >= test_start]

    table, oof, fitted = [], {}, {}
    for name in model_candidates(seed):
        actual, pred = [], []
        for fs, fe in bounds:
            tr = rows[rows["date"] < fs]
            va = rows[(rows["date"] >= fs) & (rows["date"] < fe)]
            m = model_candidates(seed)[name].fit(tr[feature_cols], tr["log_sales"])
            actual.append(va["sales"].to_numpy())
            pred.append(predict_units(m, va[feature_cols]))
        oof[name] = (np.concatenate(actual), np.concatenate(pred))
        v = metrics(*oof[name])
        fitted[name] = model_candidates(seed)[name].fit(train_val[feature_cols], train_val["log_sales"])
        t = metrics(test["sales"], predict_units(fitted[name], test[feature_cols]))
        table.append({"Model": name, "Type": "ML model", **{f"CV {k}": v[k] for k in v},
                      **{f"Test {k}": t[k] for k in t}})
    for name, col in BASELINES.items():
        v = metrics(cv_rows["sales"], cv_rows[col])
        t = metrics(test["sales"], test[col])
        table.append({"Model": name, "Type": "Baseline", **{f"CV {k}": v[k] for k in v},
                      **{f"Test {k}": t[k] for k in t}})
    table = pd.DataFrame(table)

    # Model choice: candidates are listed simplest-first. Pick the simplest model whose
    # CV error is within 2% (relative) of the best - a standard guard against
    # choosing a complex model on a lucky, tiny difference.
    ml = table[table["Type"] == "ML model"].reset_index(drop=True)
    best_score = ml["CV WAPE %"].min()
    best = ml[ml["CV WAPE %"] <= best_score * 1.02].iloc[0]["Model"]

    # Out-of-fold errors (log scale) of the chosen model describe forecast uncertainty
    a, p = oof[best]
    residuals = np.log1p(a) - np.log1p(p)

    best_tv = fitted[best]
    test_pred = predict_units(best_tv, test[feature_cols])
    q_lo, q_hi = np.quantile(residuals, [0.10, 0.90])
    test_out = test[["date", "medicine", "sales"]].rename(columns={"sales": "actual"}).copy()
    test_out["predicted"] = test_pred
    test_out["lower_80"] = np.clip(np.expm1(np.log1p(test_pred) + q_lo), 0, None)
    test_out["upper_80"] = np.expm1(np.log1p(test_pred) + q_hi)
    test_out["seasonal_naive"] = test["sales_lag52"].to_numpy()
    coverage = float(((test_out["actual"] >= test_out["lower_80"]) &
                      (test_out["actual"] <= test_out["upper_80"])).mean())

    per_med = (test_out.groupby("medicine")
               .apply(lambda g: pd.Series({
                   "Model WAPE %": metrics(g["actual"], g["predicted"])["WAPE %"],
                   "Same-week-last-year WAPE %": metrics(g["actual"], g["seasonal_naive"])["WAPE %"],
                   "Avg weekly sales": g["actual"].mean()}), include_groups=False)
               .reset_index())

    return {
        "table": table, "best_model_name": best, "best_model_train_val": best_tv,
        "residuals": residuals, "test_predictions": test_out, "interval_coverage": coverage,
        "per_medicine": per_med, "cv_start": folds[0], "test_start": test_start,
        "n_train_first_fold": int((rows["date"] < folds[0]).sum()), "n_cv": len(cv_rows),
        "n_test": len(test),
    }


# ----------------------------------------------------------------- forecasting
def future_exogenous(hist_med: pd.DataFrame, future_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Assumptions for future weeks that we cannot know yet.

    Flu & temperature: copy the same week from last year (seasonal guess).
    Price: last known price.  Promotion: none planned.
    """
    by_date = hist_med.set_index("date")
    last = hist_med.iloc[-1]
    rows = []
    for d in future_dates:
        ref = d - pd.Timedelta(weeks=52)
        src = by_date.loc[ref] if ref in by_date.index else last
        rows.append({"date": d, "medicine": last["medicine"], "category": last["category"],
                     "sales": np.nan, "price": float(last["price"]), "promo": 0, "stockout_flag": 0,
                     "temperature": float(src["temperature"]), "flu_index": float(src["flu_index"])})
    return pd.DataFrame(rows)


def recursive_forecast(model, history: pd.DataFrame, medicines: list[str], feature_cols: list[str],
                       horizon: int, future_rows: pd.DataFrame | None = None):
    """Forecast week by week; each prediction becomes the 'last week' for the next step.

    Re-uses build_features() so training and forecasting compute features the
    same way (avoids train/serve mismatch).
    """
    preds, x_rows = [], []
    for med in medicines:
        hist = history[history["medicine"] == med].sort_values("date")
        if hist.empty:
            continue
        hist = hist.assign(sales=hist["sales"].astype(float))
        last_date = hist["date"].max()
        dates = pd.date_range(last_date + pd.Timedelta(weeks=1), periods=horizon, freq="7D")
        if future_rows is not None:
            fut = future_rows[future_rows["medicine"] == med].sort_values("date").head(horizon).copy()
            exo = future_exogenous(hist, pd.DatetimeIndex(fut["date"]))
            fut[["temperature", "flu_index"]] = exo[["temperature", "flu_index"]].to_numpy()
            fut["sales"] = np.nan
        else:
            fut = future_exogenous(hist, dates)
        frame = hist.copy()
        for i in range(len(fut)):
            frame = pd.concat([frame, fut.iloc[[i]]], ignore_index=True)
            feats = build_features(frame, medicines)
            x = feats.iloc[[-1]][feature_cols]
            p = float(predict_units(model, x)[0])
            frame.loc[frame.index[-1], "sales"] = p
            preds.append({"date": fut.iloc[i]["date"], "medicine": med, "step": i + 1, "forecast": p})
            x_rows.append(x.assign(medicine=med, step=i + 1))
    return pd.DataFrame(preds), pd.concat(x_rows, ignore_index=True)


def add_intervals(forecast: pd.DataFrame, residuals: np.ndarray, level: float = 0.80) -> pd.DataFrame:
    a = (1 - level) / 2
    q_lo, q_hi = np.quantile(residuals, [a, 1 - a])
    out = forecast.copy()
    out["lower_80"] = np.clip(np.expm1(np.log1p(out["forecast"]) + q_lo), 0, None)
    out["upper_80"] = np.expm1(np.log1p(out["forecast"]) + q_hi)
    return out


def multistep_backtest(data: pd.DataFrame, model, medicines, feature_cols, test_start,
                       horizon: int = 4, step: int = 4) -> pd.DataFrame:
    """Realistic check: from several past dates, forecast the next 4 weeks
    without seeing them, then compare 4-week totals with what really happened."""
    dates = np.sort(data["date"].unique())
    origins = [pd.Timestamp(d) for d in dates if pd.Timestamp(d) >= test_start]
    origins = origins[::step]
    origins = [o for o in origins if (dates >= np.datetime64(o)).sum() >= horizon]
    out = []
    for origin in origins:
        hist = data[data["date"] < origin]
        fut = data[(data["date"] >= origin)].groupby("medicine").head(horizon)
        fc, _ = recursive_forecast(model, hist, medicines, feature_cols, horizon, future_rows=fut)
        actual = fut.groupby("medicine")["sales"].sum()
        last_year = data[(data["date"] >= origin - pd.Timedelta(weeks=52)) &
                         (data["date"] < origin - pd.Timedelta(weeks=52 - horizon))].groupby("medicine")["sales"].sum()
        last_week = hist.sort_values("date").groupby("medicine")["sales"].last() * horizon
        model_total = fc.groupby("medicine")["forecast"].sum()
        for med in actual.index:
            out.append({"origin": origin, "medicine": med, "actual_4wk": actual[med],
                        "model_4wk": model_total.get(med, np.nan),
                        "same_weeks_last_year_4wk": last_year.get(med, np.nan),
                        "last_week_x4": last_week.get(med, np.nan)})
    return pd.DataFrame(out)
