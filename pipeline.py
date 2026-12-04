"""End-to-end pipeline: data -> features -> models -> forecast -> risk -> explanations.

Run from the project folder:  python pipeline.py
It prints the evaluation and writes reports/ files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import config
from data_generator import generate_inventory_snapshot, generate_sales_data
from explain import grouped_permutation_importance
from features import all_groups, build_features, feature_columns
from inventory import build_risk_table
from model import (add_intervals, evaluate_models, model_candidates, multistep_backtest,
                    recursive_forecast, trainable_rows)
from public_data import load_kaggle_pharma_weekly, make_inventory_for


@dataclass
class PipelineResult:
    data: pd.DataFrame
    inventory: pd.DataFrame
    medicines: list
    feature_cols: list
    features: pd.DataFrame
    evaluation: dict
    final_model: object
    forecasts: pd.DataFrame
    future_X: pd.DataFrame
    risk: pd.DataFrame
    importance: pd.DataFrame
    backtest: pd.DataFrame
    source_label: str
    extra: dict = field(default_factory=dict)


def load_data(source: str = "synthetic", seed: int = config.RANDOM_SEED):
    if source == "public":
        data = load_kaggle_pharma_weekly()
        return data, make_inventory_for(data), "PUBLIC: Kaggle pharma sales (stock levels synthetic)"
    data = generate_sales_data(seed)
    return data, generate_inventory_snapshot(data, seed), "SYNTHETIC demo data (all numbers invented)"


def run_pipeline(source: str = "synthetic", seed: int = config.RANDOM_SEED,
                 horizon: int = config.FORECAST_HORIZON_WEEKS) -> PipelineResult:
    data, inventory, label = load_data(source, seed)
    medicines = sorted(data["medicine"].unique())
    cols = feature_columns(medicines)
    feats = build_features(data, medicines)

    evaluation = evaluate_models(feats, cols, seed)
    best = evaluation["best_model_name"]

    # Final model: same settings, retrained on ALL usable history
    rows = trainable_rows(feats, cols)
    final_model = model_candidates(seed)[best].fit(rows[cols], rows["log_sales"])

    fc, future_X = recursive_forecast(final_model, data, medicines, cols, horizon)
    fc = add_intervals(fc, evaluation["residuals"])
    risk = build_risk_table(fc, evaluation["residuals"], inventory, seed)

    test = rows[rows["date"] >= evaluation["test_start"]]
    importance = grouped_permutation_importance(
        evaluation["best_model_train_val"], test[cols], test["sales"], all_groups(medicines), seed=seed)

    backtest = multistep_backtest(data, evaluation["best_model_train_val"], medicines, cols,
                                  evaluation["test_start"])
    return PipelineResult(data, inventory, medicines, cols, feats, evaluation, final_model,
                          fc, future_X, risk, importance, backtest, label)


def backtest_summary(bt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, name in [("model_4wk", "ML model (recursive)"),
                      ("same_weeks_last_year_4wk", "Baseline: same weeks last year"),
                      ("last_week_x4", "Baseline: last week x 4")]:
        ok = bt[col].notna()
        err = (bt.loc[ok, col] - bt.loc[ok, "actual_4wk"])
        rows.append({"Method": name,
                     "4-week WAPE %": 100 * err.abs().sum() / bt.loc[ok, "actual_4wk"].sum(),
                     "4-week Bias %": 100 * err.sum() / bt.loc[ok, "actual_4wk"].sum(),
                     "n forecasts": int(ok.sum())})
    return pd.DataFrame(rows)


def write_reports(res: PipelineResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = res.evaluation
    ev["table"].round(2).to_csv(out_dir / "model_comparison.csv", index=False)
    res.risk.round(3).to_csv(out_dir / "stockout_risk.csv", index=False)
    res.forecasts.round({"forecast": 1, "lower_80": 1, "upper_80": 1}).to_csv(out_dir / "forecast_next_12_weeks.csv", index=False)
    bts = backtest_summary(res.backtest)
    lines = [
        "# PharmaLens AI - evaluation report",
        f"Data: {res.source_label}",
        f"Rows - first CV training set: {ev['n_train_first_fold']}, CV: {ev['n_cv']}, test: {ev['n_test']}",
        f"Cross-validation starts {ev['cv_start'].date()}, test starts {ev['test_start'].date()}",
        f"Selected model (lowest cross-validated WAPE): **{ev['best_model_name']}**", "",
        "## One-week-ahead accuracy", ev["table"].round(2).to_markdown(index=False), "",
        "## 4-week-ahead totals (recursive backtest on test period)", bts.round(2).to_markdown(index=False), "",
        f"80% prediction-interval coverage on test: {100 * ev['interval_coverage']:.1f}% (target 80%)", "",
        "## Feature-group importance (MAE increase when shuffled)",
        res.importance.round(2).to_markdown(index=False),
    ]
    (out_dir / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    import sys
    import time

    src = "public" if "--public" in sys.argv else "synthetic"
    t0 = time.time()
    result = run_pipeline(src)
    pd.set_option("display.width", 200)
    print(result.evaluation["table"].round(2).to_string(index=False))
    print("\nBest model:", result.evaluation["best_model_name"])
    print("80% interval coverage on test:", round(result.evaluation["interval_coverage"], 3))
    print("\n4-week backtest:\n", backtest_summary(result.backtest).round(2).to_string(index=False))
    print("\nRisk table:\n", result.risk[["medicine", "stock_on_hand", "weeks_of_cover",
                                         "stockout_probability", "risk_level", "suggested_order_qty"]].round(2).to_string(index=False))
    print("\nImportance:\n", result.importance.round(2).to_string(index=False))
    try:
        write_reports(result, Path(__file__).resolve().parent / "reports")
        print("\nReports written to reports/")
    except ImportError as e:  # to_markdown needs 'tabulate'
        print("Skipped markdown report:", e)
    print(f"Done in {time.time() - t0:.1f}s")
