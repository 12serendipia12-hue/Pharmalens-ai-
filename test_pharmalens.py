"""Automated checks. Run with:  python -m pytest -q"""

import numpy as np
import pandas as pd
import pytest

import config
from data_generator import generate_inventory_snapshot, generate_sales_data
from explain import explanation_text, local_explanation, reference_row
from features import all_groups, build_features, feature_columns
from inventory import SCENARIO_PRESETS, simulate_policy, stockout_risk
from model import metrics, recursive_forecast, split_dates
from pipeline import backtest_summary, run_pipeline
from public_data import load_kaggle_pharma_weekly


@pytest.fixture(scope="session")
def result():
    return run_pipeline()


# ------------------------------------------------------------------ data
def test_synthetic_data_is_labelled_and_valid():
    df = generate_sales_data()
    assert (df["data_source"] == "SYNTHETIC").all()
    assert (df["sales"] >= 0).all()
    assert df["medicine"].nunique() == len(config.MEDICINES)
    # every medicine has an unbroken weekly series (lags rely on this)
    for _, g in df.groupby("medicine"):
        assert (g["date"].diff().dropna() == pd.Timedelta(weeks=1)).all()


def test_data_is_reproducible():
    pd.testing.assert_frame_equal(generate_sales_data(1), generate_sales_data(1))


# ------------------------------------------------------------------ features / leakage
def test_lag_features_use_only_the_past():
    df = generate_sales_data()
    meds = sorted(df["medicine"].unique())
    f1 = build_features(df, meds)
    # change the LAST week's sales: features of all earlier weeks must not change
    df2 = df.copy()
    last = df2["date"] == df2["date"].max()
    df2.loc[last, "sales"] = df2.loc[last, "sales"] * 10
    f2 = build_features(df2, meds)
    cols = feature_columns(meds)
    earlier = f1["date"] < df["date"].max()
    pd.testing.assert_frame_equal(f1.loc[earlier, cols], f2.loc[earlier, cols])


def test_lag_1_is_previous_week():
    df = generate_sales_data()
    f = build_features(df, sorted(df["medicine"].unique()))
    g = f[f["medicine"] == f["medicine"].iloc[0]]
    assert np.allclose(g["lag_1"].iloc[1:].to_numpy(), g["log_sales"].iloc[:-1].to_numpy())


# ------------------------------------------------------------------ model
def test_metrics_simple_case():
    m = metrics([100, 100], [110, 90])
    assert m["MAE"] == 10 and m["WAPE %"] == 10 and m["Bias %"] == 0


def test_time_split_order():
    df = generate_sales_data()
    folds, test_start = split_dates(df)
    assert folds == sorted(folds) and folds[-1] < test_start


def test_model_beats_naive_baselines(result):
    t = result.evaluation["table"].set_index("Model")
    best = result.evaluation["best_model_name"]
    for b in ["Baseline: last week (naive)", "Baseline: same week last year"]:
        assert t.loc[best, "Test WAPE %"] < t.loc[b, "Test WAPE %"]


def test_interval_coverage_reasonable(result):
    assert 0.65 <= result.evaluation["interval_coverage"] <= 0.95


def test_forecast_shape_and_values(result):
    fc = result.forecasts
    assert len(fc) == len(result.medicines) * config.FORECAST_HORIZON_WEEKS
    assert np.isfinite(fc["forecast"]).all() and (fc["forecast"] >= 0).all()
    assert (fc["lower_80"] <= fc["forecast"]).all() and (fc["forecast"] <= fc["upper_80"]).all()


def test_backtest_summary(result):
    s = backtest_summary(result.backtest)
    assert len(s) == 3 and s["n forecasts"].min() > 0


# ------------------------------------------------------------------ risk + simulation
def test_more_stock_means_less_risk():
    fc, res = np.full(4, 100.0), np.random.default_rng(0).normal(0, 0.1, 200)
    risks = [stockout_risk(fc, res, s, lead_time_weeks=2)["stockout_probability"] for s in (0, 250, 300, 350, 2000)]
    assert risks[0] == 1.0 and risks[-1] == 0.0
    assert all(a >= b for a, b in zip(risks, risks[1:]))


def test_disruption_hurts_service_level():
    fc, res = np.full(12, 100.0), np.random.default_rng(0).normal(0, 0.1, 200)
    base = simulate_policy(fc, res, 300, 2, seed=3)
    for scenario in SCENARIO_PRESETS.values():
        hit = simulate_policy(fc, res, 300, 2, scenario=scenario, seed=3)
        assert hit["fill_rate"] <= base["fill_rate"] + 1e-9
        assert hit["expected_lost_units"] >= base["expected_lost_units"] - 1e-9


def test_simulation_is_reproducible():
    fc, res = np.full(8, 50.0), np.random.default_rng(1).normal(0, 0.1, 100)
    a = simulate_policy(fc, res, 120, 1, seed=9)
    b = simulate_policy(fc, res, 120, 1, seed=9)
    assert a["fill_rate"] == b["fill_rate"]


# ------------------------------------------------------------------ explanations
def test_importance_covers_all_groups(result):
    assert set(result.importance["feature_group"]) == set(all_groups(result.medicines))


def test_local_explanation(result):
    med = result.medicines[0]
    x = result.future_X[(result.future_X["medicine"] == med) & (result.future_X["step"] == 1)][result.feature_cols]
    ref = reference_row(result.features.dropna(subset=result.feature_cols), med, result.feature_cols)
    contrib, full, typical = local_explanation(result.final_model, x, ref, all_groups(result.medicines))
    assert np.isfinite(full) and np.isfinite(typical) and len(contrib) > 0
    assert any(med in line for line in explanation_text(contrib, full, typical, med))


# ------------------------------------------------------------------ optional public data
def test_public_loader_on_sample_file(tmp_path):
    dates = pd.date_range("2014-01-05", periods=70, freq="W-SUN")
    raw = pd.DataFrame({"datum": dates.strftime("%m/%d/%Y"),
                        "M01AB": np.arange(70) % 7 + 10.5, "N02BE": np.arange(70) % 5 + 30.0})
    path = tmp_path / "salesweekly.csv"
    raw.to_csv(path, index=False)
    df = load_kaggle_pharma_weekly(path)
    assert df["medicine"].nunique() == 2
    assert {"date", "sales", "price", "promo", "flu_index"} <= set(df.columns)
    assert (df["date"].dt.dayofweek == 0).all()     # aligned to Mondays
    assert len(generate_inventory_snapshot(generate_sales_data())) == len(config.MEDICINES)


def test_full_pipeline_on_public_format(tmp_path, monkeypatch):
    """End-to-end run on a fake file shaped like the Kaggle data (~5.5 years)."""
    import public_data as pdmod
    rng = np.random.default_rng(0)
    dates = pd.date_range("2014-01-05", periods=290, freq="W-SUN")
    week = dates.isocalendar().week.to_numpy()
    raw = {"datum": dates.strftime("%m/%d/%Y")}
    for code, base in [("M01AB", 25), ("N02BE", 160), ("R06", 15)]:
        raw[code] = rng.poisson(base * (1 + 0.3 * np.sin(2 * np.pi * week / 52))).astype(float)
    path = tmp_path / "salesweekly.csv"
    pd.DataFrame(raw).to_csv(path, index=False)
    monkeypatch.setattr(pdmod, "DEFAULT_PATH", path)
    res = run_pipeline("public", horizon=6)
    assert len(res.forecasts) == 3 * 6 and res.risk["stockout_probability"].between(0, 1).all()
