"""Stockout risk and supply-disruption simulation (Monte Carlo).

Idea in one sentence: instead of trusting a single forecast number, we create
thousands of plausible futures by adding the model's real past errors to the
forecast, then count how often stock runs out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def sample_demand(forecast: np.ndarray, residuals: np.ndarray, n_sims: int,
                  rng: np.random.Generator) -> np.ndarray:
    """(n_sims x weeks) demand paths = forecast with randomly re-used past errors."""
    forecast = np.asarray(forecast, float)
    errs = rng.choice(residuals, size=(n_sims, len(forecast)), replace=True)
    return np.clip(np.expm1(np.log1p(forecast) + errs), 0, None)


def risk_level(p: float) -> str:
    if p >= config.RISK_HIGH:
        return "High"
    if p >= config.RISK_MEDIUM:
        return "Medium"
    return "Low"


def stockout_risk(forecast, residuals, stock_on_hand, on_order_qty=0, on_order_eta_weeks=0,
                  lead_time_weeks=2, service_level=config.SERVICE_LEVEL,
                  n_sims=config.N_SIMULATIONS, seed=config.RANDOM_SEED) -> dict:
    """Probability that stock runs out before a NEW order placed today could arrive.

    Window = lead time + review period. Stock already on order is counted from
    its expected arrival week.
    """
    rng = np.random.default_rng(seed)
    window = int(min(lead_time_weeks + config.REVIEW_PERIOD_WEEKS, len(forecast)))
    paths = sample_demand(np.asarray(forecast)[:window], residuals, n_sims, rng)
    cum_demand = paths.cumsum(axis=1)
    weeks = np.arange(window)
    cum_supply = stock_on_hand + on_order_qty * (weeks >= on_order_eta_weeks) * (on_order_qty > 0)
    p_stockout = float((cum_demand > cum_supply).any(axis=1).mean())

    window_demand = paths.sum(axis=1)
    avg_weekly = float(np.mean(forecast[:window]))
    reorder_point = float(np.quantile(window_demand, service_level))
    order_up_to = reorder_point + avg_weekly * config.ORDER_CYCLE_WEEKS
    position = stock_on_hand + on_order_qty
    return {
        "risk_window_weeks": window,
        "stockout_probability": p_stockout,
        "risk_level": risk_level(p_stockout),
        "weeks_of_cover": stock_on_hand / max(avg_weekly, 1e-9),
        "expected_window_demand": float(window_demand.mean()),
        "reorder_point": reorder_point,
        "suggested_order_qty": float(max(0.0, order_up_to - position)),
        "expected_shortfall_units": float(np.maximum(window_demand - position, 0).mean()),
    }


def build_risk_table(forecasts: pd.DataFrame, residuals: np.ndarray, inventory: pd.DataFrame,
                     seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    rows = []
    for i, inv in inventory.reset_index(drop=True).iterrows():
        fc = forecasts[forecasts["medicine"] == inv["medicine"]].sort_values("step")["forecast"].to_numpy()
        if len(fc) == 0:
            continue
        r = stockout_risk(fc, residuals, inv["stock_on_hand"], inv["on_order_qty"],
                          inv["on_order_eta_weeks"], inv["lead_time_weeks"], seed=seed + i)
        rows.append({"medicine": inv["medicine"], "stock_on_hand": inv["stock_on_hand"],
                     "on_order_qty": inv["on_order_qty"], "lead_time_weeks": inv["lead_time_weeks"],
                     "forecast_next_4wk": float(fc[:4].sum()), **r})
    return pd.DataFrame(rows).sort_values("stockout_probability", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------- disruption simulation
NO_DISRUPTION = dict(start_week=0, duration_weeks=0, extra_delay_weeks=0, supply_fill=1.0, demand_surge=0.0)

SCENARIO_PRESETS = {
    "Supplier delay (+2 weeks)": dict(start_week=0, duration_weeks=6, extra_delay_weeks=2, supply_fill=1.0, demand_surge=0.0),
    "Partial supply (only 50% delivered)": dict(start_week=0, duration_weeks=6, extra_delay_weeks=0, supply_fill=0.5, demand_surge=0.0),
    "Outbreak demand surge (+40%)": dict(start_week=1, duration_weeks=4, extra_delay_weeks=0, supply_fill=1.0, demand_surge=0.4),
    "Combined: surge + delay + 70% supply": dict(start_week=1, duration_weeks=6, extra_delay_weeks=1, supply_fill=0.7, demand_surge=0.3),
}


def simulate_policy(forecast, residuals, stock_on_hand, lead_time_weeks, on_order_qty=0,
                    on_order_eta_weeks=0, scenario: dict | None = None,
                    n_sims: int = 1000, seed: int = config.RANDOM_SEED) -> dict:
    """Week-by-week inventory simulation with a simple reorder-point policy.

    Each week: deliveries arrive -> customers buy (unmet demand is lost) ->
    if stock + pipeline < reorder point, order up to the target level.
    A disruption can delay orders, cut delivered quantity, or raise demand.
    Using the same seed for baseline and scenario = a fair 'like-for-like' comparison.
    """
    sc = {**NO_DISRUPTION, **(scenario or {})}
    forecast = np.asarray(forecast, float)
    H, L = len(forecast), int(lead_time_weeks)
    rng = np.random.default_rng(seed)
    demand = sample_demand(forecast, residuals, n_sims, rng)

    in_window = np.array([sc["start_week"] <= t < sc["start_week"] + sc["duration_weeks"] for t in range(H)])
    demand = demand * np.where(in_window, 1 + sc["demand_surge"], 1.0)

    # Policy is set from the NORMAL forecast (the pharmacy does not know a disruption is coming)
    base = stockout_risk(forecast, residuals, stock_on_hand, on_order_qty, on_order_eta_weeks, L,
                         n_sims=n_sims, seed=seed)
    rop = base["reorder_point"]
    order_up_to = rop + forecast[: L + 1].mean() * config.ORDER_CYCLE_WEEKS

    max_delay = int(sc["extra_delay_weeks"])
    size = H + L + max_delay + 2
    # 'expected' = what the pharmacy believes is coming; 'actual' = what really arrives.
    # A short delivery is only discovered when it arrives (realistic).
    expected = np.zeros((n_sims, size))
    actual = np.zeros((n_sims, size))
    if on_order_qty > 0:
        eta, qty, got = int(on_order_eta_weeks), float(on_order_qty), float(on_order_qty)
        if eta < H and in_window[eta]:
            eta, got = eta + max_delay, qty * sc["supply_fill"]
        expected[:, eta] += qty
        actual[:, eta] += got

    on_hand = np.full(n_sims, float(stock_on_hand))
    end_stock, lost, sold = (np.zeros((n_sims, H)) for _ in range(3))
    idx = np.arange(n_sims)
    for t in range(H):
        on_hand += actual[:, t]
        s = np.minimum(on_hand, demand[:, t])
        on_hand -= s
        sold[:, t], lost[:, t] = s, demand[:, t] - s
        position = on_hand + expected[:, t + 1:].sum(axis=1)
        qty = np.where(position < rop, order_up_to - position, 0.0)
        if in_window[t]:   # orders placed during the disruption are late and/or short
            expected[idx, t + L + max_delay] += qty
            actual[idx, t + L + max_delay] += qty * sc["supply_fill"]
        else:
            expected[idx, t + L] += qty
            actual[idx, t + L] += qty
        end_stock[:, t] = on_hand

    weekly = pd.DataFrame({
        "week": np.arange(1, H + 1),
        "stock_p10": np.percentile(end_stock, 10, axis=0),
        "stock_p50": np.percentile(end_stock, 50, axis=0),
        "stock_p90": np.percentile(end_stock, 90, axis=0),
        "stockout_prob": (lost > 0.5).mean(axis=0),
        "mean_demand": demand.mean(axis=0),
        "disruption_active": in_window,
    })
    total_demand = demand.sum(axis=1)
    return {
        "weekly": weekly,
        "fill_rate": float((sold.sum(axis=1) / np.maximum(total_demand, 1e-9)).mean()),
        "p_any_stockout": float((lost > 0.5).any(axis=1).mean()),
        "expected_lost_units": float(lost.sum(axis=1).mean()),
        "expected_stockout_weeks": float((lost > 0.5).sum(axis=1).mean()),
        "reorder_point": rop,
        "order_up_to": float(order_up_to),
    }
