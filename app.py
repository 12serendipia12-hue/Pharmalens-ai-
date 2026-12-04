"""PharmaLens AI - Streamlit dashboard.

Run:  streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import charts, config
from explain import explanation_text, local_explanation, reference_row
from features import all_groups
from inventory import SCENARIO_PRESETS, build_risk_table, simulate_policy
from model import trainable_rows
from pipeline import backtest_summary, run_pipeline
from public_data import public_data_available

st.set_page_config(page_title="PharmaLens AI", page_icon="💊", layout="wide")


@st.cache_resource(show_spinner="Training models and building forecasts (about 20 seconds, first run only)...")
def get_result(source: str):
    return run_pipeline(source)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("💊 PharmaLens AI")
st.sidebar.caption("Medicine demand forecasting, stockout risk and supply-disruption simulation.")
sources = {"Synthetic demo data": "synthetic"}
if public_data_available():
    sources["Public Kaggle pharma sales"] = "public"
source_label = st.sidebar.radio("Dataset", list(sources), index=0)
res = get_result(sources[source_label])
ev = res.evaluation

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Data:** {res.source_label}")
st.sidebar.markdown(f"**History:** {res.data['date'].min():%d %b %Y} → {res.data['date'].max():%d %b %Y}")
st.sidebar.markdown(f"**Selected model:** {ev['best_model_name']}")
st.sidebar.caption("Educational project. Not for real clinical or purchasing decisions.")

st.title("PharmaLens AI")
st.caption("Forecast weekly medicine demand → estimate stockout risk → explain the forecast → stress-test supply disruptions")
if res.data["data_source"].iloc[0] == "SYNTHETIC":
    st.info("**Demo data notice:** all sales, stock and price figures are **synthetic** (computer-generated with "
            "realistic seasonal patterns). They do not represent any real pharmacy, distributor or company.", icon="ℹ️")

tabs = st.tabs(["📊 Overview", "📈 Demand forecast", "⚠️ Stockout risk", "🔍 Explain",
                "🌪️ Disruption simulator", "✅ Model evaluation", "📘 About & data"])

table = ev["table"].set_index("Model")
best = ev["best_model_name"]
best_baseline = table[table["Type"] == "Baseline"]["Test WAPE %"].idxmin()

# ------------------------------------------------------------------ 1. overview
with tabs[0]:
    risk = res.risk
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Medicines tracked", len(res.medicines))
    c2.metric("High-risk medicines", int((risk["risk_level"] == "High").sum()),
              help=f"Stockout probability ≥ {config.RISK_HIGH:.0%} before a new order could arrive")
    c3.metric("Forecast demand, next 4 weeks", f"{risk['forecast_next_4wk'].sum():,.0f} units")
    c4.metric("Forecast error (test WAPE)", f"{table.loc[best, 'Test WAPE %']:.1f}%",
              delta=f"{table.loc[best, 'Test WAPE %'] - table.loc[best_baseline, 'Test WAPE %']:+.1f} pts vs best baseline",
              delta_color="inverse")

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(charts.risk_bar(risk), width="stretch")
    with right:
        st.subheader("Action list")
        action = risk[risk["risk_level"] != "Low"]
        if action.empty:
            st.success("No medicine is at medium or high risk right now.")
        for _, r in action.iterrows():
            icon = "🔴" if r["risk_level"] == "High" else "🟠"
            st.markdown(f"{icon} **{r['medicine']}**: {r['stockout_probability']:.0%} stockout risk "
                        f"({r['weeks_of_cover']:.1f} weeks of cover, lead time {r['lead_time_weeks']} wk). "
                        f"Suggested order: **{r['suggested_order_qty']:,.0f} units**.")
        st.caption("Risk = share of 2,000 simulated futures in which demand exceeds stock (plus stock already on "
                   "order) before a new order placed today could arrive.")

# ------------------------------------------------------------------ 2. forecast
with tabs[1]:
    med = st.selectbox("Medicine", res.medicines, key="fc_med")
    hist = res.data[res.data["medicine"] == med].sort_values("date").tail(104)
    tp = ev["test_predictions"]
    tp = tp[tp["medicine"] == med].sort_values("date")
    fut = res.forecasts[res.forecasts["medicine"] == med].sort_values("date")
    st.plotly_chart(charts.forecast_chart(hist, tp, fut, med), width="stretch")
    st.caption("Dotted line = what the model predicted for the last 26 weeks **without having seen them** "
               "(one week ahead each time). Shaded band = range where ~80% of actual values should fall.")
    show = fut[["date", "forecast", "lower_80", "upper_80"]].rename(columns={
        "date": "Week starting", "forecast": "Forecast (units)", "lower_80": "Low (10th pct)", "upper_80": "High (90th pct)"})
    show["Week starting"] = show["Week starting"].dt.date
    st.dataframe(show.round(0), hide_index=True, width="stretch")
    st.caption("Assumptions for future weeks: no promotions planned, price unchanged, flu & temperature similar to "
               "the same week last year. Uncertainty band is based on past errors and does not widen with horizon "
               "(see limitations).")

# ------------------------------------------------------------------ 3. stockout risk
with tabs[2]:
    st.markdown("Edit **stock on hand**, **on-order** quantities or **lead time** below. Risk is recalculated instantly.")
    inv_cols = ["medicine", "stock_on_hand", "on_order_qty", "on_order_eta_weeks", "lead_time_weeks"]
    edited = st.data_editor(res.inventory[inv_cols], hide_index=True, disabled=["medicine"], width="stretch",
                            column_config={
                                "medicine": "Medicine",
                                "stock_on_hand": st.column_config.NumberColumn("Stock on hand", min_value=0, step=10),
                                "on_order_qty": st.column_config.NumberColumn("On order (units)", min_value=0, step=10),
                                "on_order_eta_weeks": st.column_config.NumberColumn("Arrives in (weeks)", min_value=0, max_value=8),
                                "lead_time_weeks": st.column_config.NumberColumn("Lead time (weeks)", min_value=1, max_value=8),
                            }, key="inv_editor")
    edited = edited.merge(res.inventory[["medicine", "unit_price"]], on="medicine")
    live_risk = build_risk_table(res.forecasts, ev["residuals"], edited.fillna(0))
    st.plotly_chart(charts.risk_bar(live_risk), width="stretch", key="risk2")
    out = live_risk[["medicine", "risk_level", "stockout_probability", "weeks_of_cover", "risk_window_weeks",
                     "expected_window_demand", "reorder_point", "suggested_order_qty"]].copy()
    out["stockout_probability"] = (out["stockout_probability"] * 100).round(0)
    st.dataframe(out, hide_index=True, width="stretch", column_config={
        "medicine": "Medicine", "risk_level": "Risk",
        "stockout_probability": st.column_config.ProgressColumn("Stockout probability", min_value=0, max_value=100, format="%.0f%%"),
        "weeks_of_cover": st.column_config.NumberColumn("Weeks of cover", format="%.1f"),
        "risk_window_weeks": st.column_config.NumberColumn("Risk window (wk)"),
        "expected_window_demand": st.column_config.NumberColumn("Expected demand in window", format="%.0f"),
        "reorder_point": st.column_config.NumberColumn(f"Reorder point ({config.SERVICE_LEVEL:.0%} service)", format="%.0f"),
        "suggested_order_qty": st.column_config.NumberColumn("Suggested order", format="%.0f"),
    })
    with st.expander("How are these numbers calculated?"):
        st.markdown(f"""
- **Risk window** = supplier lead time + {config.REVIEW_PERIOD_WEEKS} review week: the time before a new order placed today can help.
- **Stockout probability**: we simulate {config.N_SIMULATIONS:,} possible demand paths (forecast + randomly re-used
  past forecast errors) and count how often cumulative demand exceeds stock (plus on-order stock once it arrives).
- **Reorder point** = demand level not exceeded in {config.SERVICE_LEVEL:.0%} of simulated lead-time windows.
- **Suggested order** = reorder point + {config.ORDER_CYCLE_WEEKS} weeks of average demand − (stock + on order).
- Levels: High ≥ {config.RISK_HIGH:.0%}, Medium ≥ {config.RISK_MEDIUM:.0%}, otherwise Low.
""")

# ------------------------------------------------------------------ 4. explain
with tabs[3]:
    st.subheader("Global view: what drives the model overall?")
    st.plotly_chart(charts.importance_bar(res.importance), width="stretch")
    st.caption("Permutation importance on the test period: we scramble one group of inputs and measure how much "
               f"the average error grows (baseline error: {res.importance.attrs.get('base_mae', np.nan):.1f} units/week). "
               "It shows what the model *uses*, not proof of cause and effect.")

    st.subheader("Local view: why is next week's forecast what it is?")
    med_e = st.selectbox("Medicine", res.medicines, key="ex_med")
    x = res.future_X[(res.future_X["medicine"] == med_e) & (res.future_X["step"] == 1)][res.feature_cols]
    train_feats = trainable_rows(res.features, res.feature_cols)
    ref = reference_row(train_feats, med_e, res.feature_cols)
    contrib, full, typical = local_explanation(res.final_model, x, ref, all_groups(res.medicines))
    a, b = st.columns([2, 3])
    with a:
        for line in explanation_text(contrib, full, typical, med_e):
            st.markdown(line)
        xr = x.iloc[0]
        st.markdown("**Inputs for next week vs a typical week**")
        st.dataframe(pd.DataFrame({
            "Input": ["Sales last week", "Same week last year", "Flu index last week (0-1)", "Temperature last week (°C)",
                      "Promotion planned", "Price vs usual"],
            "Next week": [np.expm1(xr["lag_1"]), np.expm1(xr["lag_52"]), xr["flu_lag1"], xr["temp_lag1"], xr["promo"], xr["price_ratio"]],
            "Typical": [np.expm1(ref["lag_1"]), np.expm1(ref["lag_52"]), ref["flu_lag1"], ref["temp_lag1"], 0, ref["price_ratio"]],
        }).round(2), hide_index=True, width="stretch")
    with b:
        st.plotly_chart(charts.contribution_bar(contrib), width="stretch")

# ------------------------------------------------------------------ 5. simulator
with tabs[4]:
    st.markdown("Stress-test one medicine: what happens to availability if supply is delayed, cut, or demand spikes? "
                "Both runs use the **same random demand paths**, so the difference is due to the disruption alone.")
    s1, s2 = st.columns([1, 2])
    with s1:
        med_s = st.selectbox("Medicine", res.medicines, key="sim_med")
        inv = res.inventory.set_index("medicine").loc[med_s]
        preset = st.selectbox("Scenario", list(SCENARIO_PRESETS) + ["Custom"])
        p = SCENARIO_PRESETS.get(preset, dict(start_week=0, duration_weeks=4, extra_delay_weeks=1, supply_fill=0.8, demand_surge=0.2))
        k = f"{preset}_{med_s}"
        stock = st.number_input("Stock on hand today", min_value=0, value=int(inv["stock_on_hand"]), step=50, key=f"stock_{k}")
        lead = st.slider("Normal lead time (weeks)", 1, 6, int(inv["lead_time_weeks"]), key=f"lead_{k}")
        start = st.slider("Disruption starts in week", 0, 8, int(p["start_week"]), key=f"start_{k}")
        dur = st.slider("Disruption lasts (weeks)", 0, 12, int(p["duration_weeks"]), key=f"dur_{k}")
        delay = st.slider("Extra delivery delay (weeks)", 0, 4, int(p["extra_delay_weeks"]), key=f"delay_{k}")
        fill = st.slider("Share of each order delivered (%)", 0, 100, int(p["supply_fill"] * 100), step=5, key=f"fill_{k}")
        surge = st.slider("Demand surge (%)", 0, 150, int(p["demand_surge"] * 100), step=5, key=f"surge_{k}")

    scenario = dict(start_week=start, duration_weeks=dur, extra_delay_weeks=delay, supply_fill=fill / 100, demand_surge=surge / 100)
    fc = res.forecasts[res.forecasts["medicine"] == med_s].sort_values("step")["forecast"].to_numpy()
    common = dict(forecast=fc, residuals=ev["residuals"], stock_on_hand=stock, lead_time_weeks=lead,
                  on_order_qty=float(inv["on_order_qty"]), on_order_eta_weeks=int(inv["on_order_eta_weeks"]), n_sims=1000)
    base = simulate_policy(**common, scenario=None, seed=11)
    scen = simulate_policy(**common, scenario=scenario, seed=11)

    with s2:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fill rate", f"{scen['fill_rate']:.1%}", f"{100 * (scen['fill_rate'] - base['fill_rate']):+.1f} pts")
        m2.metric("Chance of any stockout", f"{scen['p_any_stockout']:.0%}",
                  f"{100 * (scen['p_any_stockout'] - base['p_any_stockout']):+.0f} pts", delta_color="inverse")
        m3.metric("Expected unmet demand", f"{scen['expected_lost_units']:,.0f} units",
                  f"{scen['expected_lost_units'] - base['expected_lost_units']:+,.0f}", delta_color="inverse")
        m4.metric("Lost sales value", f"₹{scen['expected_lost_units'] * inv['unit_price']:,.0f}",
                  f"₹{(scen['expected_lost_units'] - base['expected_lost_units']) * inv['unit_price']:+,.0f}", delta_color="inverse")
        st.plotly_chart(charts.simulation_stock_chart(base["weekly"], scen["weekly"], base["reorder_point"]), width="stretch")
        st.plotly_chart(charts.simulation_risk_chart(base["weekly"], scen["weekly"]), width="stretch")

        # Simple mitigation search: how much extra stock today would keep risk near normal?
        if scen["p_any_stockout"] > base["p_any_stockout"] + 0.05:
            weekly = float(np.mean(fc))
            found = None
            for extra_weeks in np.arange(0.5, 8.01, 0.5):
                trial = simulate_policy(**{**common, "stock_on_hand": stock + extra_weeks * weekly, "n_sims": 500},
                                        scenario=scenario, seed=11)
                if trial["p_any_stockout"] <= base["p_any_stockout"] + 0.05:
                    found = extra_weeks
                    break
            if found:
                st.warning(f"**Mitigation idea:** holding about **{found * weekly:,.0f} extra units** "
                           f"(~{found:.1f} weeks of demand) as buffer stock today would bring stockout risk back "
                           f"close to normal-supply levels in this scenario.")
            else:
                st.error("Even 8 extra weeks of buffer stock does not restore normal availability in this scenario. "
                         "An alternative supplier or demand management would be needed.")
        else:
            st.success("Under this scenario the current stock and reorder policy keep risk close to normal.")
    st.caption("Policy simulated: each week, if stock + pipeline falls below the reorder point, order up to the target "
               "level. Unmet demand is treated as lost (patients go elsewhere). 1,000 simulated futures per run.")

# ------------------------------------------------------------------ 6. evaluation
with tabs[5]:
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected model", best)
    c2.metric("Test WAPE (1 week ahead)", f"{table.loc[best, 'Test WAPE %']:.1f}%",
              f"{table.loc[best, 'Test WAPE %'] - table.loc[best_baseline, 'Test WAPE %']:+.1f} pts vs best baseline",
              delta_color="inverse")
    c3.metric("80% interval coverage (test)", f"{ev['interval_coverage']:.0%}", help="Ideally close to 80%")

    st.plotly_chart(charts.model_comparison_bar(ev["table"], best), width="stretch")
    st.dataframe(ev["table"].round(2), hide_index=True, width="stretch")
    st.markdown(f"""
**How we tested (no peeking at the future):**
- **Time-based split.** Last {config.TEST_WEEKS} weeks (from {ev['test_start']:%d %b %Y}) are a final **test set** the model never trains on.
- **Rolling cross-validation.** The year before that is split into {config.CV_FOLDS} blocks of {config.VALIDATION_WEEKS} weeks;
  for each block the model trains only on earlier weeks. The model with the lowest average CV error is chosen
  (if two are within 2%, the **simpler** one wins).
- **Baselines.** Any ML model must beat simple rules ("same as last week", "same week last year", "4-week average"), otherwise it adds no value.
- **Metrics.** *WAPE* = total absolute error ÷ total actual sales (lower is better). *Bias* shows systematic over (+) or under (−) forecasting.
""")
    st.subheader("Harder test: forecasting 4 weeks ahead")
    st.dataframe(backtest_summary(res.backtest).round(2), hide_index=True, width="stretch")
    st.caption("From several start dates in the test period, the model forecasts the next 4 weeks recursively "
               "(using its own predictions as inputs), and we compare 4-week totals with reality.")
    a, b = st.columns(2)
    a.plotly_chart(charts.actual_vs_predicted(ev["test_predictions"]), width="stretch")
    b.plotly_chart(charts.per_medicine_bar(ev["per_medicine"]), width="stretch")

    st.subheader("Limitations (be upfront about these)")
    st.markdown("""
1. **Synthetic data.** The demo data is simulated, so results show the *method* works, not real-world accuracy.
2. **Stockouts hide true demand.** Weeks with known stockouts are excluded from training, but unrecorded ones would bias forecasts down.
3. **Future inputs are assumptions.** Flu and temperature for future weeks are copied from last year; real outbreaks will differ.
4. **Uncertainty is simplified.** The interval is built from past errors and does not widen for weeks further ahead.
5. **Simple inventory policy.** One supplier, fixed lead time, lost sales (no backorders), no expiry/shelf-life or budget limits.
6. **Explanations show model behaviour, not causation.**
7. **Not validated for clinical or commercial decisions.**
""")

# ------------------------------------------------------------------ 7. about
with tabs[6]:
    st.markdown("""
### How PharmaLens AI works
**1. Data** → weekly sales per medicine + flu index, temperature, price, promotions, stockout flags
**2. Features** → last weeks' sales, same season last year, growth, time of year, flu, promotions
**3. Model** → Ridge regression / Random forest / Gradient boosting, chosen by rolling cross-validation
**4. Forecast** → next 12 weeks, week by week, with an 80% prediction interval
**5. Risk** → Monte Carlo simulation of demand vs stock → stockout probability, reorder point, order suggestion
**6. Explain** → permutation importance (global) + "what-if typical" analysis (local)
**7. Simulate** → supplier delay, partial supply, demand surge → fill rate & lost sales
""")
    st.markdown("### Data dictionary")
    st.dataframe(pd.DataFrame([
        ("date", "Week start (Monday)"), ("medicine", "Product name"), ("category", "Therapeutic category"),
        ("sales", "Units sold in the week (capped by stock in stockout weeks)"), ("price", "Selling price (₹)"),
        ("promo", "1 = promotion that week"), ("stockout_flag", "1 = shelf ran empty that week"),
        ("temperature", "Weekly mean temperature (°C)"), ("flu_index", "Flu-like illness activity, 0-1 scale"),
        ("data_source", "SYNTHETIC or PUBLIC"),
    ], columns=["Column", "Meaning"]), hide_index=True, width="stretch")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download sales data (CSV)", res.data.to_csv(index=False), "pharmalens_sales.csv", "text/csv")
    d2.download_button("Download 12-week forecast (CSV)", res.forecasts.to_csv(index=False), "pharmalens_forecast.csv", "text/csv")
    d3.download_button("Download risk table (CSV)", res.risk.to_csv(index=False), "pharmalens_risk.csv", "text/csv")
