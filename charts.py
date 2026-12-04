"""Plotly chart builders used by the dashboard (kept separate so app.py stays readable)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from config import COLORS

RISK_COLORS = {"High": COLORS["high"], "Medium": COLORS["medium"], "Low": COLORS["low"]}


def _style(fig: go.Figure, title: str = "", y_title: str = "", x_title: str = "", height: int = 400) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=16)),
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified", font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#191919"),
    )
    fig.update_yaxes(title=y_title, gridcolor="#e7e7e7", zeroline=False)
    fig.update_xaxes(title=x_title, showgrid=False, linecolor="#c2c2c2")
    return fig


def forecast_chart(history: pd.DataFrame, test_pred: pd.DataFrame, future: pd.DataFrame, medicine: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["date"], y=history["sales"], name="Actual sales",
                             mode="lines", line=dict(color=COLORS["actual"], width=2)))
    if not test_pred.empty:
        fig.add_trace(go.Scatter(x=test_pred["date"], y=test_pred["predicted"], name="Model on test period (unseen)",
                                 mode="lines", line=dict(color=COLORS["forecast"], width=2, dash="dot")))
    # 80% band drawn as upper line + lower line filled up to it
    fig.add_trace(go.Scatter(x=future["date"], y=future["upper_80"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=future["date"], y=future["lower_80"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=COLORS["band"], name="80% prediction interval",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=future["date"], y=future["forecast"], name="Forecast",
                             mode="lines+markers", line=dict(color=COLORS["forecast"], width=2), marker=dict(size=8)))
    fig.add_vline(x=history["date"].max(), line=dict(color=COLORS["muted"], dash="dash", width=1))
    return _style(fig, f"Weekly demand: {medicine}", "Units per week", height=440)


def risk_bar(risk: pd.DataFrame) -> go.Figure:
    df = risk.sort_values("stockout_probability")
    fig = go.Figure(go.Bar(
        x=df["stockout_probability"] * 100, y=df["medicine"], orientation="h",
        marker=dict(color=[RISK_COLORS[r] for r in df["risk_level"]], cornerradius=4),
        text=[f"{p:.0%} · {lvl}" for p, lvl in zip(df["stockout_probability"], df["risk_level"])],
        textposition="outside", cliponaxis=False,
        customdata=df[["weeks_of_cover", "risk_window_weeks"]].to_numpy(),
        hovertemplate="%{y}<br>Stockout risk: %{x:.0f}%<br>Weeks of cover: %{customdata[0]:.1f}"
                      "<br>Risk window: %{customdata[1]} weeks<extra></extra>"))
    fig = _style(fig, "Chance of running out before a new order can arrive", x_title="Stockout probability (%)",
                 height=max(320, 38 * len(df) + 80))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(range=[0, 125], showgrid=True, gridcolor="#e7e7e7")
    return fig


def importance_bar(imp: pd.DataFrame) -> go.Figure:
    df = imp.sort_values("mae_increase")
    fig = go.Figure(go.Bar(x=df["mae_increase"], y=df["feature_group"], orientation="h",
                           marker=dict(color=COLORS["actual"], cornerradius=4),
                           text=[f"{v:.1f}" for v in df["mae_increase"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>Error increase: %{x:.1f} units<extra></extra>"))
    fig = _style(fig, "What the model relies on (error increase when the factor is scrambled)",
                 x_title="Increase in average error (units/week)", height=420)
    fig.update_layout(hovermode="closest")
    return fig


def contribution_bar(contrib: pd.DataFrame) -> go.Figure:
    df = contrib.iloc[::-1]
    colors = [COLORS["actual"] if v >= 0 else COLORS["forecast"] for v in df["effect_units"]]
    fig = go.Figure(go.Bar(x=df["effect_units"], y=df["feature_group"], orientation="h",
                           marker=dict(color=colors, cornerradius=4),
                           text=[f"{v:+.0f}" for v in df["effect_units"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.1f} units<extra></extra>"))
    fig = _style(fig, "Why this forecast differs from a typical week (+ raises, − lowers)",
                 x_title="Effect on forecast (units)", height=400)
    fig.update_layout(hovermode="closest")
    fig.add_vline(x=0, line=dict(color="#c2c2c2", width=1))
    return fig


def simulation_stock_chart(base: pd.DataFrame, scen: pd.DataFrame, reorder_point: float) -> go.Figure:
    fig = go.Figure()
    for df, name, color, band in [(base, "Normal supply", COLORS["actual"], "rgba(37,125,224,0.15)"),
                                  (scen, "Disruption scenario", COLORS["forecast"], COLORS["band"])]:
        fig.add_trace(go.Scatter(x=df["week"], y=df["stock_p90"], mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=df["week"], y=df["stock_p10"], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=band, name=f"{name}: 10-90% range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=df["week"], y=df["stock_p50"], mode="lines+markers", name=f"{name}: median stock",
                                 line=dict(color=color, width=2), marker=dict(size=8)))
    active = scen.loc[scen["disruption_active"], "week"]
    if len(active):
        fig.add_vrect(x0=active.min() - 0.5, x1=active.max() + 0.5, fillcolor="#efefef", opacity=0.6,
                      line_width=0, layer="below")
    fig.add_hline(y=reorder_point, line=dict(color=COLORS["muted"], dash="dash", width=1))
    fig = _style(fig, "Stock at end of each week (grey area = disruption; dashed line = reorder point)",
                 "Units in stock", "Week", height=420)
    return fig


def simulation_risk_chart(base: pd.DataFrame, scen: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=base["week"], y=base["stockout_prob"] * 100, name="Normal supply",
                         marker=dict(color=COLORS["actual"], cornerradius=4)))
    fig.add_trace(go.Bar(x=scen["week"], y=scen["stockout_prob"] * 100, name="Disruption scenario",
                         marker=dict(color=COLORS["forecast"], cornerradius=4)))
    fig = _style(fig, "Chance of a stockout in each week", "Probability (%)", "Week", height=360)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 105])
    return fig


def model_comparison_bar(table: pd.DataFrame, best: str) -> go.Figure:
    df = table.sort_values("Test WAPE %", ascending=False)
    colors = [COLORS["forecast"] if m == best else (COLORS["actual"] if t == "ML model" else "#b0b0b0")
              for m, t in zip(df["Model"], df["Type"])]
    fig = go.Figure(go.Bar(x=df["Test WAPE %"], y=df["Model"], orientation="h",
                           marker=dict(color=colors, cornerradius=4),
                           text=[f"{v:.1f}%" for v in df["Test WAPE %"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>Test WAPE: %{x:.2f}%<extra></extra>"))
    fig = _style(fig, "Error on the unseen test period (lower is better; orange = selected, grey = baselines)",
                 x_title="WAPE (%)", height=360)
    fig.update_layout(hovermode="closest")
    return fig


def actual_vs_predicted(test_pred: pd.DataFrame) -> go.Figure:
    hi = float(max(test_pred["actual"].max(), test_pred["predicted"].max())) * 1.05
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, hi], y=[0, hi], mode="lines", name="Perfect forecast",
                             line=dict(color="#c2c2c2", dash="dash", width=1), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=test_pred["actual"], y=test_pred["predicted"], mode="markers", name="Test weeks",
                             marker=dict(color=COLORS["actual"], size=8, opacity=0.6, line=dict(color="white", width=1)),
                             text=test_pred["medicine"],
                             hovertemplate="%{text}<br>Actual %{x:.0f} · Predicted %{y:.0f}<extra></extra>"))
    fig = _style(fig, "Actual vs predicted (test period)", "Predicted units", "Actual units", height=420)
    fig.update_layout(hovermode="closest")
    return fig


def per_medicine_bar(per_med: pd.DataFrame) -> go.Figure:
    df = per_med.sort_values("Model WAPE %")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=df["medicine"], x=df["Model WAPE %"], name="ML model", orientation="h",
                         marker=dict(color=COLORS["actual"], cornerradius=4)))
    fig.add_trace(go.Bar(y=df["medicine"], x=df["Same-week-last-year WAPE %"], name="Baseline: same week last year",
                         orientation="h", marker=dict(color="#b0b0b0", cornerradius=4)))
    fig = _style(fig, "Test error by medicine", x_title="WAPE (%)", height=460)
    fig.update_layout(barmode="group", hovermode="y unified")
    return fig
