"""Plotly charts for the dashboard. Palette: green = our model, grey = actuals, orange = simple rule."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

GREEN = "#2E7D5B"
GREEN_BAND = "rgba(46, 125, 91, 0.18)"
ACTUAL = "#8A949E"
NAIVE = "#D98E04"
INK = "#1F2933"
GRID = "#E4E8E6"


def _layout(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": INK},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def demand_chart(actuals: pd.DataFrame, forecast: pd.DataFrame | None = None,
                 y_title: str = "Units per week") -> go.Figure:
    """Actual weekly sales, with the forecast middle line and its likely range when given."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=actuals["week_start"], y=actuals["qty"], name="Actual sales",
        mode="lines", line={"color": ACTUAL, "width": 2},
    ))
    if forecast is not None and not forecast.empty:
        fig.add_trace(go.Scatter(
            x=forecast["week_start"], y=forecast["p10"], mode="lines",
            line={"width": 0}, showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=forecast["week_start"], y=forecast["p90"], mode="lines", line={"width": 0},
            fill="tonexty", fillcolor=GREEN_BAND, name="Likely range (80% of weeks)",
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=forecast["week_start"], y=forecast["p50"], mode="lines+markers",
            name="Forecast (most likely)", line={"color": GREEN, "width": 2.5},
            marker={"size": 5, "color": GREEN},
        ))
    fig.update_yaxes(title_text=y_title, rangemode="tozero")
    fig.update_xaxes(title_text="Week starting")
    return _layout(fig)


def frontier_chart(frontier: pd.DataFrame) -> go.Figure:
    """Stock value (x) against fill rate (y), one line per policy; each point is one setting."""
    fig = go.Figure()
    series = [("model", "Our model", GREEN), ("naive", "Simple rule", NAIVE)]
    for policy, name, colour in series:
        part = frontier[frontier["policy"] == policy].sort_values("avg_stock_value")
        if part.empty:
            continue
        setting = [
            f"Service level {p * 100:.0f}%" if pn == "service_level"
            else f"Reorder when {p:g} weeks of sales are left"
            for p, pn in zip(part["param"], part["param_name"])
        ]
        fig.add_trace(go.Scatter(
            x=part["avg_stock_value"], y=part["fill_rate"], mode="lines+markers", name=name,
            line={"color": colour, "width": 2}, marker={"size": 8, "color": colour},
            customdata=setting,
            hovertemplate="%{customdata}<br>Average stock £%{x:,.0f}<br>"
                          "Demand met %{y:.1%}<extra>" + name + "</extra>",
        ))
    fig.update_xaxes(title_text="Average stock held (£)", tickprefix="£", tickformat=",.2s")
    fig.update_yaxes(title_text="Share of demand met", tickformat=".0%")
    fig.update_layout(hovermode="closest")
    return _layout(fig, height=400)


def before_after_chart(counts: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=counts["label"], y=counts["before"], name="Before cleaning",
                         marker_color=ACTUAL))
    fig.add_trace(go.Bar(x=counts["label"], y=counts["after"], name="After cleaning",
                         marker_color=GREEN))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Rows")
    fig.update_xaxes(title_text="")
    return _layout(fig, height=340)
