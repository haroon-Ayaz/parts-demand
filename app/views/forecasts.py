"""Forecasts view: the forecast band against what actually sold, plus accuracy by demand pattern."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app import charts, data

HORIZON_WEEKS = 12
HISTORY_WEEKS = 52
DEFAULT_MODEL = "routed"


def render() -> None:
    st.title("Forecasts")
    st.write("How the forecast compared with what really sold. Pick a part, a site and a past "
             "review date. The model sees only sales before that date, then predicts the next "
             "12 weeks. Compare that prediction with what actually happened.")
    if not data.require("forecasts_backtest", "recommendations", "demand_weekly"):
        return

    series = data.series_list()
    origins = data.backtest_origins()
    if series.empty or not origins:
        st.info("No forecasts are available yet.")
        return

    c1, c2, c3 = st.columns([2.4, 1, 1])
    pick = c1.selectbox(
        "Part and site (type to search)",
        options=list(range(len(series))),
        format_func=lambda i: f"{series['sku'].iat[i]} · {series['site'].iat[i]} · "
                              f"{series['description'].iat[i]}",
    )
    origin = c2.selectbox("Review date", origins, format_func=lambda d: d.strftime("%d %b %Y"))
    models = data.backtest_models(origin)
    model = c3.selectbox(
        "Forecast model",
        models,
        index=models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0,
        help="'routed' uses the best method for each demand pattern.",
    )
    sku, site = series["sku"].iat[pick], series["site"].iat[pick]

    forecast = data.backtest_forecast(sku, site, origin, model)
    if forecast.empty:
        st.info("No forecast exists for this part, site, review date and model.")
    else:
        actual = data.weekly_actuals(
            sku, site,
            origin - pd.Timedelta(weeks=HISTORY_WEEKS),
            origin + pd.Timedelta(weeks=HORIZON_WEEKS - 1),
        )
        st.plotly_chart(charts.demand_chart(actual, forecast), width="stretch",
                        config={"displayModeBar": False})
        st.caption(
            f"Looking back from {origin:%d %b %Y}: the grey line is what really sold, and the green "
            "line is the forecast made on that date, with its likely range shaded. Weeks where the "
            "grey line falls outside the shaded band were missed by the forecast."
        )

    st.subheader("How accurate the forecasts were, by demand pattern")
    if data.missing("forecast_metrics"):
        st.info("The accuracy table is not available yet. Run `make forecast` to create it.")
    else:
        st.dataframe(data.results_table("forecast_metrics"), hide_index=True, width="stretch")
        st.markdown(
            "- **MASE** compares the forecast's typical error with a simple 'same as last period' "
            "guess. Below 1 means the forecast beats that guess.\n"
            "- **Coverage** is the share of real weeks that landed inside the likely range. The "
            "target is 80%, so values near that mean the ranges are honest."
        )

    st.subheader("Which method is used for each demand pattern")
    if data.missing("routing"):
        st.info("The method table is not available yet. Run `make forecast` to create it.")
    else:
        routing = data.results_table("routing")
        st.dataframe(routing, hide_index=True, width="stretch")
        st.caption("Each demand pattern is given the method that scored best on the validation "
                   "weeks just before the test period.")
