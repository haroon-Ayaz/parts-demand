"""Parts reorder dashboard: entry point.

Run from the project root:
    .venv/bin/streamlit run app/dashboard.py

Set PARTS_DEMAND_ARTEFACTS_DIR=artefacts/_stub to build against the stub outputs.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.views import backtest, buyer, forecasts, quality

st.set_page_config(page_title="Parts reorder dashboard", layout="wide")

pages = [
    st.Page(buyer.render, title="Buyer view", icon=":material/shopping_cart:", default=True,
            url_path="buyer"),
    st.Page(forecasts.render, title="Forecasts", icon=":material/show_chart:", url_path="forecasts"),
    st.Page(backtest.render, title="Backtest", icon=":material/history:", url_path="backtest"),
    st.Page(quality.render, title="Data quality", icon=":material/fact_check:", url_path="data-quality"),
]
st.navigation(pages).run()
