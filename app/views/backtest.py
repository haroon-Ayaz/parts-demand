"""Backtest view: a replay of the held-out period, our model's rule against the simple rule."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app import charts, data, labels
from src import config


def render() -> None:
    st.title("Backtest")
    start = config.TEST_START.strftime("%d %b %Y")
    end = config.END_DATE.strftime("%d %b %Y")
    st.write(f"A replay of real sales from {start} to {end}. Two buying rules run day by day on the "
             "same parts, and we count how often stock ran out and how much stock was held.")
    if not data.require("backtest_headline", "backtest_frontier", "backtest_by_class"):
        return

    h = data.headline()
    model_out, naive_out = h["stockout_days_model"], h["stockout_days_naive"]
    a, b, c = st.columns(3)
    a.metric(
        "Days a part ran out",
        labels.count(model_out),
        delta=f"-{h['stockout_reduction_pct']:.0f}% vs simple rule",
        delta_color="normal",
        help=f"Simple rule: {labels.count(naive_out)} days. Counted per part and per day.",
    )
    b.metric(
        "Share of demand met",
        labels.percent(h["fill_rate_model"]),
        delta=f"{(h['fill_rate_model'] - h['fill_rate_naive']) * 100:+.1f} points vs simple rule",
        delta_color="normal",
        help=f"Simple rule: {labels.percent(h['fill_rate_naive'])}.",
    )
    c.metric(
        "Average stock held (our model)",
        labels.money(h["avg_stock_value_model"]),
        delta=f"{h['stock_value_change_pct']:+.1f}% vs simple rule",
        delta_color="off",
        help=f"Simple rule: {labels.money(h['avg_stock_value_naive'])}. More stock means more "
             "money tied up on the shelf.",
    )

    st.subheader("Stock held against demand met")
    frontier = data.results_table("backtest_frontier")
    st.plotly_chart(charts.frontier_chart(frontier), width="stretch", config={"displayModeBar": False})
    st.caption("Each dot is one setting of a rule. Further right means more stock is held. Higher "
               "means more of the demand was met. Compare the two lines at the same stock value.")

    st.subheader("Results by demand pattern")
    by_class = data.results_table("backtest_by_class")
    by_class = by_class[by_class["group_type"] == "sb_class"].copy()
    table = pd.DataFrame({
        "Demand pattern": by_class["group"].map(labels.CLASS_LABELS).fillna(by_class["group"]),
        "Rule": by_class["policy"].map({"model": "Our model", "naive": "Simple rule"}).fillna(
            by_class["policy"]),
        "Days a part ran out": by_class["stockout_days"],
        "Share of demand met": by_class["fill_rate"] * 100,
        "Average stock held": by_class["avg_stock_value"],
        "Orders placed": by_class["orders_placed"],
    })
    table = table.sort_values(["Demand pattern", "Rule"]).reset_index(drop=True)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Days a part ran out": st.column_config.NumberColumn(format="%,d"),
            "Share of demand met": st.column_config.NumberColumn(format="%.1f%%"),
            "Average stock held": st.column_config.NumberColumn(format="£ %,.0f"),
            "Orders placed": st.column_config.NumberColumn(format="%,d"),
        },
    )

    st.subheader("How the replay works")
    st.markdown(
        "- **Starting point.** Both rules start from the same stock on the first day of the test "
        "period, with no orders already on the way.\n"
        "- **Reviews.** Each part is reviewed every Monday. Orders arrive after that part's lead "
        "time, which is the same for both rules.\n"
        "- **Our model** uses the forecast from the latest review date on or before each Monday, "
        "and the same reorder arithmetic as the buyer view.\n"
        f"- **Simple rule.** Reorder when stock plus on-order falls below {config.NAIVE_REORDER_WEEKS} "
        f"weeks of average sales, and order up to that level plus {config.CYCLE_STOCK_WEEKS} weeks. "
        f"Average sales are taken over the last {config.NAIVE_LOOKBACK_WEEKS} weeks.\n"
        "- **Lost sales.** Demand that finds no stock is lost, not carried forward.\n"
        "- **Limits.** Lead times are treated as fixed, and the test covers one half-year. Real "
        "deliveries vary more than this replay allows."
    )
