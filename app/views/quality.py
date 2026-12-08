"""Data quality view: what was wrong in the raw ERP export and how well each problem was caught."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app import charts, data, labels


def render() -> None:
    st.title("Data quality")
    st.write("The raw ERP export had many problems. This page shows what was fixed, how well each "
             "problem was caught, and how the cleaned data compares with the raw data.")
    if not data.require("cleaning_log", "cleaning_scores", "cleaning_scores_extra", "item_master",
                        "sku_map", "raw_item_master"):
        return

    st.subheader("Problems found and how well they were caught")
    scores = data.cleaning_scores()
    table = pd.DataFrame({
        "Problem": scores["fault_type"].map(labels.FAULT_LABELS).fillna(scores["fault_type"]),
        "Cases in the data": scores["n_truth"],
        "Caught": [f"{int(tp):,} of {int(n):,}" for tp, n in zip(scores["true_positives"], scores["n_truth"])],
        "Share caught": scores["recall"] * 100,
        "Fixes that were right": scores["precision"] * 100,
    }).sort_values("Cases in the data", ascending=False).reset_index(drop=True)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Cases in the data": st.column_config.NumberColumn(format="%,d"),
            "Share caught": st.column_config.NumberColumn(format="%.1f%%"),
            "Fixes that were right": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )
    st.caption("'Caught' is how many of the planted problems the cleaning rules found. 'Fixes that "
               "were right' is the share of changes made that were correct.")

    extra = dict(zip(*[data.cleaning_scores_extra()[c] for c in ("metric", "value")]))
    if "lead_time_mae_imputed_days" in extra:
        st.info(
            f"Missing lead times were estimated from purchase history. On the "
            f"{int(extra.get('lead_time_n_imputed', 0)):,} items that had them missing, the estimate "
            f"was off by {float(extra['lead_time_mae_imputed_days']):.1f} days on average."
        )

    st.subheader("Rows before and after cleaning")
    counts = data.before_after_counts()
    counts["label"] = counts["table"].map(labels.TABLE_LABELS).fillna(counts["table"])
    st.plotly_chart(charts.before_after_chart(counts), width="stretch",
                    config={"displayModeBar": False})

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Where each item's lead time came from")
        breakdown = data.lead_time_breakdown()
        breakdown["Source"] = breakdown["lead_time_source"].map(labels.LEAD_TIME_LABELS).fillna(
            breakdown["lead_time_source"])
        total = breakdown["items"].sum()
        breakdown["Share of items"] = breakdown["items"] / total * 100 if total else 0.0
        st.dataframe(
            breakdown[["Source", "items", "Share of items"]].rename(columns={"items": "Items"}),
            hide_index=True,
            width="stretch",
            column_config={
                "Items": st.column_config.NumberColumn(format="%,d"),
                "Share of items": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
    with right:
        st.subheader("Cleaning log")
        log = data.cleaning_log()
        st.dataframe(
            log[["step", "rule", "table", "rows_affected", "rows_before", "rows_after", "note"]].rename(
                columns={"step": "Step", "rule": "Rule", "table": "Table", "rows_affected": "Rows affected",
                         "rows_before": "Rows before", "rows_after": "Rows after", "note": "Note"}),
            hide_index=True,
            width="stretch",
            height=260,
            column_config={
                "Rows affected": st.column_config.NumberColumn(format="%,d"),
                "Rows before": st.column_config.NumberColumn(format="%,d"),
                "Rows after": st.column_config.NumberColumn(format="%,d"),
                "Note": st.column_config.TextColumn(width="large"),
            },
        )

    st.subheader("Items with the same part under two codes")
    st.write("Each duplicate code was merged into the item it matches. Sales and stock for the "
             "duplicate now count against the item on the left.")
    merges = data.sku_merges()
    side = merges.rename(columns={
        "category": "Category",
        "canonical_sku": "Kept code",
        "canonical_description": "Kept description",
        "duplicate_sku": "Merged code",
        "duplicate_description": "Merged description",
    })
    st.dataframe(side, hide_index=True, width="stretch")
