"""Buyer view: what to order this week, the priority list, and a drill-down for one item."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from app import charts, data, labels
from src import config

ALL = "All"
EXPLAIN_COLUMNS = {
    "sku": "SKU",
    "description": "Description",
    "site": "Site",
    "urgency": "Urgency",
    "order_qty": "Order qty",
    "order_value": "Order value",
    "weeks_of_cover": "Weeks of cover",
    "reason": "Reason",
}


def _urgency_style(value: str) -> str:
    colour = labels.URGENCY_COLOURS.get(value, "#5B6670")
    return f"color: {colour}; font-weight: 600"


def _display_table(orders: pd.DataFrame) -> pd.DataFrame:
    table = orders[list(EXPLAIN_COLUMNS)].copy()
    table["urgency"] = table["urgency"].map(labels.URGENCY_LABELS).fillna(table["urgency"])
    return table.rename(columns=EXPLAIN_COLUMNS)


def _lead_time_note(source: str | None, weeks: float) -> str:
    if source == "erp" or source is None:
        return f"Lead time is {weeks:.1f} weeks, from the ERP system."
    if source == "po_sku":
        return (f"The ERP had no lead time for this item, so {weeks:.1f} weeks was estimated from "
                "this item's own past purchase orders.")
    if source == "po_supplier":
        return (f"The ERP had no lead time for this item, so {weeks:.1f} weeks was estimated from "
                "the supplier's past purchase orders.")
    return (f"The ERP had no lead time for this item or its history, so {weeks:.1f} weeks was "
            "estimated from the category average.")


def _data_notes(detail: dict, stock: dict) -> list[str]:
    notes = [_lead_time_note(detail.get("lead_time_source"), float(detail["lead_time_weeks"]))]
    merged = detail.get("merged_skus")
    if isinstance(merged, str) and merged.strip():
        codes = ", ".join(c.strip() for c in merged.replace(",", ";").split(";") if c.strip())
        notes.append(f"Duplicate codes merged into this item: {codes}. Their sales and stock are "
                     "counted here.")
    if stock["gap_weeks"] > 0:
        notes.append(f"{stock['gap_weeks']:,} weekly stock counts were missing and were filled in "
                     "from the week before.")
    if stock["negative_weeks"] > 0:
        notes.append(f"{stock['negative_weeks']:,} stock counts were negative (a booking error) and "
                     "were set to zero.")
    return notes


def _how_worked_out(detail: dict) -> list[str]:
    lead = float(detail["lead_time_weeks"])
    cover_weeks = math.ceil(round(lead + config.REVIEW_PERIOD_WEEKS, 9))
    expected = float(detail["mu_lt"])
    rop = float(detail["rop"])
    order_up_to = float(detail["order_up_to"])
    on_hand = float(detail["on_hand"])
    on_order = float(detail["on_order"])
    position = on_hand + on_order
    order_qty = int(detail["order_qty"])
    cycle = order_up_to - rop
    lines = [
        f"1. Lead time is {lead:.1f} weeks from order to delivery. We look {cover_weeks} weeks "
        f"ahead: the lead time plus {config.REVIEW_PERIOD_WEEKS} week between buying reviews.",
        f"2. Expected demand over those {cover_weeks} weeks: {labels.count(expected)} units.",
        f"3. Safety buffer: {labels.count(rop - expected)} units, so that the chance of running "
        f"out during the wait is about {round((1 - config.SERVICE_LEVEL) * 100)}%.",
        f"4. Reorder level: expected demand plus the safety buffer = {labels.count(rop)} units. "
        "When stock plus on order falls to this level or below, we order.",
        f"5. Cycle stock: {labels.count(cycle)} units, about {config.CYCLE_STOCK_WEEKS} weeks of "
        "average sales.",
        f"6. Order-up-to level: reorder level plus cycle stock = {labels.count(order_up_to)} units.",
        f"7. You hold {labels.count(on_hand)} units and have {labels.count(on_order)} on order: "
        f"{labels.count(position)} in total.",
    ]
    if position <= rop:
        lines.append(f"8. Order = order-up-to level minus stock plus on order, rounded up: "
                     f"{labels.count(order_up_to)} - {labels.count(position)} gives "
                     f"{labels.count(order_qty)} units.")
    else:
        lines.append("8. Stock plus on order is above the reorder level, so no order is needed "
                     "this week.")
    return lines


def _cover_text(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "No recent sales"
    return f"{float(value):.1f} weeks"


def render() -> None:
    st.title("What to order")
    st.write("The parts to order now, how many to order, and why. The most urgent items are at "
             "the top of the list.")
    if not data.require("recommendations", "forecasts_live", "demand_weekly", "item_master",
                        "stock_snapshots"):
        return

    options = data.filter_options()
    c1, c2, c3, c4, c5 = st.columns([1, 1.2, 1.1, 1.2, 1.7])
    site = c1.selectbox("Site", [ALL, *options["site"]])
    category = c2.selectbox("Category", [ALL, *options["category"]])
    urgency_label = c3.selectbox("Urgency", [ALL, *labels.URGENCY_LABELS.values()])
    class_label = c4.selectbox("Demand pattern", [ALL, *labels.CLASS_LABELS.values()])
    search = c5.text_input("Search by part number or description", placeholder="e.g. SKU-01952 or belt")

    urgency = _raw(labels.URGENCY_LABELS, urgency_label)
    sb_class = _raw(labels.CLASS_LABELS, class_label)
    filters = {
        "site": None if site == ALL else site,
        "category": None if category == ALL else category,
        "urgency": urgency,
        "sb_class": sb_class,
        "search": search,
    }

    kpi = data.kpis(**filters)
    m1, m2, m3 = st.columns(3)
    m1.metric("Orders to place this week", labels.count(kpi["orders"]))
    m2.metric("Total order value", labels.money(kpi["value"]))
    m3.metric("Items at risk (order now)", labels.count(kpi["at_risk"]),
              help="Stock plus orders already placed is at or below the reorder level, so the part "
                   "could run out before a new order arrives.")

    orders = data.order_list(**filters)
    if orders.empty:
        st.info("No items match these filters. Try widening the filters.")
        return

    download_col, _ = st.columns([1, 3])
    to_order = orders[orders["order_qty"] > 0]
    download_col.download_button(
        "Download order list (CSV)",
        data=_display_table(to_order).to_csv(index=False).encode("utf-8"),
        file_name="order_list.csv",
        mime="text/csv",
        disabled=to_order.empty,
    )

    table = _display_table(orders)
    styled = table.style.map(_urgency_style, subset=["Urgency"])
    st.dataframe(
        styled,
        hide_index=True,
        height=420,
        column_config={
            "SKU": st.column_config.TextColumn(width="small"),
            "Description": st.column_config.TextColumn(width="medium"),
            "Order qty": st.column_config.NumberColumn(format="%,d"),
            "Order value": st.column_config.NumberColumn(format="£ %,.0f"),
            "Weeks of cover": st.column_config.NumberColumn(
                format="%.1f", help="How many weeks the stock on hand lasts at the usual rate of sales."),
            "Reason": st.column_config.TextColumn(width="large"),
        },
    )

    st.subheader("Look into one item")
    labels_list = [f"{r.sku} · {r.site} · {r.description}" for r in orders.itertuples()]
    choice = st.selectbox(
        "Choose an item (the list is in priority order)",
        options=list(range(len(orders))),
        format_func=lambda i: labels_list[i],
        key="buyer_item",
    )
    _detail_panel(orders.iloc[choice])


def _detail_panel(row: pd.Series) -> None:
    sku, site = row["sku"], row["site"]
    detail = data.item_detail(sku, site)
    if detail is None:
        st.info("No detail is available for this item.")
        return
    stock = data.stock_quality(sku, site)

    st.markdown(f"**{sku}, {site}**: {detail['description']} ({detail['category']})")
    st.info(detail["reason"])

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Stock on hand", labels.count(detail["on_hand"]))
    t2.metric("On order", labels.count(detail["on_order"]))
    t3.metric("Weeks of cover", _cover_text(detail["weeks_of_cover"]))
    t4.metric("Order quantity", labels.count(detail["order_qty"]))

    end = data.latest_demand_week()
    actual = data.weekly_actuals(sku, site, end - pd.Timedelta(weeks=51), end)
    forecast = data.live_forecast(sku, site)
    st.plotly_chart(charts.demand_chart(actual, forecast), width="stretch",
                    config={"displayModeBar": False})
    st.caption("Grey line: actual weekly sales over the last 52 weeks. Green line: forecast for "
               "the next 12 weeks, with the likely range shaded.")

    with st.expander("How this was worked out"):
        for line in _how_worked_out(detail):
            st.write(line)

    with st.expander("Data notes for this item", expanded=True):
        for note in _data_notes(detail, stock):
            st.write(f"- {note}")


def _raw(mapping: dict[str, str], shown: str):
    """Map a dropdown label back to the raw value. 'All' means no filter."""
    if shown == ALL:
        return None
    for raw, label in mapping.items():
        if label == shown:
            return raw
    return None
