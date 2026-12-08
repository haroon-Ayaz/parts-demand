"""Plain-English labels and number formats shared by the pages."""
from __future__ import annotations

import math

URGENCY_LABELS = {"order now": "Order now", "order this week": "Order this week", "ok": "OK"}
URGENCY_COLOURS = {"Order now": "#B3261E", "Order this week": "#9A6700", "OK": "#5B6670"}

CLASS_LABELS = {
    "smooth": "Steady",
    "erratic": "Uneven",
    "intermittent": "Occasional",
    "lumpy": "Bulk and irregular",
    "unclassified": "Too little history",
}

FAULT_LABELS = {
    "duplicate_line": "Duplicate sales lines",
    "return_negative_qty": "Returns booked as negative sales",
    "uom_box": "Quantities in boxes of 10",
    "uom_dirty_label": "Unit labels spelt inconsistently",
    "duplicate_sku": "Same part under two codes",
    "missing_lead_time": "Missing supplier lead times",
    "snapshot_gap": "Missing weekly stock counts",
    "negative_stock": "Negative stock counts",
    "late_receipt": "Late supplier deliveries",
    "partial_delivery": "Deliveries arriving in parts",
}

TABLE_LABELS = {
    "sales_order_lines": "Sales lines",
    "stock_snapshots": "Weekly stock counts",
    "item_master": "Items",
    "purchase_orders": "Purchase orders",
}

LEAD_TIME_LABELS = {
    "erp": "From the ERP system",
    "po_sku": "Estimated from this item's purchase history",
    "po_supplier": "Estimated from the supplier's purchase history",
    "category": "Estimated from the category average",
}


def money(value) -> str:
    if value is None or _isnan(value):
        return "n/a"
    return f"£{float(value):,.0f}"


def count(value) -> str:
    if value is None or _isnan(value):
        return "n/a"
    return f"{float(value):,.0f}"


def percent(value, places: int = 1) -> str:
    if value is None or _isnan(value):
        return "n/a"
    return f"{float(value) * 100:.{places}f}%"


def _isnan(value) -> bool:
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False
