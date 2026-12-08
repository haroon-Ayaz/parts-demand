"""Pandera schemas for the raw ERP dumps (lenient) and the clean tables (strict).

Raw schemas describe what the legacy ERP emits: negative qty on returns, dirty UoM labels,
blank lead times, open POs with no receipt date. They fail only on structural breakage.

Clean schemas enforce the rules the cleaning stage promises: positive each quantities, UoM 'EA',
no duplicate keys, non-negative stock, and every SKU present in the clean item master.
"""
from __future__ import annotations

import pandera.pandas as pa

from src import config

SKU_PATTERN = r"^SKU-\d{5}$"
LEAD_TIME_SOURCES = ["erp", "po_sku", "po_supplier", "category"]

# ---------------------------------------------------------------------------
# Raw (as exported)
# ---------------------------------------------------------------------------
RAW_SALES = pa.DataFrameSchema(
    {
        "line_id": pa.Column(str, pa.Check.str_matches(r"^LN\d+$"), unique=True),
        "order_id": pa.Column(str, nullable=False),
        "line_no": pa.Column(int, pa.Check.ge(1)),
        "date": pa.Column("datetime64[ns]"),
        "customer_id": pa.Column(str, nullable=False),
        "sku": pa.Column(str, pa.Check.str_matches(SKU_PATTERN)),
        "qty": pa.Column(int),  # negative = return
        "uom": pa.Column(str),  # EA, BOX10 and dirty labels (ea, Each, 'EACH ')
        "unit_price": pa.Column(float, pa.Check.gt(0)),
        "site": pa.Column(str, pa.Check.isin(config.SITES)),
    },
    strict=False, coerce=True, name="raw_sales_order_lines",
)

RAW_ITEM_MASTER = pa.DataFrameSchema(
    {
        "sku": pa.Column(str, pa.Check.str_matches(SKU_PATTERN), unique=True),
        "description": pa.Column(str, nullable=False),
        "category": pa.Column(str, nullable=False),
        "uom": pa.Column(str, pa.Check.isin(["EA", "BOX10"])),
        "supplier_id": pa.Column(str, nullable=False),
        "lead_time_days": pa.Column(float, pa.Check.ge(0), nullable=True),  # blanks allowed
        "unit_cost": pa.Column(float, pa.Check.gt(0)),
    },
    strict=False, coerce=True, name="raw_item_master",
)

RAW_STOCK = pa.DataFrameSchema(
    {
        "date": pa.Column("datetime64[ns]"),
        "sku": pa.Column(str, pa.Check.str_matches(SKU_PATTERN)),
        "site": pa.Column(str, pa.Check.isin(config.SITES)),
        "on_hand": pa.Column(int),  # negative allowed (booking error)
    },
    strict=False, coerce=True, name="raw_stock_snapshots",
)

RAW_PURCHASE_ORDERS = pa.DataFrameSchema(
    {
        "po_id": pa.Column(str, nullable=False),
        "sku": pa.Column(str, pa.Check.str_matches(SKU_PATTERN)),
        "site": pa.Column(str, pa.Check.isin(config.SITES)),
        "supplier_id": pa.Column(str, nullable=False),
        "order_date": pa.Column("datetime64[ns]"),
        "receipt_date": pa.Column("datetime64[ns]", nullable=True),  # blank = open
        "qty_ordered": pa.Column(int, pa.Check.ge(0)),
        "qty_received": pa.Column(float, pa.Check.ge(0), nullable=True),
    },
    strict=False, coerce=True, name="raw_purchase_orders",
)

RAW_CUSTOMERS = pa.DataFrameSchema(
    {
        "customer_id": pa.Column(str, unique=True),
        "customer_type": pa.Column(str, pa.Check.isin(["dealer", "farm", "oem", "contractor"])),
        "home_site": pa.Column(str, pa.Check.isin(config.SITES)),
    },
    strict=False, coerce=True, name="raw_customers",
)

RAW_SCHEMAS = {
    "sales_order_lines": RAW_SALES,
    "item_master": RAW_ITEM_MASTER,
    "stock_snapshots": RAW_STOCK,
    "purchase_orders": RAW_PURCHASE_ORDERS,
    "customers": RAW_CUSTOMERS,
}


# ---------------------------------------------------------------------------
# Clean (strict). SKU membership depends on the clean item master, so these are built per run.
# ---------------------------------------------------------------------------
def make_clean_schemas(canonical_skus: list[str]) -> dict[str, pa.DataFrameSchema]:
    sku_check = pa.Check.isin(list(canonical_skus), error="sku not in clean item master")
    sales_cols = {
        "line_id": pa.Column(str, unique=True),
        "order_id": pa.Column(str, nullable=False),
        "line_no": pa.Column(int, pa.Check.ge(1)),
        "date": pa.Column("datetime64[ns]"),
        "customer_id": pa.Column(str, nullable=False),
        "sku": pa.Column(str, sku_check),
        "qty": pa.Column(int, pa.Check.gt(0)),
        "uom": pa.Column(str, pa.Check.eq("EA")),
        "unit_price": pa.Column(float, pa.Check.gt(0)),
        "site": pa.Column(str, pa.Check.isin(config.SITES)),
    }
    sales_key = ["order_id", "line_no", "sku", "qty", "date"]
    return {
        "sales_lines": pa.DataFrameSchema(
            sales_cols, strict=False, coerce=True, unique=sales_key, name="clean_sales_lines"),
        "returns": pa.DataFrameSchema(
            {**sales_cols, "qty": pa.Column(int, pa.Check.lt(0))},
            strict=False, coerce=True, name="clean_returns"),
        "item_master": pa.DataFrameSchema(
            {
                "sku": pa.Column(str, unique=True),
                "description": pa.Column(str, nullable=False),
                "category": pa.Column(str, nullable=False),
                "supplier_id": pa.Column(str, nullable=False),
                "lead_time_days": pa.Column(float, pa.Check.gt(0), nullable=False),
                "lead_time_source": pa.Column(str, pa.Check.isin(LEAD_TIME_SOURCES)),
                "unit_cost": pa.Column(float, pa.Check.gt(0)),
                "merged_skus": pa.Column(str, nullable=False),
            },
            strict=False, coerce=True, name="clean_item_master"),
        "stock_snapshots": pa.DataFrameSchema(
            {
                "date": pa.Column("datetime64[ns]"),
                "sku": pa.Column(str, sku_check),
                "site": pa.Column(str, pa.Check.isin(config.SITES)),
                "on_hand": pa.Column(int, pa.Check.ge(0)),
                "was_negative": pa.Column(bool),
                "was_imputed": pa.Column(bool),
            },
            strict=False, coerce=True, unique=["sku", "site", "date"], name="clean_stock_snapshots"),
        "purchase_orders": pa.DataFrameSchema(
            {
                "po_id": pa.Column(str, unique=True),
                "sku": pa.Column(str, sku_check),
                "site": pa.Column(str, pa.Check.isin(config.SITES)),
                "supplier_id": pa.Column(str, nullable=False),
                "order_date": pa.Column("datetime64[ns]"),
                "qty_ordered": pa.Column(int, pa.Check.ge(0)),
                "qty_received_total": pa.Column(float, pa.Check.ge(0)),
                "is_partial": pa.Column(bool),
                "is_late": pa.Column(bool),
                "actual_lead_days": pa.Column(float, nullable=True),
            },
            strict=False, coerce=True, name="clean_purchase_orders"),
        "demand_weekly": pa.DataFrameSchema(
            {
                "sku": pa.Column(str, sku_check),
                "site": pa.Column(str, pa.Check.isin(config.SITES)),
                "week_start": pa.Column("datetime64[ns]", pa.Check(
                    lambda s: s.dt.day_of_week == 0, error="week_start must be a Monday")),
                "qty": pa.Column(int, pa.Check.ge(0)),
            },
            strict=False, coerce=True, unique=["sku", "site", "week_start"], name="clean_demand_weekly"),
    }
