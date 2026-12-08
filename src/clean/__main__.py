"""Stage 1 entrypoint: ``.venv/bin/python -m src.clean``.

Loads and validates the raw ERP dumps, applies the cleaning rules in order, validates the clean
tables, and writes parquet files, ``flags.parquet`` (for scoring), ``sku_map.parquet`` and
``cleaning_log.csv``.
"""
from __future__ import annotations

import logging
import time

import pandas as pd

from src import config
from src.clean import rules
from src.clean.log import CleaningLog
from src.clean.schemas import RAW_SCHEMAS, make_clean_schemas

log = logging.getLogger("src.clean")

RAW_FILES = {
    "sales_order_lines": "sales_order_lines.csv",
    "item_master": "item_master.csv",
    "stock_snapshots": "stock_snapshots.csv",
    "purchase_orders": "purchase_orders.csv",
    "customers": "customers.csv",
}
DATE_COLS = {
    "sales_order_lines": ["date"],
    "stock_snapshots": ["date"],
    "purchase_orders": ["order_date", "receipt_date"],
}
SALES_OUT = ["line_id", "order_id", "date", "customer_id", "sku", "qty", "unit_price", "site"]


def load_raw() -> dict[str, pd.DataFrame]:
    raw = {}
    for name, fname in RAW_FILES.items():
        df = pd.read_csv(config.RAW / fname)
        for c in DATE_COLS.get(name, []):
            df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
        raw[name] = RAW_SCHEMAS[name].validate(df) if name in RAW_SCHEMAS else df
        log.info("loaded %s: %d rows", fname, len(df))
    return raw


def _write(df: pd.DataFrame, name: str) -> None:
    path = config.CLEAN / f"{name}.parquet"
    df.to_parquet(path, index=False)
    log.info("wrote %s (%d rows)", path.name, len(df))


def run() -> dict:
    t0 = time.time()
    config.ensure_dirs()
    clog = CleaningLog()
    raw = load_raw()
    sales_raw = raw["sales_order_lines"]
    item_raw = raw["item_master"]
    stock_raw = raw["stock_snapshots"]
    pos_raw = raw["purchase_orders"]
    flags_all: list[tuple[str, str]] = []

    def take(flags: rules.Flags) -> None:
        for ft, keys in flags.items():
            flags_all.extend((ft, k) for k in keys)

    len(sales_raw)

    # 2. duplicate lines (on raw qty: a copy is identical to its original before UoM conversion)
    n_before = len(sales_raw)
    sales, f = rules.dedupe_lines(sales_raw)
    take(f)
    clog.add("2", "duplicate_line", "sales_order_lines", len(f["duplicate_line"]), n_before, len(sales),
             f["duplicate_line"], "key (order_id, line_no, sku, qty, date); keep lowest line_id")

    # 1. UoM labels and BOX10 conversion (on surviving lines only)
    n_before = len(sales)
    sales, f = rules.normalise_uom(sales)
    take(f)
    clog.add("1", "uom_dirty_label", "sales_order_lines", len(f["uom_dirty_label"]),
             n_before, len(sales), f["uom_dirty_label"], "label not already 'EA'/'BOX10' (e.g. ea, Each)")
    clog.add("1", "uom_box", "sales_order_lines", len(f["uom_box"]), n_before, len(sales),
             f["uom_box"], "BOX10 qty x10, uom set to EA; unit_price already per each")

    # 3. returns
    n_before = len(sales)
    (sales, returns), f = rules.split_returns(sales)
    take(f)
    n_zero = int((sales.qty == 0).sum())
    clog.add("3", "return_negative_qty", "sales_order_lines", len(returns), n_before, len(sales),
             f["return_negative_qty"], "qty < 0 moved to returns; not demand")
    clog.add("3", "zero_qty", "sales_order_lines", n_zero, n_before, len(sales), (),
             "qty == 0 lines are dropped from demand (none expected)")

    # 6. stock: clip negatives and fill weekly gaps (raw SKU keys, before duplicate merge)
    stock_fixed, f = rules.fix_stock(stock_raw)
    take(f)
    clog.add("6", "negative_stock", "stock_snapshots", len(f["negative_stock"]), len(stock_raw),
             len(stock_fixed), f["negative_stock"], "on_hand < 0 set to 0, was_negative=True")
    clog.add("6", "snapshot_gap", "stock_snapshots", len(f["snapshot_gap"]), len(stock_raw),
             len(stock_fixed), f["snapshot_gap"], "missing Monday inside series range, forward-filled")

    # 4. duplicate SKUs
    n_item_before = len(item_raw)
    tables, f, mapping = rules.merge_duplicate_skus(item_raw, sales, returns, stock_fixed, pos_raw)
    take(f)
    sku_map = tables["pairs"]
    n_sales_remapped = int(sales["sku"].isin(mapping.keys()).sum())
    n_stock_remapped = int(stock_fixed["sku"].isin(mapping.keys()).sum())
    n_pos_remapped = int(pos_raw["sku"].isin(mapping.keys()).sum())
    clog.add("4", "duplicate_sku", "item_master", len(mapping), n_item_before, len(tables["item_master"]),
             f["duplicate_sku"], "duplicate rows dropped; merged_skus lists them")
    clog.add("4", "remap_sku", "sales_order_lines", n_sales_remapped, len(sales), len(tables["sales"]),
             [k for k in sales["sku"][sales["sku"].isin(mapping.keys())].unique()],
             "sales lines remapped duplicate -> canonical")
    clog.add("4", "remap_sku", "stock_snapshots", n_stock_remapped, len(stock_fixed), len(tables["stock"]),
             [], "on_hand summed per (sku, site, date) after remap")
    clog.add("4", "remap_sku", "purchase_orders", n_pos_remapped, len(pos_raw), len(tables["pos"]), [],
             "PO sku remapped duplicate -> canonical")

    # 5. lead times
    n_before = len(tables["item_master"])
    item_clean, f = rules.impute_lead_times(tables["item_master"], tables["pos"])
    take(f)
    src_counts = item_clean["lead_time_source"].value_counts().to_dict()
    clog.add("5", "missing_lead_time", "item_master", len(f["missing_lead_time"]), n_before,
             len(item_clean), f["missing_lead_time"],
             "imputed from PO history before TEST_START: sku median, supplier, category; sources " +
             ", ".join(f"{k}={v}" for k, v in sorted(src_counts.items())))

    # 7. POs
    n_pos_before = len(tables["pos"])
    pos_clean, f = rules.collapse_pos(tables["pos"], item_clean)
    take(f)
    clog.add("7", "partial_delivery", "purchase_orders", len(f["partial_delivery"]), n_pos_before,
             len(pos_clean), f["partial_delivery"], "2+ receipt rows collapsed to one PO row")
    clog.add("7", "late_receipt", "purchase_orders", len(f["late_receipt"]), n_pos_before, len(pos_clean),
             f["late_receipt"],
             f"first receipt > order + item lead time + {rules.LATE_GRACE_DAYS} days")

    # Demand
    sales_m = tables["sales"]
    demand = rules.build_demand_weekly(sales_m)
    clog.add("demand", "weekly_grid", "demand_weekly", len(demand), len(sales_m), len(demand), (),
             "sales by (sku, site, Monday) with zeros from first sale week to END_DATE week")

    # Validate clean tables
    canonical = item_clean["sku"].tolist()
    schemas = make_clean_schemas(canonical)
    sales_out = schemas["sales_lines"].validate(sales_m)[SALES_OUT + ["line_no", "uom"]]
    returns_out = schemas["returns"].validate(tables["returns"])[SALES_OUT]
    item_out = schemas["item_master"].validate(item_clean)
    stock_out = schemas["stock_snapshots"].validate(tables["stock"])
    pos_out = schemas["purchase_orders"].validate(pos_clean)
    demand_out = schemas["demand_weekly"].validate(demand)

    _write(sales_out[SALES_OUT], "sales_lines")
    _write(returns_out, "returns")
    _write(item_out, "item_master")
    _write(stock_out, "stock_snapshots")
    _write(pos_out, "purchase_orders")
    _write(demand_out, "demand_weekly")
    sku_map.to_parquet(config.CLEAN / "sku_map.parquet", index=False)

    flags = pd.DataFrame(flags_all, columns=["fault_type", "key"])
    flags.to_parquet(config.CLEAN / "flags.parquet", index=False)
    clog.write(config.CLEAN / "cleaning_log.csv")

    elapsed = time.time() - t0
    summary = {
        "elapsed_s": round(elapsed, 1),
        "sales_lines_out": len(sales_out),
        "returns_out": len(returns_out),
        "item_master_out": len(item_out),
        "stock_out": len(stock_out),
        "pos_out": len(pos_out),
        "demand_rows": len(demand_out),
        "flags": flags.groupby("fault_type").size().to_dict(),
    }
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = run()
    print(f"clean done in {s['elapsed_s']}s")
    for k in ["sales_lines_out", "returns_out", "item_master_out", "stock_out", "pos_out", "demand_rows"]:
        print(f"  {k}: {s[k]:,}")
    print("  flags by fault type:")
    for k, v in s["flags"].items():
        print(f"    {k}: {v:,}")
    print(f"  log: {config.CLEAN / 'cleaning_log.csv'}")


if __name__ == "__main__":
    main()
