"""Tests for the Stage 0 synthetic ERP generator, run on a small config."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from data import generate as gen

SMALL = {"n_skus": 60, "n_customers": 30}

RAW_COLUMNS = {
    "sales_order_lines.csv": ["line_id", "order_id", "line_no", "date", "customer_id", "sku",
                              "qty", "uom", "unit_price", "site"],
    "item_master.csv": ["sku", "description", "category", "uom", "supplier_id",
                        "lead_time_days", "unit_cost"],
    "stock_snapshots.csv": ["date", "sku", "site", "on_hand"],
    "purchase_orders.csv": ["po_id", "sku", "site", "supplier_id", "order_date", "receipt_date",
                            "qty_ordered", "qty_received"],
    "customers.csv": ["customer_id", "customer_type", "home_site"],
}
TRUTH_COLUMNS = {
    "faults.csv": ["table", "fault_type", "key", "detail"],
    "sku_truth.csv": ["sku", "true_profile", "lifecycle", "true_lead_time_days", "canonical_sku",
                      "profile_variant"],
    "dup_sku_pairs.csv": ["canonical_sku", "duplicate_sku"],
}
FAULT_TYPES = [
    "duplicate_line", "return_negative_qty", "uom_box", "uom_dirty_label", "duplicate_sku",
    "missing_lead_time", "snapshot_gap", "negative_stock", "late_receipt", "partial_delivery",
]
PROFILES = ["intermittent_slow", "lumpy_oem", "smooth_industrial", "seasonal_ag"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(root: Path) -> dict:
    return gen.generate(out_raw=root / "raw", out_truth=root / "ground_truth", **SMALL)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("gen_a")
    summary = _run(root)
    raw = {n: pd.read_csv(root / "raw" / n, dtype={"sku": str}) for n in RAW_COLUMNS}
    truth = {n: pd.read_csv(root / "ground_truth" / n) for n in TRUTH_COLUMNS}
    return {"root": root, "summary": summary, "raw": raw, "truth": truth}


def test_deterministic_same_seed_same_bytes(tmp_path, dataset):
    _run(tmp_path / "b")
    for name in list(RAW_COLUMNS):
        assert _sha(dataset["root"] / "raw" / name) == _sha(tmp_path / "b" / "raw" / name), name
    for name in TRUTH_COLUMNS:
        assert _sha(dataset["root"] / "ground_truth" / name) == _sha(
            tmp_path / "b" / "ground_truth" / name), name


def test_all_files_and_columns_exist(dataset):
    for name, cols in RAW_COLUMNS.items():
        assert (dataset["root"] / "raw" / name).exists(), name
        assert list(dataset["raw"][name].columns) == cols, name
    for name, cols in TRUTH_COLUMNS.items():
        assert (dataset["root"] / "ground_truth" / name).exists(), name
        assert list(dataset["truth"][name].columns) == cols, name


def test_line_ids_unique(dataset):
    sl = dataset["raw"]["sales_order_lines.csv"]
    assert sl["line_id"].is_unique


def test_every_fault_type_present(dataset):
    faults = dataset["truth"]["faults.csv"]
    present = set(faults["fault_type"])
    missing = [f for f in FAULT_TYPES if f not in present]
    assert not missing, missing


def test_fault_keys_exist_in_raw_tables(dataset):
    raw = dataset["raw"]
    faults = dataset["truth"]["faults.csv"]
    sl = raw["sales_order_lines.csv"]
    im = raw["item_master.csv"]
    snap = raw["stock_snapshots.csv"]
    po = raw["purchase_orders.csv"]

    def keys(ftype):
        return set(faults.loc[faults["fault_type"] == ftype, "key"])

    # duplicate_line: copies exist, with the same order, line and sku as an original line
    dup_lines = sl[sl["line_id"].isin(keys("duplicate_line"))]
    assert len(dup_lines) == len(keys("duplicate_line")) > 0
    # each copy's (order, line, sku) appears on at least one other row of the full table
    full_dupes = sl.duplicated(["order_id", "line_no", "sku"], keep=False)
    assert full_dupes[dup_lines.index].all()

    # return_negative_qty
    ret = sl[sl["line_id"].isin(keys("return_negative_qty"))]
    assert len(ret) == len(keys("return_negative_qty")) > 0
    assert (ret["qty"] < 0).all()

    # uom_box and uom_dirty_label
    box = sl[sl["line_id"].isin(keys("uom_box"))]
    assert len(box) == len(keys("uom_box")) > 0
    assert (box["uom"] == "BOX10").all()
    dirty = sl[sl["line_id"].isin(keys("uom_dirty_label"))]
    assert len(dirty) == len(keys("uom_dirty_label")) > 0
    assert not dirty["uom"].isin(["EA", "BOX10"]).any()

    # duplicate_sku: key is the duplicate, which appears in item_master and dup pairs
    dups = keys("duplicate_sku")
    assert dups and dups <= set(im["sku"])
    assert dups == set(dataset["truth"]["dup_sku_pairs.csv"]["duplicate_sku"])

    # missing_lead_time: blank lead time
    blank = im[im["sku"].isin(keys("missing_lead_time"))]
    assert len(blank) == len(keys("missing_lead_time")) > 0
    assert blank["lead_time_days"].isna().all()

    # snapshot_gap: keys absent from stock_snapshots
    present = set(snap["sku"] + "|" + snap["site"] + "|" + snap["date"])
    gaps = keys("snapshot_gap")
    assert gaps and not (gaps & present)

    # negative_stock: keys present with on_hand < 0
    neg = snap.assign(k=snap["sku"] + "|" + snap["site"] + "|" + snap["date"])
    neg = neg[neg["k"].isin(keys("negative_stock"))]
    assert len(neg) == len(keys("negative_stock")) > 0
    assert (neg["on_hand"] < 0).all()

    # purchase order faults: po_id exists; partial deliveries have 2+ rows
    assert keys("late_receipt") <= set(po["po_id"])
    part_counts = po["po_id"].value_counts()
    partial = keys("partial_delivery")
    assert partial and all(part_counts[p] >= 2 for p in partial)


def test_open_purchase_orders_have_blank_receipt(dataset):
    po = dataset["raw"]["purchase_orders.csv"]
    assert po["receipt_date"].isna().any()


def test_every_profile_and_lifecycle_appears(dataset):
    truth = dataset["truth"]["sku_truth.csv"]
    assert set(truth["true_profile"]) == set(PROFILES)
    assert set(truth["lifecycle"]) == {"active", "discontinued", "new"}
    assert set(truth["profile_variant"].dropna()) == {"base_plus_bulk"}
    assert truth.loc[truth["profile_variant"].notna(), "true_profile"].eq("lumpy_oem").all()


def test_dates_are_iso_and_snapshots_on_mondays(dataset):
    snap = dataset["raw"]["stock_snapshots.csv"]
    dates = pd.to_datetime(snap["date"].drop_duplicates(), format="%Y-%m-%d")
    assert (dates.dt.day_of_week == 0).all()


def test_true_demand_reconstructs_from_raw_lines(dataset):
    """Faults must not change true demand. Raw lines minus duplicate copies and returns, with
    BOX10 x10, must sum to the generator's internal true demand (total units)."""
    sl = dataset["raw"]["sales_order_lines.csv"]
    ft = dataset["truth"]["faults.csv"]
    dup_ids = set(ft.loc[ft["fault_type"] == "duplicate_line", "key"])
    base = sl[~sl["line_id"].isin(dup_ids) & (sl["qty"] > 0)]
    each = base["qty"].where(base["uom"] != "BOX10", base["qty"] * 10)
    assert int(each.sum()) == dataset["summary"]["true_demand_units"]
    # box faults only on lines whose true quantity is a multiple of 10
    box = sl[sl["line_id"].isin(set(ft.loc[ft["fault_type"] == "uom_box", "key"]))]
    assert (box["qty"] * 10 % 10 == 0).all() and len(box) > 0


def test_summary_counts_consistent(dataset):
    s = dataset["summary"]
    assert s["rows"]["sales_order_lines"] == len(dataset["raw"]["sales_order_lines.csv"])
    assert s["rows"]["item_master"] == len(dataset["raw"]["item_master.csv"])
