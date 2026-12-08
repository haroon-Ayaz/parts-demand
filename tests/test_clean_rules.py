"""One test per cleaning rule, each on a small hand-built frame that contains the seeded fault."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.clean import rules


def _lines(rows: list[dict]) -> pd.DataFrame:
    base = {"order_id": "SO1", "line_no": 1, "customer_id": "C1", "unit_price": 10.0, "site": "GB-NORTH",
            "date": pd.Timestamp("2024-03-04")}
    return pd.DataFrame([{**base, **r} for r in rows]).assign(date=lambda d: pd.to_datetime(d["date"]))


def test_normalise_uom_flags_dirty_labels_and_converts_boxes():
    lines = _lines([
        {"line_id": "L1", "sku": "S1", "qty": 2, "uom": "EA"},
        {"line_id": "L2", "sku": "S1", "qty": 3, "uom": "ea"},
        {"line_id": "L3", "sku": "S1", "qty": 1, "uom": "Each"},
        {"line_id": "L4", "sku": "S1", "qty": 4, "uom": "EACH "},
        {"line_id": "L5", "sku": "S1", "qty": 3, "uom": "BOX10"},
    ])
    out, flags = rules.normalise_uom(lines)
    assert out["uom"].tolist() == ["EA"] * 5
    assert out["qty"].tolist() == [2, 3, 1, 4, 30]  # BOX10 qty 3 becomes 30 each
    assert flags["uom_box"] == ["L5"]
    assert sorted(flags["uom_dirty_label"]) == ["L2", "L3", "L4"]
    assert out["unit_price"].tolist() == [10.0] * 5  # price already per each, unchanged


def test_dedupe_lines_keeps_lowest_line_id():
    lines = _lines([
        {"line_id": "L2", "sku": "S1", "qty": 5, "uom": "EA"},
        {"line_id": "L1", "sku": "S1", "qty": 5, "uom": "EA"},  # same key, lower id: kept
        {"line_id": "L3", "sku": "S2", "qty": 5, "uom": "EA"},  # different sku: kept
    ])
    out, flags = rules.dedupe_lines(lines)
    assert sorted(out["line_id"]) == ["L1", "L3"]
    assert flags["duplicate_line"] == ["L2"]


def test_split_returns_moves_negative_qty_out_of_demand():
    lines = _lines([
        {"line_id": "L1", "sku": "S1", "qty": 4, "uom": "EA"},
        {"line_id": "L2", "sku": "S1", "qty": -3, "uom": "EA"},
    ])
    (sales, returns), flags = rules.split_returns(lines)
    assert sales["line_id"].tolist() == ["L1"]
    assert returns["line_id"].tolist() == ["L2"]
    assert flags["return_negative_qty"] == ["L2"]


def test_merge_duplicate_skus_merges_reworded_pair_and_rejects_size_near_miss():
    item = pd.DataFrame({
        "sku": ["SKU-00001", "SKU-00002", "SKU-00003"],
        "description": ["Hydraulic Hose 1/2in 2m", 'HYD HOSE 1/2" X 2M', 'HYD HOSE 3/4" X 2M'],
        "category": ["hydraulic hoses"] * 3,
        "unit_cost": [10.0, 10.0, 10.0],
        "lead_time_days": [20.0, 20.0, 20.0],
    })
    # SKU-00001 has the longer sales history, so it is canonical
    dates = pd.date_range("2024-01-01", periods=5, freq="W-MON")
    sales = pd.DataFrame({
        "line_id": [f"L{i}" for i in range(7)],
        "sku": ["SKU-00001"] * 5 + ["SKU-00002"] * 2,
        "date": list(dates) + list(dates[:2]),
    })
    pairs, mapping = rules.find_duplicate_skus(item, sales)
    assert mapping == {"SKU-00002": "SKU-00001"}
    assert "SKU-00003" not in mapping and "SKU-00003" not in pairs["duplicate_sku"].tolist()


def test_impute_lead_times_uses_po_sku_then_supplier_history():
    item = pd.DataFrame({
        "sku": ["SKU-A", "SKU-B", "SKU-C"],
        "category": ["bearings"] * 3,
        "supplier_id": ["SUP-1", "SUP-1", "SUP-2"],
        "lead_time_days": [np.nan, np.nan, 12.0],
    })
    # PO history before TEST_START. SKU-A has none; SKU-B has 30 days.
    pos = pd.DataFrame({
        "po_id": ["P1", "P2", "P3"],
        "sku": ["SKU-B", "SKU-C", "SKU-C"],
        "supplier_id": ["SUP-1", "SUP-2", "SUP-2"],
        "order_date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-02-01"]),
        "receipt_date": pd.to_datetime(["2024-01-31", "2024-01-13", "2024-02-13"]),
    })
    out, flags = rules.impute_lead_times(item, pos, cutoff=config.TEST_START)
    got = dict(zip(out["sku"], zip(out["lead_time_days"], out["lead_time_source"])))
    assert got["SKU-B"] == (30.0, "po_sku")
    assert got["SKU-A"] == (30.0, "po_supplier")  # no own history; SUP-1's history median is 30
    assert got["SKU-C"] == (12.0, "erp")
    assert sorted(flags["missing_lead_time"]) == ["SKU-A", "SKU-B"]


def test_fix_stock_clips_negatives_and_fills_weekly_gap():
    stock = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-22", "2024-01-29"]),
        "sku": ["S1"] * 4,
        "site": ["GB-NORTH"] * 4,
        "on_hand": [5, -2, 3, 4],
    })
    out, flags = rules.fix_stock(stock)
    assert len(out) == 5  # 2024-01-15 restored
    row = out.set_index("date")
    assert row.loc[pd.Timestamp("2024-01-08"), "on_hand"] == 0
    assert bool(row.loc[pd.Timestamp("2024-01-08"), "was_negative"])
    assert bool(row.loc[pd.Timestamp("2024-01-15"), "was_imputed"])
    assert row.loc[pd.Timestamp("2024-01-15"), "on_hand"] == 0  # forward-filled from the clipped value
    assert flags["negative_stock"] == ["S1|GB-NORTH|2024-01-08"]
    assert flags["snapshot_gap"] == ["S1|GB-NORTH|2024-01-15"]


def test_collapse_pos_marks_partial_and_late_receipts():
    item = pd.DataFrame({"sku": ["S1"], "lead_time_days": [20.0]})
    pos = pd.DataFrame({
        "po_id": ["P1", "P1", "P2"],
        "sku": ["S1", "S1", "S1"],
        "site": ["GB-NORTH"] * 3,
        "supplier_id": ["SUP-1"] * 3,
        "order_date": pd.to_datetime(["2024-01-01"] * 3),
        "receipt_date": pd.to_datetime(["2024-01-20", "2024-02-10", "2024-03-01"]),
        "qty_ordered": [10, 10, 5],
        "qty_received": [5.0, 5.0, 5.0],
    })
    out, flags = rules.collapse_pos(pos, item)
    assert len(out) == 2
    p1 = out.set_index("po_id").loc["P1"]
    assert p1["qty_received_total"] == 10
    assert bool(p1["is_partial"])
    assert p1["actual_lead_days"] == 19  # first receipt - order
    assert not bool(p1["is_late"])
    assert flags["partial_delivery"] == ["P1"]
    assert flags["late_receipt"] == ["P2"]  # 60 days > 20 + 14 grace
