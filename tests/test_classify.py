"""Stage 2 tests on hand-made series. No dependence on the full data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import classify, config
from src.clean import rules

WEEKS = pd.date_range("2024-01-01", periods=30, freq="W-MON")


def _series(sku: str, qty: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"sku": sku, "site": "GB-NORTH", "week_start": WEEKS, "qty": qty})


def _classify_one(sku: str, qty: list[float]) -> str:
    demand = _series(sku, qty)
    rev = pd.DataFrame({"sku": [sku], "site": ["GB-NORTH"], "revenue": [1.0]})
    return classify.classify_series(demand, rev)["sb_class"].iloc[0]


def test_sb_class_smooth():
    # every week sells, sizes vary little: ADI 1, CV^2 ~0.04
    assert _classify_one("S", [4, 6] * 15) == "smooth"


def test_sb_class_erratic():
    # every week sells, sizes vary a lot: ADI 1, CV^2 ~0.82
    assert _classify_one("E", [1, 20] * 15) == "erratic"


def test_sb_class_intermittent():
    # a sale every 4th week, always 2 units: ADI 4, CV^2 0
    qty = [2 if i % 4 == 0 else 0 for i in range(30)]
    assert _classify_one("I", qty) == "intermittent"


def test_sb_class_lumpy():
    # a sale every 4th week, sizes 1 and 30: ADI 4, CV^2 ~0.87
    qty = [0] * 30
    for k, i in enumerate(range(0, 30, 4)):
        qty[i] = 1 if k % 2 == 0 else 30
    assert _classify_one("L", qty) == "lumpy"


def test_single_nonzero_week_is_lumpy_by_rule():
    qty = [0] * 29 + [7]
    out = classify.classify_series(_series("X", qty),
                                   pd.DataFrame({"sku": ["X"], "site": ["GB-NORTH"], "revenue": [7.0]}))
    assert out["sb_class"].iloc[0] == "lumpy"
    assert np.isnan(out["cv2"].iloc[0])


def test_abc_thresholds_on_revenue_share():
    sku_rev = pd.DataFrame({"sku": ["A1", "A2", "B1", "C1"], "revenue": [70.0, 15.0, 10.0, 5.0]})
    series = pd.DataFrame({"sku": ["A1", "A2", "B1", "C1"], "site": ["GB-NORTH"] * 4})
    abc = classify._abc(sku_rev, series)
    # cumulative share before each SKU: 0 (A), 0.70 (A, < 80%), 0.85 (B, < 95%), 0.95 (C, not < 95%)
    assert list(abc) == ["A", "A", "B", "C"]


def test_classes_backtest_ignores_data_from_test_period():
    rng = np.random.default_rng(config.SEED)
    weeks = pd.date_range("2023-01-02", config.END_DATE, freq="W-MON")
    sales_rows = []
    for sku in ["S1", "S2", "S3"]:
        for w in weeks:
            q = int(rng.poisson(1.0))
            if q:
                sales_rows.append({"date": w + pd.Timedelta(days=2), "sku": sku, "site": "GB-NORTH",
                                   "qty": q, "unit_price": 3.0})
    sales = pd.DataFrame(sales_rows).astype({"date": "datetime64[ns]"})
    demand = rules.build_demand_weekly(sales)

    base = classify.build_classes(demand, sales, config.TEST_START)

    # change everything from TEST_START on: demand and sales
    later = demand["week_start"] >= config.TEST_START
    tampered_demand = demand.assign(qty=demand["qty"].where(~later, 999))
    later_sales = sales["date"] >= config.TEST_START
    tampered_sales = sales.assign(qty=sales["qty"].where(~later_sales, 500))
    changed = classify.build_classes(tampered_demand, tampered_sales, config.TEST_START)

    pd.testing.assert_frame_equal(base.reset_index(drop=True), changed.reset_index(drop=True))
    # the live view does see the tampered weeks
    live_before = classify.build_classes(demand, sales, None)
    live_after = classify.build_classes(tampered_demand, tampered_sales, None)
    assert not live_before["revenue"].equals(live_after["revenue"])
