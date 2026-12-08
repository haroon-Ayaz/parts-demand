"""Dashboard tests: every page renders against the stub outputs, and the data layer returns
the expected columns. Skips when the stub or the cleaned data has not been built."""
from __future__ import annotations

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config

ROOT = config.ROOT
STUB = ROOT / "artefacts" / "_stub"
APP = ROOT / "app" / "dashboard.py"
CLEAN_FILES = [
    config.CLEAN / "demand_weekly.parquet",
    config.CLEAN / "item_master.parquet",
    config.CLEAN / "stock_snapshots.parquet",
    config.CLEAN / "sku_map.parquet",
    config.CLEAN / "cleaning_log.csv",
    config.RESULTS / "cleaning_scores.csv",
    config.RESULTS / "cleaning_scores_extra.csv",
    config.RAW / "item_master.csv",
]
STUB_FILES = [
    STUB / "recommendations_live.parquet",
    STUB / "forecasts_live.parquet",
    STUB / "forecasts_backtest.parquet",
    STUB / "results" / "backtest_headline.json",
    STUB / "results" / "backtest_frontier.csv",
    STUB / "results" / "backtest_by_class.csv",
]


def _skip_unless_built() -> None:
    absent = [str(p) for p in CLEAN_FILES + STUB_FILES if not p.exists()]
    if absent:
        pytest.skip("test data not built: " + ", ".join(absent))


@pytest.fixture
def stub_env(monkeypatch):
    _skip_unless_built()
    monkeypatch.setenv("PARTS_DEMAND_ARTEFACTS_DIR", str(STUB))
    return STUB


def _page(module: str, func: str = "render") -> AppTest:
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        f"from app.views import {module} as view\n"
        f"view.{func}()\n"
    )
    return AppTest.from_string(code, default_timeout=60).run()


def _metric_labels(at: AppTest) -> list[str]:
    return [m.label for m in at.metric]


# ---------------------------------------------------------------------------
# Pages render
# ---------------------------------------------------------------------------
def test_dashboard_opens_on_buyer_view_with_headline_tiles(stub_env):
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    labels_ = _metric_labels(at)
    assert "Orders to place this week" in labels_
    assert "Total order value" in labels_
    assert "Items at risk (order now)" in labels_
    assert len(at.dataframe) >= 1
    assert len(at.get("plotly_chart")) == 1


def test_buyer_site_filter_narrows_orders(stub_env):
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    before = int(at.metric[0].value.replace(",", ""))
    at.selectbox[0].set_value("GB-NORTH").run()
    assert not at.exception
    after = int(at.metric[0].value.replace(",", ""))
    assert 0 < after < before


def test_forecasts_page_renders_chart(stub_env):
    at = _page("forecasts")
    assert not at.exception
    assert len(at.get("plotly_chart")) == 1


def test_backtest_page_shows_three_headline_tiles(stub_env):
    at = _page("backtest")
    assert not at.exception
    assert len(at.metric) == 3
    assert len(at.get("plotly_chart")) == 1
    assert len(at.dataframe) >= 1


def test_quality_page_renders_tables_and_chart(stub_env):
    at = _page("quality")
    assert not at.exception
    assert len(at.dataframe) >= 3
    assert len(at.get("plotly_chart")) == 1


def test_missing_outputs_show_friendly_message(monkeypatch, tmp_path):
    _skip_unless_built()
    monkeypatch.setenv("PARTS_DEMAND_ARTEFACTS_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    text = " ".join(i.value for i in at.info)
    assert "make recommend" in text and "make forecast" in text
    backtest = _page("backtest")
    assert not backtest.exception
    assert any("make backtest" in i.value for i in backtest.info)


# ---------------------------------------------------------------------------
# Data layer
# ---------------------------------------------------------------------------
def test_order_list_columns_and_priority_order(stub_env):
    from app import data

    orders = data.order_list()
    expected = {"sku", "site", "description", "urgency", "order_qty", "order_value",
                "weeks_of_cover", "reason", "priority_score", "sb_class"}
    assert expected <= set(orders.columns)
    assert len(orders) == 6000
    assert orders["urgency"].iloc[0] == "order now"
    ranks = orders["urgency"].map({"order now": 0, "order this week": 1, "ok": 2})
    assert ranks.is_monotonic_increasing


def test_kpis_agree_with_order_list(stub_env):
    from app import data

    orders = data.order_list(site="IE-EAST")
    kpi = data.kpis(site="IE-EAST")
    assert kpi["orders"] == int((orders["order_qty"] > 0).sum())
    assert kpi["at_risk"] == int((orders["urgency"] == "order now").sum())
    assert kpi["value"] == pytest.approx(float(orders["order_value"].sum()), rel=1e-9)


def test_weekly_actuals_span_52_weeks(stub_env):
    from app import data

    end = data.latest_demand_week()
    first = data.order_list().iloc[0]
    actual = data.weekly_actuals(first["sku"], first["site"], end - pd.Timedelta(weeks=51), end)
    assert list(actual.columns) == ["week_start", "qty"]
    assert 0 < len(actual) <= 52
    assert actual["week_start"].is_monotonic_increasing


def test_item_detail_has_policy_arithmetic(stub_env):
    from app import data

    first = data.order_list().iloc[0]
    detail = data.item_detail(first["sku"], first["site"])
    assert detail is not None
    for key in ("lead_time_weeks", "mu_lt", "rop", "order_up_to", "on_hand", "on_order",
                "order_qty", "lead_time_source", "reason"):
        assert key in detail
    assert detail["rop"] >= detail["mu_lt"] >= 0


def test_forecast_band_is_ordered(stub_env):
    from app import data

    origin = data.backtest_origins()[0]
    model = data.backtest_models(origin)[0]
    series = data.series_list().iloc[0]
    fc = data.backtest_forecast(series["sku"], series["site"], origin, model)
    assert not fc.empty
    assert list(fc.columns) == ["week_start", "h", "p10", "p50", "p90"]
    assert (fc["p10"] <= fc["p50"]).all() and (fc["p50"] <= fc["p90"]).all()
    assert (fc["p10"] >= 0).all()


def test_headline_and_frontier_columns(stub_env):
    from app import data

    headline = data.headline()
    for key in ("stockout_days_model", "stockout_days_naive", "stockout_reduction_pct",
                "fill_rate_model", "fill_rate_naive", "avg_stock_value_model"):
        assert key in headline
    frontier = data.results_table("backtest_frontier")
    assert {"policy", "param", "param_name", "fill_rate", "avg_stock_value"} <= set(frontier.columns)


def test_before_after_counts_shrink_sales(stub_env):
    _skip_unless_built()
    from app import data

    counts = data.before_after_counts().set_index("table")
    assert counts.loc["sales_order_lines", "before"] >= counts.loc["sales_order_lines", "after"]
    assert {"before", "after"} <= set(counts.columns)


def test_sku_merges_and_lead_time_breakdown(stub_env):
    from app import data

    merges = data.sku_merges()
    assert {"canonical_sku", "duplicate_sku", "canonical_description", "duplicate_description"} <= set(
        merges.columns)
    assert len(merges) == 40
    breakdown = data.lead_time_breakdown()
    assert breakdown["items"].sum() == 2000
