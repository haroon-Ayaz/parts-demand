"""All data access for the dashboard.

Every query runs in DuckDB (an in-memory database) directly over the parquet and CSV files.
Pages call the functions in this module and never open files themselves.

Set PARTS_DEMAND_ARTEFACTS_DIR to point the forecast and recommendation files, and their
results/ folder, somewhere else (for example artefacts/_stub during development). The clean
data and the cleaning results always come from the real project paths.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

from src import config

ENV_VAR = "PARTS_DEMAND_ARTEFACTS_DIR"
UNCLASSIFIED = "unclassified"  # stands in for a NULL sb_class (too little history)


# ---------------------------------------------------------------------------
# File locations
# ---------------------------------------------------------------------------
def artefacts_dir() -> Path:
    raw = os.environ.get(ENV_VAR, "").strip()
    if not raw:
        return config.ARTEFACTS
    path = Path(raw).expanduser()
    return path if path.is_absolute() else config.ROOT / path


def results_dir() -> Path:
    if not os.environ.get(ENV_VAR, "").strip():
        return config.RESULTS
    return artefacts_dir() / "results"


def source_paths() -> dict[str, Path]:
    a, r = artefacts_dir(), results_dir()
    return {
        # Stage 3 and 4 outputs (change with PARTS_DEMAND_ARTEFACTS_DIR)
        "recommendations": a / "recommendations_live.parquet",
        "forecasts_live": a / "forecasts_live.parquet",
        "forecasts_backtest": a / "forecasts_backtest.parquet",
        "forecast_metrics": r / "forecast_metrics_by_class.csv",
        "routing": r / "routing.csv",
        # Stage 5 outputs
        "backtest_headline": r / "backtest_headline.json",
        "backtest_frontier": r / "backtest_frontier.csv",
        "backtest_by_class": r / "backtest_by_class.csv",
        # Clean data and cleaning results (always the real project paths)
        "demand_weekly": config.CLEAN / "demand_weekly.parquet",
        "item_master": config.CLEAN / "item_master.parquet",
        "stock_snapshots": config.CLEAN / "stock_snapshots.parquet",
        "sku_map": config.CLEAN / "sku_map.parquet",
        "cleaning_log": config.CLEAN / "cleaning_log.csv",
        "cleaning_scores": config.RESULTS / "cleaning_scores.csv",
        "cleaning_scores_extra": config.RESULTS / "cleaning_scores_extra.csv",
        "raw_item_master": config.RAW / "item_master.csv",
    }


MAKE_TARGET = {
    "recommendations": "make recommend",
    "forecasts_live": "make forecast",
    "forecasts_backtest": "make forecast",
    "forecast_metrics": "make forecast",
    "routing": "make forecast",
    "backtest_headline": "make backtest",
    "backtest_frontier": "make backtest",
    "backtest_by_class": "make backtest",
    "demand_weekly": "make clean",
    "item_master": "make clean",
    "stock_snapshots": "make clean",
    "sku_map": "make clean",
    "cleaning_log": "make clean",
    "cleaning_scores": "make clean",
    "cleaning_scores_extra": "make clean",
    "raw_item_master": "make data",
}


def missing(*names: str) -> list[str]:
    paths = source_paths()
    return [n for n in names if not paths[n].exists()]


def require(*names: str) -> bool:
    """Return True when every named file exists; otherwise show a plain message and return False."""
    gone = missing(*names)
    if not gone:
        return True
    targets = []
    for name in gone:
        if MAKE_TARGET[name] not in targets:
            targets.append(MAKE_TARGET[name])
    st.info(
        "This page needs results that have not been produced yet. Run "
        + " and ".join(f"`{t}`" for t in targets)
        + " first, then refresh this page."
    )
    with st.expander("Files not found"):
        for name in gone:
            st.write(f"`{source_paths()[name]}`")
    return False


# ---------------------------------------------------------------------------
# DuckDB plumbing
# ---------------------------------------------------------------------------
def _lit(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def _stamp(path: Path) -> float:
    """Modification time, so cached results refresh when a file is rebuilt."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_resource(show_spinner=False)
def _connection() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


@st.cache_data(show_spinner=False)
def _cached_query(sql: str, params: tuple, stamps: tuple) -> pd.DataFrame:
    return _connection().cursor().execute(sql, list(params)).df()


def _run(sql: str, names: tuple[str, ...], params: tuple = (), extra: dict[str, str] | None = None) -> pd.DataFrame:
    """Run SQL. `{name}` placeholders become quoted file paths from source_paths()."""
    paths = source_paths()
    values = {n: _lit(paths[n]) for n in names}
    values.update(extra or {})
    text = sql.format(**values)
    stamps = tuple(_stamp(paths[n]) for n in names)
    return _cached_query(text, tuple(params), stamps)


@st.cache_data(show_spinner=False)
def _read_json(path_text: str, stamp: float) -> dict:
    return json.loads(Path(path_text).read_text())


# ---------------------------------------------------------------------------
# Buyer view
# ---------------------------------------------------------------------------
def filter_options() -> dict[str, list[str]]:
    out = {}
    for column in ("site", "category"):
        df = _run(
            f"SELECT DISTINCT {column} AS value FROM read_parquet({{recommendations}}) "
            f"WHERE {column} IS NOT NULL ORDER BY value",
            ("recommendations",),
        )
        out[column] = df["value"].tolist()
    return out


def _where(site=None, category=None, urgency=None, sb_class=None, search=None) -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []
    if site:
        clauses.append("site = ?")
        params.append(site)
    if category:
        clauses.append("category = ?")
        params.append(category)
    if urgency:
        clauses.append("urgency = ?")
        params.append(urgency)
    if sb_class:
        clauses.append("COALESCE(sb_class, 'unclassified') = ?")
        params.append(sb_class)
    term = (search or "").strip().lower()
    if term:
        clauses.append("(lower(sku) LIKE ? OR lower(description) LIKE ?)")
        params.extend([f"%{term}%", f"%{term}%"])
    return (" AND ".join(clauses) if clauses else "TRUE"), params


def kpis(site=None, category=None, urgency=None, sb_class=None, search=None) -> dict:
    where, params = _where(site, category, urgency, sb_class, search)
    df = _run(
        "SELECT count(*) FILTER (WHERE order_qty > 0) AS orders, "
        "coalesce(sum(order_value), 0) AS value, "
        "count(*) FILTER (WHERE urgency = 'order now') AS at_risk "
        "FROM read_parquet({recommendations}) WHERE {where}",
        ("recommendations",),
        tuple(params),
        extra={"where": where},
    )
    row = df.iloc[0]
    return {"orders": int(row["orders"]), "value": float(row["value"]), "at_risk": int(row["at_risk"])}


def order_list(site=None, category=None, urgency=None, sb_class=None, search=None) -> pd.DataFrame:
    where, params = _where(site, category, urgency, sb_class, search)
    return _run(
        "SELECT sku, site, description, category, abc, "
        "COALESCE(sb_class, 'unclassified') AS sb_class, urgency, order_qty, order_value, "
        "on_hand, on_order, lead_time_weeks, "
        "CASE WHEN isinf(weeks_of_cover) THEN NULL ELSE weeks_of_cover END AS weeks_of_cover, "
        "trend_pct, reason, priority_score, forecast_model, review_flag "
        "FROM read_parquet({recommendations}) WHERE {where} "
        "ORDER BY CASE urgency WHEN 'order now' THEN 0 WHEN 'order this week' THEN 1 ELSE 2 END, "
        "priority_score DESC NULLS LAST, sku, site",
        ("recommendations",),
        tuple(params),
        extra={"where": where},
    )


def item_detail(sku: str, site: str) -> dict | None:
    df = _run(
        "SELECT r.sku, r.site, r.as_of, r.abc, r.sb_class, r.forecast_model, r.stock_date, "
        "r.on_hand, r.on_order, r.lead_time_weeks, r.service_level, r.mu_lt, r.rop, "
        "r.order_up_to, r.order_qty, r.unit_cost, r.order_value, r.weeks_of_cover, r.trend_pct, "
        "r.trend_basis, r.urgency, r.review_flag, r.reason, r.description, r.category, "
        "i.lead_time_source, i.merged_skus "
        "FROM read_parquet({recommendations}) r "
        "LEFT JOIN read_parquet({item_master}) i ON i.sku = r.sku "
        "WHERE r.sku = ? AND r.site = ?",
        ("recommendations", "item_master"),
        (sku, site),
    )
    if df.empty:
        return None
    return df.iloc[0].to_dict()


def stock_quality(sku: str, site: str) -> dict:
    df = _run(
        "SELECT count(*) AS weeks, count(*) FILTER (WHERE was_imputed) AS gap_weeks, "
        "count(*) FILTER (WHERE was_negative) AS negative_weeks "
        "FROM read_parquet({stock_snapshots}) WHERE sku = ? AND site = ?",
        ("stock_snapshots",),
        (sku, site),
    )
    row = df.iloc[0]
    return {k: int(row[k]) for k in ("weeks", "gap_weeks", "negative_weeks")}


def series_list() -> pd.DataFrame:
    return _run(
        "SELECT sku, site, description FROM read_parquet({recommendations}) ORDER BY sku, site",
        ("recommendations",),
    )


def latest_demand_week() -> pd.Timestamp:
    df = _run("SELECT max(week_start) AS week FROM read_parquet({demand_weekly})", ("demand_weekly",))
    return pd.Timestamp(df["week"].iloc[0])


def weekly_actuals(sku: str, site: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return _run(
        "SELECT week_start, qty FROM read_parquet({demand_weekly}) "
        "WHERE sku = ? AND site = ? AND week_start BETWEEN ? AND ? ORDER BY week_start",
        ("demand_weekly",),
        (sku, site, pd.Timestamp(start).to_pydatetime(), pd.Timestamp(end).to_pydatetime()),
    )


def live_forecast(sku: str, site: str) -> pd.DataFrame:
    return _run(
        "SELECT week_start, h, p10, p50, p90 FROM read_parquet({forecasts_live}) "
        "WHERE sku = ? AND site = ? ORDER BY h",
        ("forecasts_live",),
        (sku, site),
    )


# ---------------------------------------------------------------------------
# Forecasts and backtest replay
# ---------------------------------------------------------------------------
def backtest_origins() -> list[pd.Timestamp]:
    df = _run(
        "SELECT DISTINCT origin FROM read_parquet({forecasts_backtest}) ORDER BY origin",
        ("forecasts_backtest",),
    )
    return [pd.Timestamp(x) for x in df["origin"]]


def backtest_models(origin: pd.Timestamp) -> list[str]:
    df = _run(
        "SELECT DISTINCT model FROM read_parquet({forecasts_backtest}) WHERE origin = ? ORDER BY model",
        ("forecasts_backtest",),
        (pd.Timestamp(origin).to_pydatetime(),),
    )
    return df["model"].tolist()


def backtest_forecast(sku: str, site: str, origin: pd.Timestamp, model: str) -> pd.DataFrame:
    return _run(
        "SELECT week_start, h, p10, p50, p90 FROM read_parquet({forecasts_backtest}) "
        "WHERE sku = ? AND site = ? AND origin = ? AND model = ? ORDER BY h",
        ("forecasts_backtest",),
        (sku, site, pd.Timestamp(origin).to_pydatetime(), model),
    )


def results_table(name: str) -> pd.DataFrame:
    """A results CSV (name is a key of source_paths) read with DuckDB."""
    return _run("SELECT * FROM read_csv_auto({" + name + "})", (name,))


def headline() -> dict:
    path = source_paths()["backtest_headline"]
    return _read_json(str(path), _stamp(path))


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
CLEAN_TABLES = ("sales_order_lines", "stock_snapshots", "item_master", "purchase_orders")


def cleaning_log() -> pd.DataFrame:
    return _run("SELECT * FROM read_csv_auto({cleaning_log})", ("cleaning_log",))


def cleaning_scores() -> pd.DataFrame:
    return _run("SELECT * FROM read_csv_auto({cleaning_scores})", ("cleaning_scores",))


def cleaning_scores_extra() -> pd.DataFrame:
    return _run("SELECT * FROM read_csv_auto({cleaning_scores_extra})", ("cleaning_scores_extra",))


def before_after_counts() -> pd.DataFrame:
    """Rows in each cleaned table before the first rule and after the last rule that changed it."""
    log = cleaning_log()
    rows = []
    for table in CLEAN_TABLES:
        part = log[log["table"] == table]
        if part.empty:
            continue
        rows.append({"table": table, "before": int(part["rows_before"].iloc[0]),
                     "after": int(part["rows_after"].iloc[-1])})
    return pd.DataFrame(rows, columns=["table", "before", "after"])


def lead_time_breakdown() -> pd.DataFrame:
    return _run(
        "SELECT lead_time_source, count(*) AS items FROM read_parquet({item_master}) "
        "GROUP BY lead_time_source ORDER BY items DESC",
        ("item_master",),
    )


def sku_merges() -> pd.DataFrame:
    return _run(
        "SELECT m.category, m.canonical_sku, c.description AS canonical_description, "
        "m.duplicate_sku, d.description AS duplicate_description "
        "FROM read_parquet({sku_map}) m "
        "LEFT JOIN read_parquet({item_master}) c ON c.sku = m.canonical_sku "
        "LEFT JOIN read_csv_auto({raw_item_master}) d ON d.sku = m.duplicate_sku "
        "ORDER BY m.category, m.canonical_sku, m.duplicate_sku",
        ("sku_map", "item_master", "raw_item_master"),
    )


__all__ = [
    "UNCLASSIFIED",
    "artefacts_dir",
    "backtest_forecast",
    "backtest_models",
    "backtest_origins",
    "before_after_counts",
    "cleaning_log",
    "cleaning_scores",
    "cleaning_scores_extra",
    "filter_options",
    "headline",
    "item_detail",
    "kpis",
    "latest_demand_week",
    "lead_time_breakdown",
    "live_forecast",
    "missing",
    "order_list",
    "require",
    "results_dir",
    "results_table",
    "series_list",
    "sku_merges",
    "source_paths",
    "stock_quality",
    "weekly_actuals",
]
