"""Stage 4: reorder policy and live recommendations.

The policy maths is kept here as pure functions so that the backtest (src/backtest.py) runs
exactly the same rule. Two implementations of the forecast policy exist on purpose:
`reorder_policy` (scalar, written with plain Python so it can be read as the reference) and
`reorder_policy_vec` (numpy, many series at once). A test checks that they agree.

Run: .venv/bin/python -m src.recommend [--workdir DIR]
  --workdir DIR  read forecasts_live.parquet from DIR and write outputs under DIR (stub runs).
"""
from __future__ import annotations

import argparse
import logging
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger(__name__)

# PLAN.md: sigma_week = (P90 - P10) / 2.563 (the 10th-90th percentile span of a normal, in sd).
P10_P90_SPAN = 2.563
WEEK0 = config.START_DATE
N_WEEKS = (config.END_DATE - config.START_DATE).days // 7 + 1  # complete weeks in the clean data
LAST_COL = N_WEEKS - 1
HORIZON = config.HORIZON_WEEKS
SHORT_HISTORY_WEEKS = 26          # fewer weeks of sales than this: forecast is less certain
DISCONTINUED_MIN_WEEKS = 26       # possible discontinued: no sale for at least this many weeks...
DISCONTINUED_GAP_MULT = 4        # ...and at least this many usual gaps between sales
DISCONTINUED_MIN_NONZERO = 4     # and at least this many historic weeks with sales (else a slow mover)
TREND_FLAT_PCT = 5                # trend within +/-5% is described as "in line with"
TREND_TRAILING_WEEKS = 12         # fallback trend base: the last 12 weeks of sales
ORDER_NOW, ORDER_THIS_WEEK, OK = "order now", "order this week", "ok"


# ---------------------------------------------------------------------------
# Policy maths
# ---------------------------------------------------------------------------
# Expected weekly demand is Swanson's rule, not the P50: P50 is a median, which sits below the
# mean for intermittent and lumpy demand, so using it would systematically under-order.
MEAN_WEIGHTS = (0.3, 0.4, 0.3)


def mean_week(p10, p50, p90):
    """Expected weekly demand = 0.3 x P10 + 0.4 x P50 + 0.3 x P90 (works on floats and arrays)."""
    w10, w50, w90 = MEAN_WEIGHTS
    return w10 * p10 + w50 * p50 + w90 * p90


def _ceil_weeks(x) -> np.ndarray:
    """Ceiling of a week count, tolerant of float noise (3.0000000001 -> 3)."""
    return np.ceil(np.round(np.asarray(x, dtype=float), 9)).astype(int)


def _weeks_cover(on_hand: np.ndarray, mean_weekly: np.ndarray) -> np.ndarray:
    """On-hand divided by mean weekly demand. No demand: inf if stock is held, else 0."""
    safe = np.where(mean_weekly > 0, mean_weekly, 1.0)
    return np.where(mean_weekly > 0, on_hand / safe, np.where(on_hand > 0, np.inf, 0.0))


def reorder_policy(p10, p50, p90, lead_time_weeks, on_hand, on_order,
                   service_level=config.SERVICE_LEVEL,
                   review_weeks=config.REVIEW_PERIOD_WEEKS,
                   cycle_weeks=config.CYCLE_STOCK_WEEKS) -> dict:
    """Forecast-driven reorder policy for one series (reference implementation).

    p10, p50, p90: weekly quantile forecasts, week 1 = the current week.
    Horizon shorter than the cover window: the missing weeks are filled with the mean of the
    available weeks (for each of p10, p50, p90), so the policy never reads past the forecast.
    Independence: weekly errors are assumed independent, so sigma = sqrt(sum of weekly variances).
    """
    p10 = [float(x) for x in p10]
    p50 = [float(x) for x in p50]
    p90 = [float(x) for x in p90]
    T = len(p50)
    if T == 0:
        raise ValueError("forecast horizon is empty")
    n_cover = max(1, math.ceil(round(lead_time_weeks + review_weeks, 9)))
    n_lead = math.ceil(round(lead_time_weeks, 9))
    width = max(T, n_cover)

    def extend(xs: list[float]) -> list[float]:
        return xs + [sum(xs) / T] * (width - T)

    mw = [mean_week(a, b, c) for a, b, c in zip(p10, p50, p90)]
    mwe = extend(mw)
    p10e, p90e = extend(p10), extend(p90)
    mu = sum(mwe[:n_cover])
    sigma = math.sqrt(sum(((b - a) / P10_P90_SPAN) ** 2 for a, b in zip(p10e[:n_cover], p90e[:n_cover])))
    z = NormalDist().inv_cdf(service_level)
    rop = max(0.0, mu + z * sigma)
    mean_weekly = sum(mw) / T
    order_up_to = rop + cycle_weeks * mean_weekly
    ip = on_hand + on_order
    if ip <= rop:
        order_qty = max(0, math.ceil(round(order_up_to - ip, 9)))
    else:
        order_qty = 0
    if mean_weekly > 0:
        cover = on_hand / mean_weekly
    else:
        cover = math.inf if on_hand > 0 else 0.0
    return {
        "rop": rop,
        "order_up_to": order_up_to,
        "order_qty": float(order_qty),
        "mu_lt": mu,
        "sigma_lt": sigma,
        "mu_lead": sum(mwe[:n_lead]),
        "mean_weekly_demand": mean_weekly,
        "weeks_of_cover": cover,
        "cover_weeks": n_cover,
    }


def _extend(arr: np.ndarray, width: int) -> np.ndarray:
    """Pad [S, T] rows to `width` columns with each row's mean over the available weeks."""
    T = arr.shape[1]
    if width <= T:
        return arr
    pad = np.repeat(arr.mean(axis=1, keepdims=True), width - T, axis=1)
    return np.concatenate([arr, pad], axis=1)


def reorder_policy_vec(p10, p50, p90, lead_time_weeks, on_hand, on_order,
                       service_level=config.SERVICE_LEVEL,
                       review_weeks=config.REVIEW_PERIOD_WEEKS,
                       cycle_weeks=config.CYCLE_STOCK_WEEKS) -> dict:
    """Vectorised `reorder_policy`: arrays of shape [S, T] (or [T]) and per-series lead times.

    Returns a dict of length-S numpy arrays with the same keys as `reorder_policy`.
    order_qty is a float array holding whole numbers.
    """
    p10, p50, p90 = (np.atleast_2d(np.asarray(a, dtype=float)) for a in (p10, p50, p90))
    S, T = p50.shape
    L = np.broadcast_to(np.asarray(lead_time_weeks, dtype=float), (S,))
    oh = np.broadcast_to(np.asarray(on_hand, dtype=float), (S,))
    oo = np.broadcast_to(np.asarray(on_order, dtype=float), (S,))
    n_cover = np.maximum(1, _ceil_weeks(L + review_weeks))
    n_lead = _ceil_weeks(L)
    width = max(T, int(n_cover.max()))
    mw = mean_week(p10, p50, p90)
    mwe, p10e, p90e = (_extend(a, width) for a in (mw, p10, p90))
    cols = np.arange(width)[None, :]
    mask = cols < n_cover[:, None]
    mask_lead = cols < n_lead[:, None]
    sig_w = (p90e - p10e) / P10_P90_SPAN
    mu = np.where(mask, mwe, 0.0).sum(axis=1)
    sigma = np.sqrt(np.where(mask, sig_w ** 2, 0.0).sum(axis=1))
    mu_lead = np.where(mask_lead, mwe, 0.0).sum(axis=1)
    z = NormalDist().inv_cdf(service_level)
    rop = np.maximum(0.0, mu + z * sigma)
    mean_weekly = mw.mean(axis=1)
    order_up_to = rop + cycle_weeks * mean_weekly
    ip = oh + oo
    raw = np.ceil(np.round(order_up_to - ip, 9))
    order_qty = np.where(ip <= rop, np.maximum(raw, 0.0), 0.0)
    return {
        "rop": rop,
        "order_up_to": order_up_to,
        "order_qty": order_qty,
        "mu_lt": mu,
        "sigma_lt": sigma,
        "mu_lead": mu_lead,
        "mean_weekly_demand": mean_weekly,
        "weeks_of_cover": _weeks_cover(oh, mean_weekly),
        "cover_weeks": n_cover,
    }


def naive_policy_vec(hist, lead_time_weeks, on_hand, on_order,
                     reorder_weeks=config.NAIVE_REORDER_WEEKS,
                     lookback_weeks=config.NAIVE_LOOKBACK_WEEKS,
                     cycle_weeks=config.CYCLE_STOCK_WEEKS,
                     review_weeks=config.REVIEW_PERIOD_WEEKS) -> dict:
    """Naive rule (PLAN.md Stage 5): reorder when inventory position < reorder_weeks x average.

    hist: [S, K] weekly actual demand, most recent week last, all weeks before the review date.
    Order-up-to = reorder level + cycle_weeks x the same average. Uses no forecast.
    """
    hist = np.atleast_2d(np.asarray(hist, dtype=float))
    S = hist.shape[0]
    L = np.broadcast_to(np.asarray(lead_time_weeks, dtype=float), (S,))
    oh = np.broadcast_to(np.asarray(on_hand, dtype=float), (S,))
    oo = np.broadcast_to(np.asarray(on_order, dtype=float), (S,))
    avg = hist[:, -lookback_weeks:].mean(axis=1)
    rop = reorder_weeks * avg
    order_up_to = rop + cycle_weeks * avg
    ip = oh + oo
    raw = np.ceil(np.round(order_up_to - ip, 9))
    order_qty = np.where(ip < rop, np.maximum(raw, 0.0), 0.0)
    n_cover = np.maximum(1, _ceil_weeks(L + review_weeks))
    n_lead = _ceil_weeks(L)
    return {
        "rop": rop,
        "order_up_to": order_up_to,
        "order_qty": order_qty,
        "mu_lt": avg * n_cover,
        "sigma_lt": np.full(S, np.nan),
        "mu_lead": avg * n_lead,
        "mean_weekly_demand": avg,
        "weeks_of_cover": _weeks_cover(oh, avg),
        "cover_weeks": n_cover,
    }


# ---------------------------------------------------------------------------
# Shared data helpers (also used by the backtest)
# ---------------------------------------------------------------------------
def week_col(ts) -> int:
    """Column index of the week containing a Monday timestamp (column 0 = START_DATE)."""
    return int((pd.Timestamp(ts) - WEEK0).days // 7)


def series_keys(*frames: pd.DataFrame) -> pd.DataFrame:
    """Sorted unique (sku, site) keys across frames, with a row index column `row`."""
    keys = pd.concat([f[["sku", "site"]] for f in frames]).drop_duplicates()
    keys = keys.sort_values(["sku", "site"]).reset_index(drop=True)
    return keys.assign(row=np.arange(len(keys)))


def weekly_matrix(demand_weekly: pd.DataFrame, keys: pd.DataFrame, n_cols: int = N_WEEKS) -> np.ndarray:
    """Weekly actual demand [S, n_cols] on the global week grid. Missing weeks are zero."""
    W = np.zeros((len(keys), n_cols))
    d = demand_weekly.merge(keys, on=["sku", "site"], how="inner")
    cols = ((d["week_start"] - WEEK0).dt.days // 7).to_numpy()
    ok = (cols >= 0) & (cols < n_cols)
    np.add.at(W, (d["row"].to_numpy()[ok], cols[ok]), d["qty"].to_numpy(dtype=float)[ok])
    return W


def forecast_matrix(fc: pd.DataFrame, keys: pd.DataFrame) -> dict[str, np.ndarray]:
    """Quantile arrays [S, HORIZON] for one origin. Series without a forecast stay NaN."""
    out = {q: np.full((len(keys), HORIZON), np.nan) for q in ("p10", "p50", "p90")}
    m = fc.merge(keys, on=["sku", "site"], how="inner")
    rows = m["row"].to_numpy()
    cols = m["h"].to_numpy(dtype=int) - 1
    for q, arr in out.items():
        arr[rows, cols] = m[q].to_numpy(dtype=float)
    return out


def check_forecast_gaps(arrs: dict[str, np.ndarray]) -> np.ndarray:
    """Return a boolean mask of series that have a forecast; raise if any such series has gaps."""
    has = ~np.isnan(arrs["p50"][:, 0])
    for q in arrs:
        if np.isnan(arrs[q][has]).any():
            raise ValueError(f"forecast {q} has gaps inside the 12-week horizon")
    return has


def resolve_dirs(workdir: str | None) -> tuple[Path, Path, Path]:
    """(forecast_dir, artefact_dir, results_dir). workdir keeps stub runs away from real outputs."""
    if workdir is None:
        return config.ARTEFACTS, config.ARTEFACTS, config.RESULTS
    wd = Path(workdir)
    res = wd / "results"
    wd.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    return wd, wd, res


# ---------------------------------------------------------------------------
# Live recommendations
# ---------------------------------------------------------------------------
def open_po_qty(po: pd.DataFrame, keys: pd.DataFrame, as_of: pd.Timestamp) -> np.ndarray:
    """Units on order at `as_of`: POs ordered on or before as_of with no receipt by as_of.

    Clean purchase_orders collapses partial deliveries, so a PO that is partly received
    before as_of is not counted here. For the live run (after the last receipt) this is exact.
    """
    as_of = pd.Timestamp(as_of)
    open_mask = (po["order_date"] <= as_of) & (po["first_receipt_date"].isna() | (po["first_receipt_date"] > as_of))
    o = po.loc[open_mask].merge(keys, on=["sku", "site"], how="inner")
    out = np.zeros(len(keys))
    np.add.at(out, o["row"].to_numpy(), o["qty_ordered"].to_numpy(dtype=float))
    return out


def latest_stock(stock: pd.DataFrame, keys: pd.DataFrame, as_of: pd.Timestamp):
    """Latest snapshot on or before as_of per series. Returns (on_hand, stock_date) arrays."""
    s = stock[stock["date"] <= pd.Timestamp(as_of)].sort_values("date")
    last = s.groupby(["sku", "site"], as_index=False).tail(1)
    m = keys.merge(last[["sku", "site", "on_hand", "date"]], on=["sku", "site"], how="left")
    on_hand = m["on_hand"].fillna(0).to_numpy(dtype=float)
    stock_date = m["date"].to_numpy()
    return on_hand, stock_date


def _trend(expected: np.ndarray, W: np.ndarray, n_cover: np.ndarray, as_of_col: int, first_col: np.ndarray):
    """Forecast window vs same weeks last year (or the last 12 weeks if no last-year sales)."""
    ly0 = as_of_col - 52
    k = np.arange(int(n_cover.max()))[None, :]
    ly_mask = k < n_cover[:, None]
    ly_block = W[:, ly0: ly0 + k.shape[1]]
    ly_sum = np.where(ly_mask, ly_block, 0.0).sum(axis=1)
    trailing_avg = W[:, LAST_COL - (TREND_TRAILING_WEEKS - 1): LAST_COL + 1].mean(axis=1)
    has_ly = (first_col <= ly0) & (ly_sum > 0)
    base = np.where(has_ly, ly_sum, trailing_avg * n_cover)
    with np.errstate(divide="ignore", invalid="ignore"):
        trend = np.where(base > 0, (expected / np.where(base > 0, base, 1.0) - 1.0) * 100.0, np.nan)
    basis = np.where(has_ly, "same weeks last year", f"last {TREND_TRAILING_WEEKS} weeks")
    return trend, basis


def flag_discontinued(zero_weeks, nonzero_weeks, history_weeks) -> np.ndarray:
    """Possible discontinued, relative to each series' own rhythm.

    zero_weeks:    weeks since the last sale (N_WEEKS if never sold).
    nonzero_weeks: historic weeks with a sale.
    history_weeks: weeks from first sale to the last week of data.
    Typical gap = history_weeks / nonzero_weeks (mean weeks between sales, i.e. ADI).
    Flag if no sale for max(26, 4 x typical gap) weeks AND at least 4 weeks with sales.
    """
    zero = np.asarray(zero_weeks, dtype=float)
    nz = np.asarray(nonzero_weeks, dtype=float)
    span = np.asarray(history_weeks, dtype=float)
    typical_gap = span / np.maximum(nz, 1.0)
    threshold = np.maximum(DISCONTINUED_MIN_WEEKS, DISCONTINUED_GAP_MULT * typical_gap)
    return (nz >= DISCONTINUED_MIN_NONZERO) & (zero >= threshold)


def round_half_up(x, places: int = 0) -> float:
    """Round x half-up to `places` decimals. Same rule as scripts/check_figures.py, so a number
    printed from this function is verified by the figure check exactly, not by coincidence."""
    quantum = Decimal(1).scaleb(-places)
    return float(Decimal(repr(float(x))).quantize(quantum, rounding=ROUND_HALF_UP))


def _txt(x, places: int = 0) -> str:
    """A number as the reason text prints it: half-up rounded, fixed decimals."""
    return f"{round_half_up(x, places):.{places}f}"


# Every column that make_reason prints a number from. The reason text only uses these columns
# (plus words), and each printed number is already rounded as printed, so the figure check can
# find it in the same row of results/recommendations_live_top50.csv.
REASON_COLUMNS = [
    "stockout_risk_pct", "cover_weeks", "review_weeks", "lead_time_weeks", "order_qty", "on_hand",
    "on_order", "review_flag", "forecast_model", "zero_weeks", "typical_gap_weeks", "naive_reorder_weeks",
    "mu_lt", "trend_pct", "trend_abs_pct", "trend_basis", "trend_window_weeks", "history_weeks",
    "weeks_of_cover", "rop",
]


def _describe_trend(trend: float, trend_abs: float, basis: str) -> str:
    """trend: signed percent (decides up/down and 'in line'); trend_abs: |trend| rounded, printed."""
    if not np.isfinite(trend):
        return ""
    if abs(trend) < TREND_FLAT_PCT:
        return f", in line with {basis}"
    word = "up" if trend > 0 else "down"
    return f", {word} {_txt(trend_abs)}% on {basis}"


def _cover_text(woc: float) -> str:
    if not np.isfinite(woc):
        return "no demand to measure cover against"
    return f"about {_txt(woc, 1)} weeks of cover"


def make_reason(r: pd.Series) -> str:
    """One or two plain-English sentences built from the row's numbers (columns in REASON_COLUMNS)."""
    risk = int(r["stockout_risk_pct"])
    n = int(r["cover_weeks"])
    lead = r["lead_time_weeks"]
    rv = int(r["review_weeks"])
    q = int(r["order_qty"])
    oh, oo = r["on_hand"], r["on_order"]
    parts: list[str] = []

    if r["review_flag"] == "possible_discontinued":
        parts.append(f"Demand has stopped: no sale for {int(r['zero_weeks'])} weeks, against a usual gap of "
                     f"about {_txt(r['typical_gap_weeks'])} weeks between sales; consider not reordering.")
    elif r["forecast_model"] == "naive_fallback":
        parts.append("No forecast is available, so a simple rule applies: reorder when stock falls below "
                     f"{int(r['naive_reorder_weeks'])} weeks of average sales.")

    decision = f"Order {q}." if q > 0 else "No order needed."
    if r["mu_lt"] <= 0:
        parts.append(f"{decision} No demand is forecast for the next {n} weeks; you hold {_txt(oh)} "
                     f"with {_txt(oo)} on order.")
        return " ".join(parts)

    basis = r["trend_basis"]
    trend_txt = _describe_trend(r["trend_pct"], r["trend_abs_pct"],
                                "the same weeks last year" if basis == "same weeks last year"
                                else f"the last {int(r['trend_window_weeks'])} weeks")
    short = ""
    if r["review_flag"] == "short_history":
        short = f" (based on only {int(r['history_weeks'])} weeks of sales, so less certain)"
    evidence = (f"Expected demand over the next {n} weeks (lead time {_txt(lead, 1)} weeks plus {rv} review) is "
                f"{_txt(r['mu_lt'])}{trend_txt}{short}")
    cover = "no stock on hand" if oh <= 0 else _cover_text(r["weeks_of_cover"])
    stock = f"you hold {_txt(oh)} with {_txt(oo)} on order ({cover})"
    if q > 0:
        tail = f"ordering now keeps the chance of running out during the lead time under {risk}%"
        if r["forecast_model"] == "naive_fallback":
            tail = "this keeps stock above the simple-rule reorder level"
        parts.append(f"{decision} {evidence}, and {stock}; {tail}.")
    else:
        tail = (f"stock plus orders is above the reorder level of {_txt(r['rop'])}, which keeps the chance of "
                f"running out during the lead time under {risk}%")
        if r["forecast_model"] == "naive_fallback":
            tail = f"stock plus orders is above the simple-rule reorder level of {_txt(r['rop'])}"
        parts.append(f"{decision} {evidence}, and {stock}; {tail}.")
    return " ".join(parts)


def build_live(forecast_path: Path, as_of=config.LIVE_ORIGIN, clean_dir: Path = config.CLEAN,
               classes_path: Path = config.ARTEFACTS / "classes_live.parquet") -> pd.DataFrame:
    """One row per (sku, site) with a live recommendation as of `as_of`."""
    as_of = pd.Timestamp(as_of)
    fc = pd.read_parquet(forecast_path)
    origins = pd.to_datetime(fc["origin"]).unique()
    if len(origins) != 1 or pd.Timestamp(origins[0]) != as_of:
        raise ValueError(f"forecast origin must be {as_of.date()}, got {[str(o)[:10] for o in origins]}")
    dw = pd.read_parquet(clean_dir / "demand_weekly.parquet")
    item = pd.read_parquet(clean_dir / "item_master.parquet")
    stock = pd.read_parquet(clean_dir / "stock_snapshots.parquet")
    po = pd.read_parquet(clean_dir / "purchase_orders.parquet")
    classes = pd.read_parquet(classes_path)

    stock_latest_keys = stock[["sku", "site"]].drop_duplicates()
    keys = series_keys(fc, dw, stock_latest_keys)
    S = len(keys)
    W = weekly_matrix(dw, keys)
    as_of_col = week_col(as_of)
    if as_of_col != N_WEEKS:
        raise ValueError("live as_of must be the Monday after END_DATE")

    lead_days = item.set_index("sku")["lead_time_days"]
    if lead_days.isna().any():
        log.warning("item_master has %d blank lead times; filling with the median", lead_days.isna().sum())
        lead_days = lead_days.fillna(lead_days.median())
    lead_weeks = keys["sku"].map(lead_days).to_numpy(dtype=float) / 7.0
    unit_cost = keys["sku"].map(item.set_index("sku")["unit_cost"]).to_numpy(dtype=float)

    on_hand, stock_date = latest_stock(stock, keys, as_of)
    on_order = open_po_qty(po, keys, as_of)

    fc_m = forecast_matrix(fc, keys)
    has_fc = check_forecast_gaps(fc_m)
    fc_model = np.full(S, "naive_fallback", dtype=object)
    names = fc.drop_duplicates(["sku", "site"]).merge(keys, on=["sku", "site"])
    fc_model[names["row"].to_numpy()] = names["model"].to_numpy(dtype=object)

    p = {q: np.nan_to_num(fc_m[q]) for q in fc_m}
    pol = reorder_policy_vec(p["p10"], p["p50"], p["p90"], lead_weeks, on_hand, on_order)
    nv = naive_policy_vec(W[:, :as_of_col], lead_weeks, on_hand, on_order)
    sel = {k: np.where(has_fc, pol[k], nv[k]) for k in pol}

    expected = sel["mu_lt"]
    sold = W > 0
    has_sale = sold.any(axis=1)
    first = np.where(has_sale, sold.argmax(axis=1), 10 ** 9)
    last_sale = np.where(has_sale, LAST_COL - sold[:, ::-1].argmax(axis=1), -1)
    zero_weeks = np.where(last_sale >= 0, LAST_COL - last_sale, N_WEEKS)
    trend, basis = _trend(expected, W, sel["cover_weeks"], as_of_col, first)

    history_weeks = np.where(last_sale >= 0, LAST_COL - first + 1, 0)
    nonzero_weeks = sold.sum(axis=1)
    typical_gap = history_weeks / np.maximum(nonzero_weeks, 1)
    discontinued = flag_discontinued(zero_weeks, nonzero_weeks, history_weeks)
    short = (~discontinued) & (history_weeks < SHORT_HISTORY_WEEKS) & (last_sale >= 0)
    flag = np.where(discontinued, "possible_discontinued", np.where(short, "short_history", None))

    ip = on_hand + on_order
    q = sel["order_qty"]
    urgency = np.where((q > 0) & (on_hand < sel["mu_lead"]), ORDER_NOW,
                       np.where((q > 0) & (ip <= sel["rop"]), ORDER_THIS_WEEK, OK))
    # Value of expected lead-time demand that current stock cannot cover (open orders are ignored
    # because their arrival date is unknown). Positive whenever on-hand < lead-time demand.
    priority = np.maximum(0.0, sel["mu_lead"] - on_hand) * unit_cost

    cls = classes.set_index(["sku", "site"])
    cls_idx = pd.MultiIndex.from_frame(keys[["sku", "site"]])
    abc = cls["abc"].reindex(cls_idx).to_numpy()
    sbc = cls["sb_class"].reindex(cls_idx).to_numpy()
    desc = keys["sku"].map(item.set_index("sku")["description"]).to_numpy()
    cat = keys["sku"].map(item.set_index("sku")["category"]).to_numpy()

    # Numbers the reason text prints, each rounded as printed (see round_half_up).
    stockout_risk_pct = int(round_half_up((1 - config.SERVICE_LEVEL) * 100))
    trend_abs = np.array([round_half_up(abs(t)) if np.isfinite(t) else np.nan for t in trend])

    out = pd.DataFrame({
        "sku": keys["sku"], "site": keys["site"], "as_of": as_of,
        "description": desc, "category": cat, "abc": abc, "sb_class": sbc,
        "forecast_model": fc_model, "stock_date": pd.to_datetime(stock_date),
        "on_hand": on_hand, "on_order": on_order,
        "lead_time_weeks": lead_weeks, "service_level": config.SERVICE_LEVEL,
        "unit_cost": unit_cost,
        "mu_lt": sel["mu_lt"], "rop": sel["rop"], "order_up_to": sel["order_up_to"],
        "order_qty": q.astype(int), "order_value": q * unit_cost,
        "weeks_of_cover": sel["weeks_of_cover"], "cover_weeks": sel["cover_weeks"],
        "review_weeks": config.REVIEW_PERIOD_WEEKS,
        "stockout_risk_pct": stockout_risk_pct,
        "naive_reorder_weeks": config.NAIVE_REORDER_WEEKS,
        "trend_pct": trend, "trend_abs_pct": trend_abs, "trend_basis": basis,
        "trend_window_weeks": TREND_TRAILING_WEEKS,
        "urgency": urgency, "priority_score": priority,
        "review_flag": flag, "zero_weeks": zero_weeks, "history_weeks": history_weeks,
        "typical_gap_weeks": typical_gap,
        "mu_lead": sel["mu_lead"],
    })
    out["reason"] = out.apply(make_reason, axis=1)
    return out.drop(columns=["mu_lead"])


# Columns of recommendations_live.parquet and the top-50 CSV, in order. Existing names are kept;
# the reason columns (REASON_COLUMNS) are included so every number in `reason` is checkable.
LIVE_COLUMNS = [
    "sku", "site", "as_of", "description", "category", "abc", "sb_class", "forecast_model",
    "stock_date", "on_hand", "on_order", "lead_time_weeks", "service_level", "mu_lt", "rop",
    "order_up_to", "order_qty", "unit_cost", "order_value", "weeks_of_cover", "cover_weeks",
    "review_weeks", "stockout_risk_pct", "naive_reorder_weeks", "trend_pct", "trend_abs_pct",
    "trend_basis", "trend_window_weeks", "urgency", "priority_score", "review_flag", "zero_weeks",
    "history_weeks", "typical_gap_weeks", "reason",
]


def write_live_outputs(live: pd.DataFrame, artefact_dir: Path, results_dir: Path) -> None:
    live = live[LIVE_COLUMNS].sort_values("priority_score", ascending=False).reset_index(drop=True)
    artefact_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    live.to_parquet(artefact_dir / "recommendations_live.parquet", index=False)
    live.head(50).to_csv(results_dir / "recommendations_live_top50.csv", index=False)

    summary = live.groupby(["site", "urgency"]).agg(
        n_series=("sku", "size"), n_orders=("order_qty", lambda s: int((s > 0).sum())),
        order_value=("order_value", "sum")).reset_index()
    total = live.groupby("urgency").agg(
        n_series=("sku", "size"), n_orders=("order_qty", lambda s: int((s > 0).sum())),
        order_value=("order_value", "sum")).reset_index()
    total.insert(0, "site", "ALL")
    pd.concat([summary, total], ignore_index=True).round({"order_value": 2}).to_csv(
        results_dir / "recommendations_summary.csv", index=False)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=None, help="read/write under this directory (stub runs)")
    args = ap.parse_args(argv)
    forecast_dir, artefact_dir, results_dir = resolve_dirs(args.workdir)
    live = build_live(forecast_dir / "forecasts_live.parquet")
    write_live_outputs(live, artefact_dir, results_dir)
    n_orders = int((live["order_qty"] > 0).sum())
    print(f"recommendations: {len(live)} series, {n_orders} orders, "
          f"order value {live['order_value'].sum():,.0f}; urgency {live['urgency'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
