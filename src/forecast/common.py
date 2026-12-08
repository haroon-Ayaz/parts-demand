"""Shared helpers for Stage 3 (forecast): loading, strict time slicing, quantile post-processing,
pinball loss, MASE and metric summaries.

Conventions
-----------
* A forecast origin ``O`` is the first forecast week (a Monday). Training data is every row with
  ``week_start < O``; forecasts cover ``O .. O + 11 weeks`` (h = 1..12).
* Quantile frames always carry p10, p50, p90 after :func:`finalize_quantiles` (clipped at 0, sorted).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger("src.forecast")

HORIZON = config.HORIZON_WEEKS
SB_CLASSES = ["smooth", "erratic", "intermittent", "lumpy"]
ABC_CLASSES = ["A", "B", "C"]
MODELS = ["seasonal_naive", "ets", "croston", "tsb", "lgbm"]  # candidates; "routed" is derived
DEFAULT_ROUTING = {"smooth": "lgbm", "erratic": "lgbm", "intermittent": "tsb", "lumpy": "tsb"}
FC_COLS = ["sku", "site", "origin", "week_start", "h", "model", "p10", "p50", "p90"]


# ---- loading ------------------------------------------------------------------------

def load_demand() -> pd.DataFrame:
    """Weekly demand: sku, site, week_start, qty (zero-filled from each series' first sale)."""
    d = pd.read_parquet(config.CLEAN / "demand_weekly.parquet")
    return d.sort_values(["sku", "site", "week_start"]).reset_index(drop=True)


def load_item_category() -> pd.DataFrame:
    m = pd.read_parquet(config.CLEAN / "item_master.parquet", columns=["sku", "category"])
    return m.drop_duplicates("sku")


def load_classes(kind: str) -> pd.DataFrame:
    """kind: 'backtest' (classes on weeks < TEST_START) or 'live' (all data)."""
    return pd.read_parquet(config.ARTEFACTS / f"classes_{kind}.parquet")


def sample_keys(demand: pd.DataFrame, n: int) -> pd.DataFrame:
    """Seeded random subset of n (sku, site) series, for development runs."""
    keys = demand[["sku", "site"]].drop_duplicates().sort_values(["sku", "site"]).reset_index(drop=True)
    rng = np.random.default_rng(config.SEED)
    take = rng.choice(len(keys), size=min(n, len(keys)), replace=False)
    return keys.iloc[np.sort(take)].reset_index(drop=True)


# ---- time slicing -------------------------------------------------------------------

def assert_before(frame: pd.DataFrame, origin: pd.Timestamp, col: str = "week_start") -> None:
    """Raise if any row is on or after ``origin``. Used for every training frame."""
    if len(frame) and frame[col].max() >= origin:
        raise ValueError(
            f"leakage: {col} max {frame[col].max().date()} is not before origin {origin.date()}"
        )


def train_slice(demand: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Rows strictly before the origin. Raises if the slice could contain anything later."""
    train = demand.loc[demand["week_start"] < origin]
    assert_before(train, origin)
    return train


def actual_window(demand: pd.DataFrame, origin: pd.Timestamp, h: int = HORIZON) -> pd.DataFrame:
    """Actual qty for weeks origin .. origin + h - 1 that exist in the data (none after END_DATE)."""
    last = origin + pd.Timedelta(weeks=h - 1)
    out = demand.loc[(demand["week_start"] >= origin) & (demand["week_start"] <= last)].copy()
    out["h"] = ((out["week_start"] - origin).dt.days // 7 + 1).astype("int64")
    return out


def week_index(ts) -> int:
    return int((pd.Timestamp(ts) - config.START_DATE).days // 7)


# ---- quantiles -----------------------------------------------------------------------

def finalize_quantiles(p10, p50, p90):
    """Clip at zero and sort each triple so that p10 <= p50 <= p90."""
    stacked = np.vstack([np.asarray(p10, float), np.asarray(p50, float), np.asarray(p90, float)])
    stacked = np.sort(np.clip(stacked, 0.0, None), axis=0)
    return stacked[0], stacked[1], stacked[2]


def forecast_frame(keys: pd.DataFrame, origin: pd.Timestamp, model: str,
                   p10, p50, p90, h: np.ndarray) -> pd.DataFrame:
    """Long frame in the FC_COLS contract. keys: sku, site aligned with the arrays (n_series x H)."""
    n, H = np.asarray(p50).shape
    lo, mid, hi = finalize_quantiles(np.ravel(p10), np.ravel(p50), np.ravel(p90))
    sku = np.repeat(keys["sku"].to_numpy(), H)
    site = np.repeat(keys["site"].to_numpy(), H)
    hh = np.tile(np.asarray(h, dtype="int64"), n)
    return pd.DataFrame({
        "sku": sku, "site": site, "origin": origin,
        "week_start": origin + pd.to_timedelta(7 * (hh - 1), unit="D"),
        "h": hh, "model": model, "p10": lo, "p50": mid, "p90": hi,
    })


# ---- losses and metrics ----------------------------------------------------------------

def pinball(y: np.ndarray, q_pred: np.ndarray, tau: float) -> np.ndarray:
    diff = y - q_pred
    return np.maximum(tau * diff, (tau - 1.0) * diff)


def naive_scale(train: pd.DataFrame) -> pd.DataFrame:
    """MASE scale per series: mean absolute one-step naive difference (m = 1) on its training data.

    train: sku, site, week_start, qty (rows before the origin). NaN when a series has < 2 weeks.
    """
    t = train.sort_values(["sku", "site", "week_start"])
    diff = t.groupby(["sku", "site"], sort=False)["qty"].diff().abs()
    out = diff.groupby([t["sku"], t["site"]]).mean().rename("scale").reset_index()
    return out


def score_rows(err: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Summarise scored rows, grouped by ``by`` (a subset of model, sb_class, abc).

    err: one row per (model, sb_class, abc, sku, site, origin, h) with columns
         qty, p10, p50, p90, scale, and the grouping columns.
    MASE: per (series, origin) mean |p50 - qty| over the horizon, divided by the series' scale
    (naive one-step MAE on its training data before the origin). Pairs with scale 0 or NaN are
    skipped and counted. Per-series MASE is the mean over its origins; the summary reports the mean
    and median over series. Class and abc are the labels at each origin.
    """
    e = err.assign(
        uid=err["sku"] + "|" + err["site"],
        pinball=(pinball(err["qty"], err["p10"], 0.1) + pinball(err["qty"], err["p50"], 0.5)
                 + pinball(err["qty"], err["p90"], 0.9)) / 3.0,
        covered=((err["qty"] >= err["p10"]) & (err["qty"] <= err["p90"])).astype(float),
        abs_err=(err["qty"] - err["p50"]).abs(),
    )
    keys_so = ["model", "sb_class", "abc", "uid", "origin"]
    so = (e.groupby(keys_so, sort=False)
          .agg(mae=("abs_err", "mean"), scale=("scale", "first")).reset_index())
    bad = so["scale"].isna() | (so["scale"] <= 0)
    so = so.assign(mase_so=so["mae"] / so["scale"].where(~bad))
    skipped = so.loc[bad].groupby(by).size().rename("n_mase_skipped_pairs")

    series_mase = (so.groupby(["model", "sb_class", "abc", "uid"], sort=False)["mase_so"]
                   .mean().rename("mase").reset_index())
    sm_by = series_mase.groupby(by, sort=True)["mase"]
    mase_tbl = pd.DataFrame({"MASE": sm_by.mean(), "MASE_median": sm_by.median(),
                             "n_series_mase": sm_by.count()})

    grp = e.groupby(by, sort=True).agg(
        n_series=("uid", "nunique"), n_rows=("qty", "size"),
        pinball=("pinball", "mean"), coverage_80=("covered", "mean"),
        mean_p50=("p50", "mean"), mean_actual=("qty", "mean"),
    )
    out = grp.join(mase_tbl, how="left").join(skipped, how="left").reset_index()
    out["n_mase_skipped_pairs"] = out["n_mase_skipped_pairs"].fillna(0).astype("int64")
    out["bias"] = (out["mean_p50"] - out["mean_actual"]) / out["mean_actual"].where(out["mean_actual"] > 0)
    cols = by + ["n_series", "n_rows", "MASE", "MASE_median", "n_series_mase",
                 "n_mase_skipped_pairs", "pinball", "coverage_80", "bias"]
    return out[cols]
