"""Global LightGBM, direct multi-horizon, one model per quantile (objective='quantile').

For a forecast origin O (first forecast week), the training examples come from training origins
T = O - 12 - 4k weeks for k = 0..23 (about 104 weeks back, every 4th Monday). Each example is one
(series, T, h) with h = 1..12, and its target is the qty in week T + h - 1. Every target week is
strictly before O (asserted). Features use only weeks before T.

Scaling: target and level features are divided by s = mean(qty over the 13 weeks before T) + 1, and
the model predicts y / s. Predictions are multiplied back by s. The quantile loss on scaled targets
is an unweighted average over series, so the model does not chase high-volume series alone.

Calendar features (week of year, month) describe the TARGET week.
"""
from __future__ import annotations

import logging
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.forecast import common

log = logging.getLogger("src.forecast.lgbm")

LEAD = config.HORIZON_WEEKS        # training origin is at least 12 weeks before O
STEP = 4                           # every 4th Monday
N_TRAIN_ORIGINS = 24               # 24 * 4 = 96 weeks, reaching back ~104 weeks from O
LAG_SET = [1, 2, 3, 4, 5, 6, 7, 8, 12, 26, 52]
N_ROUNDS = 400
PARAMS = {
    "objective": "quantile", "learning_rate": 0.05, "num_leaves": 63,
    "min_data_in_leaf": 50, "feature_fraction": 0.8, "seed": config.SEED,
    "verbose": -1, "deterministic": True,
}
CAT_COLS = ["category", "site", "abc", "sb_class"]
FEATURES = (
    [f"lag_{k}" for k in LAG_SET]
    + ["roll_mean_4", "roll_mean_13", "roll_mean_26", "roll_mean_52", "roll_std_13",
       "roll_zero_13", "roll_zero_52", "weeks_since_nz", "age", "log_scale", "ly_same_week",
       "woy", "month", "h"]
    + CAT_COLS
)


# ---- dense history -------------------------------------------------------------------

def _week_pos(week_start: pd.Series) -> np.ndarray:
    return ((pd.to_datetime(week_start) - config.START_DATE).dt.days // 7).to_numpy(dtype=np.int64)


def dense_history(train: pd.DataFrame, keys: pd.DataFrame, origin: pd.Timestamp):
    """Y[i, w] = qty of key i in week index w (NaN before the first sale), for weeks < origin.

    Also returns first[i] = week index of the first sale (-1 if none).
    The caller passes ``train`` already sliced to weeks < origin; we assert that here as well.
    """
    common.assert_before(train, origin)
    n_cols = common.week_index(origin)
    Y = np.full((len(keys), n_cols), np.nan)
    kpos = pd.Series(np.arange(len(keys)), index=pd.MultiIndex.from_frame(keys[["sku", "site"]]))
    rows = kpos.loc[pd.MultiIndex.from_frame(train[["sku", "site"]])].to_numpy()
    w = _week_pos(train["week_start"])
    Y[rows, w] = train["qty"].to_numpy(dtype=float)
    first = np.full(len(keys), -1, dtype=np.int64)
    fs = pd.DataFrame({"r": rows, "w": w}).groupby("r")["w"].min()
    first[fs.index.to_numpy()] = fs.to_numpy()
    return Y, first


# ---- features -----------------------------------------------------------------------

def _calendar(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ISO week-of-year and month for week indices (dates = START + 7 * idx days)."""
    dates = config.START_DATE + pd.to_timedelta(7 * idx, unit="D")
    dt = pd.DatetimeIndex(dates)
    return dt.isocalendar().week.to_numpy(dtype=float), dt.month.to_numpy(dtype=float)


def _window(Yh: np.ndarray, w: int):
    W = Yh[:, max(0, Yh.shape[1] - w):]
    cnt = (~np.isnan(W)).sum(axis=1)
    tot = np.nansum(W, axis=1)
    mean = np.divide(tot, cnt, out=np.full(len(W), np.nan), where=cnt > 0)
    zero_frac = np.divide((W == 0).sum(axis=1), cnt, out=np.full(len(W), np.nan), where=cnt > 0)
    dev2 = np.nansum((W - mean[:, None]) ** 2, axis=1)
    std = np.sqrt(np.divide(dev2, cnt, out=np.full(len(W), np.nan), where=cnt > 0))
    return mean, std, zero_frac


def _lag(Yh: np.ndarray, k: int) -> np.ndarray:
    j = Yh.shape[1] - k  # column of week T - k
    if j < 0:
        return np.full(len(Yh), np.nan)
    return Yh[:, j]


def base_features(Y: np.ndarray, first: np.ndarray, t0: int, static: pd.DataFrame):
    """Features for every key that has sales before week index t0, using only columns < t0.

    Returns (rows, scale, frame) where frame holds the h-independent features.
    """
    rows = np.where((first >= 0) & (first < t0))[0]
    Yh = Y[rows, :t0]  # the only slice of history used: weeks strictly before T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        scale = _window(Yh, 13)[0] + 1.0
        f = {}
        for k in LAG_SET:
            f[f"lag_{k}"] = _lag(Yh, k) / scale
        for w in (4, 13, 26, 52):
            f[f"roll_mean_{w}"] = _window(Yh, w)[0] / scale
        f["roll_std_13"] = _window(Yh, 13)[1] / scale
        f["roll_zero_13"] = _window(Yh, 13)[2]
        f["roll_zero_52"] = _window(Yh, 52)[2]
    pos = np.nan_to_num(Yh) > 0
    any_pos = pos.any(axis=1)
    f["weeks_since_nz"] = np.where(any_pos, np.argmax(pos[:, ::-1], axis=1).astype(float), np.nan)
    f["age"] = (t0 - first[rows]).astype(float)
    f["log_scale"] = np.log(scale)
    stat = static.iloc[rows].reset_index(drop=True)
    frame = pd.DataFrame(f)
    for c in CAT_COLS:
        frame[c] = stat[c].to_numpy()
    return rows, scale, frame


def examples_for_origin_index(Y: np.ndarray, first: np.ndarray, t0: int, static: pd.DataFrame,
                              with_target: bool) -> pd.DataFrame:
    """All (series, h) examples for feature origin t0. Target columns: y_raw, row (key index), scale."""
    rows, scale, base = base_features(Y, first, t0, static)
    len(rows)
    H = config.HORIZON_WEEKS
    parts = []
    for h in range(1, H + 1):
        tt = t0 + h - 1  # target week index
        block = base.copy()
        ly_idx = tt - 52
        if ly_idx >= 0:
            block["ly_same_week"] = Y[rows, ly_idx] / scale  # index < t0 (h <= 12)
        else:
            block["ly_same_week"] = np.nan
        woy, month = _calendar(np.array([tt]))
        block["woy"] = woy[0]
        block["month"] = month[0]
        block["h"] = float(h)
        block["row"] = rows
        block["scale"] = scale
        block["target_week"] = tt
        if with_target:
            if tt >= Y.shape[1]:
                raise ValueError(f"target week {tt} not inside the training matrix")
            block["y_raw"] = Y[rows, tt]
        parts.append(block)
    out = pd.concat(parts, ignore_index=True)
    out["row"] = out["row"].astype("int64")
    return out


def training_examples(Y: np.ndarray, first: np.ndarray, origin_idx: int, static: pd.DataFrame):
    """Examples from training origins T = O - 12 - 4k (k = 0..23), all targets < O."""
    frames = []
    for k in range(N_TRAIN_ORIGINS):
        t0 = origin_idx - LEAD - STEP * k
        if t0 < 1:
            break
        last_target = t0 + config.HORIZON_WEEKS - 1
        if last_target >= origin_idx:
            raise ValueError(f"training origin {t0} has target week {last_target} >= origin {origin_idx}")
        frames.append(examples_for_origin_index(Y, first, t0, static, with_target=True))
    return pd.concat(frames, ignore_index=True)


def to_matrix(ex: pd.DataFrame, static: pd.DataFrame, levels: dict[str, list]) -> pd.DataFrame:
    X = ex[FEATURES].copy()
    for c in CAT_COLS:
        X[c] = pd.Categorical(static[c].to_numpy()[ex["row"].to_numpy()], categories=levels[c])
    return X


# ---- fit and predict -----------------------------------------------------------------

def training_matrix(demand: pd.DataFrame, keys: pd.DataFrame, static: pd.DataFrame,
                    origin: pd.Timestamp, levels: dict[str, list]):
    """(X, y_scaled, examples) for origin. Slices demand to weeks < origin itself."""
    train = common.train_slice(demand, origin)
    Y, first = dense_history(train, keys, origin)
    ex = training_examples(Y, first, common.week_index(origin), static)
    X = to_matrix(ex, static, levels)
    y = (ex["y_raw"] / ex["scale"]).to_numpy()
    return X, y, ex


def prediction_matrix(demand: pd.DataFrame, keys: pd.DataFrame, static: pd.DataFrame,
                      origin: pd.Timestamp, levels: dict[str, list]):
    """(X, examples) for the forecast at origin: features from weeks < origin only."""
    train = common.train_slice(demand, origin)
    Y, first = dense_history(train, keys, origin)
    pred = examples_for_origin_index(Y, first, common.week_index(origin), static, with_target=False)
    return to_matrix(pred, static, levels), pred


def fit_predict(demand: pd.DataFrame, keys: pd.DataFrame, static: pd.DataFrame,
                origin: pd.Timestamp, levels: dict[str, list], timings: dict) -> pd.DataFrame:
    """Train three quantile models for origin and return the lgbm forecast frame.

    demand: full weekly demand; only weeks < origin are used (sliced and asserted inside).
    keys: sku, site of the series with history at the origin (row order of the matrix).
    static: aligned with keys: category, site, abc, sb_class (NaN where unknown).
    """
    t0_clock = time.time()
    X, y, _ = training_matrix(demand, keys, static, origin, levels)
    if not np.isfinite(y).all():
        raise ValueError("non-finite scaled targets")
    log.info("lgbm origin %s: %d training rows, %d features", origin.date(), len(X), X.shape[1])
    Xp, pred = prediction_matrix(demand, keys, static, origin, levels)

    preds = {}
    for tau in config.QUANTILES:
        params = dict(PARAMS, alpha=float(tau))
        data = lgb.Dataset(X, label=y, categorical_feature=CAT_COLS, free_raw_data=False)
        booster = lgb.train(params, data, num_boost_round=N_ROUNDS)
        preds[tau] = booster.predict(Xp) * pred["scale"].to_numpy()

    timings["lgbm"] = timings.get("lgbm", 0.0) + (time.time() - t0_clock)
    return _assemble(pred, keys, preds, origin)


def _assemble(pred: pd.DataFrame, keys: pd.DataFrame, preds: dict, origin: pd.Timestamp) -> pd.DataFrame:
    rows = pred["row"].to_numpy()
    h = pred["h"].to_numpy().astype("int64")
    lo, mid, hi = common.finalize_quantiles(preds[0.1], preds[0.5], preds[0.9])
    return pd.DataFrame({
        "sku": keys["sku"].to_numpy()[rows], "site": keys["site"].to_numpy()[rows],
        "origin": origin, "week_start": origin + pd.to_timedelta(7 * (h - 1), unit="D"),
        "h": h, "model": "lgbm", "p10": lo, "p50": mid, "p90": hi,
    }).sort_values(["sku", "site", "h"]).reset_index(drop=True)
