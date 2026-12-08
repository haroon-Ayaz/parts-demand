"""Statistical baselines via statsforecast: seasonal naive and AutoETS.

Intervals: SeasonalNaive and AutoETS return native 80% intervals (lo-80 / hi-80 -> P10 / P90).
P50 is the point forecast (the mean) for every statsforecast model; this is an approximation, documented
in results/forecast_notes.md. Series that are too short for the seasonal model use a non-seasonal fallback.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, HistoricAverage, SeasonalNaive, WindowAverage

from src import config
from src.forecast import common
from src.forecast.intermittent import nb_quantiles, series_dispersion

log = logging.getLogger("src.forecast.baselines")

SEASON = 52
N_JOBS = -1  # statsforecast workers; tests set 1
SHORT_FALLBACK_WINDOW = 12
ETS_SEASON_LONG = 52   # set by the timing decision, see results/forecast_notes.md
ETS_MIN_WEEKS_SEASONAL = 2 * 52  # AutoETS needs two full seasons to estimate seasonality


def to_statsforecast(train: pd.DataFrame) -> pd.DataFrame:
    """sku, site, week_start, qty -> unique_id, ds, y (sorted, contiguous per series)."""
    out = pd.DataFrame({
        "unique_id": train["sku"].to_numpy() + "|" + train["site"].to_numpy(),
        "ds": train["week_start"].to_numpy(),
        "y": train["qty"].to_numpy(dtype=float),
    })
    return out.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def history_keys(train: pd.DataFrame) -> pd.DataFrame:
    """Series with at least one week of history before the origin, sorted, with their week count."""
    k = (train.groupby(["sku", "site"], sort=True)["qty"].size().rename("n_weeks")
         .reset_index())
    k["unique_id"] = k["sku"] + "|" + k["site"]
    return k.sort_values("unique_id").reset_index(drop=True)


def run_statsforecast(models: list, sf_df: pd.DataFrame, origin: pd.Timestamp,
                      level: list[int] | None = None) -> pd.DataFrame:
    """Run statsforecast and return the raw output frame (unique_id, ds, model columns)."""
    sf = StatsForecast(models=models, freq="W-MON", n_jobs=N_JOBS)
    kwargs = {"df": sf_df, "h": config.HORIZON_WEEKS}
    if level is not None:
        kwargs["level"] = level
    out = sf.forecast(**kwargs)
    # the first forecast week must be the origin (training ends the week before)
    first = out["ds"].min()
    if first != origin:
        raise ValueError(f"statsforecast first forecast week {first} != origin {origin}")
    return out


def _matrix(out: pd.DataFrame, col: str, uid_order: np.ndarray) -> np.ndarray:
    """Pivot a statsforecast output column to (n_series x H), rows aligned to uid_order."""
    p = out.pivot(index="unique_id", columns="ds", values=col)
    p = p.reindex(uid_order)
    if p.isna().any().any():
        raise ValueError(f"missing forecasts for column {col}")
    return p.to_numpy(dtype=float)


def _split_keys(uid_order: np.ndarray) -> pd.DataFrame:
    parts = pd.Series(uid_order).str.split("|", n=1, expand=True)
    return pd.DataFrame({"sku": parts[0].to_numpy(), "site": parts[1].to_numpy()})


def native_quantiles(models_long, sf_df, origin, model_col: str, lo_col: str, hi_col: str,
                     uid_order: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out = run_statsforecast(models_long, sf_df, origin, level=[80])
    p50 = _matrix(out, model_col, uid_order)
    p10 = _matrix(out, lo_col, uid_order)
    p90 = _matrix(out, hi_col, uid_order)
    return p10, p50, p90


def short_mean_quantiles(train: pd.DataFrame, origin: pd.Timestamp, sf_part: pd.DataFrame,
                         ids: np.ndarray) -> np.ndarray:
    """Mean forecast for short series (no native intervals). WindowAverage(12) needs 12 weeks of
    history (it returns NaN otherwise), so series with 12+ weeks use it and shorter ones use
    HistoricAverage (mean of their whole history). Returns the mean matrix aligned to ids."""
    H = config.HORIZON_WEEKS
    n_weeks = history_keys(train).set_index("unique_id")["n_weeks"]
    long_ids = np.array([u for u in ids if n_weeks.loc[u] >= SHORT_FALLBACK_WINDOW])
    short_ids = np.array([u for u in ids if n_weeks.loc[u] < SHORT_FALLBACK_WINDOW])
    mean = np.full((len(ids), H), np.nan)
    pos = pd.Series(np.arange(len(ids)), index=ids)
    for grp, model, name in [(long_ids, WindowAverage(window_size=SHORT_FALLBACK_WINDOW), "WindowAverage"),
                             (short_ids, HistoricAverage(), "HistoricAverage")]:
        if not len(grp):
            continue
        part = sf_part.loc[sf_part["unique_id"].isin(set(grp))]
        out = run_statsforecast([model], part, origin)
        mean[pos.loc[grp].to_numpy()] = _matrix(out, name, grp)
    if np.isnan(mean).any():
        raise ValueError("short-history mean forecast has missing values")
    return mean


def seasonal_naive(train: pd.DataFrame, origin: pd.Timestamp, timings: dict) -> pd.DataFrame:
    """SeasonalNaive(52) where at least 52 weeks of history exist; WindowAverage(12) otherwise.

    Intervals: native for SeasonalNaive; for the WindowAverage fallback (no native intervals) a
    negative binomial around the mean with the series' own dispersion.
    """
    t0 = time.time()
    sf_all = to_statsforecast(train)
    hk = history_keys(train)
    uid_order = hk["unique_id"].to_numpy()
    long_ids = set(hk.loc[hk["n_weeks"] >= SEASON, "unique_id"])
    is_long = sf_all["unique_id"].isin(long_ids).to_numpy()

    H = config.HORIZON_WEEKS
    n = len(uid_order)
    p10 = np.full((n, H), np.nan)
    p50 = np.full((n, H), np.nan)
    p90 = np.full((n, H), np.nan)
    pos = pd.Series(np.arange(n), index=uid_order)

    long_df = sf_all.loc[is_long]
    if len(long_df):
        lids = long_df["unique_id"].unique()
        a10, a50, a90 = native_quantiles([SeasonalNaive(season_length=SEASON)], long_df, origin,
                                         "SeasonalNaive", "SeasonalNaive-lo-80", "SeasonalNaive-hi-80",
                                         lids)
        idx = pos.loc[lids].to_numpy()
        p10[idx], p50[idx], p90[idx] = a10, a50, a90

    short_df = sf_all.loc[~is_long]
    if len(short_df):
        sids = short_df["unique_id"].unique()
        mean = short_mean_quantiles(train, origin, short_df, sids)
        disp = series_dispersion(train).set_index("unique_id").loc[sids, "k"].to_numpy()
        idx = pos.loc[sids].to_numpy()
        p50[idx] = mean
        p10[idx] = nb_quantiles(mean, disp, 0.1)
        p90[idx] = nb_quantiles(mean, disp, 0.9)

    timings["seasonal_naive"] = timings.get("seasonal_naive", 0.0) + (time.time() - t0)
    log.info("seasonal_naive: %d long (SN52), %d short (WA12) series", len(long_ids), n - len(long_ids))
    keys = _split_keys(uid_order)
    return common.forecast_frame(keys, origin, "seasonal_naive", p10, p50, p90,
                                 np.arange(1, H + 1))


ETS_MIN_WEEKS = 8  # AutoETS raises "tiny datasets" below 8 observations (checked by probe)


def ets(train: pd.DataFrame, origin: pd.Timestamp, timings: dict) -> pd.DataFrame:
    """AutoETS. Histories of >= 2 seasons use season_length=ETS_SEASON_LONG; 8..103 weeks use a
    non-seasonal AutoETS (season_length=1); under 8 weeks use WindowAverage(12) with negative
    binomial intervals. Native 80% intervals from statsforecast for the AutoETS groups."""
    t0 = time.time()
    sf_all = to_statsforecast(train)
    hk = history_keys(train)
    uid_order = hk["unique_id"].to_numpy()
    hk.set_index("unique_id")["n_weeks"]
    seasonal_ids = set(hk.loc[hk["n_weeks"] >= ETS_MIN_WEEKS_SEASONAL, "unique_id"])
    tiny_ids = set(hk.loc[hk["n_weeks"] < ETS_MIN_WEEKS, "unique_id"])
    H = config.HORIZON_WEEKS
    n = len(uid_order)
    p10 = np.full((n, H), np.nan)
    p50 = np.full((n, H), np.nan)
    p90 = np.full((n, H), np.nan)
    pos = pd.Series(np.arange(n), index=uid_order)

    groups = [
        (sf_all["unique_id"].isin(seasonal_ids).to_numpy(), ETS_SEASON_LONG),
        (sf_all["unique_id"].isin(set(uid_order) - seasonal_ids - tiny_ids).to_numpy(), 1),
    ]
    for mask, season in groups:
        part = sf_all.loc[mask]
        if not len(part):
            continue
        ids = part["unique_id"].unique()
        a10, a50, a90 = native_quantiles([AutoETS(season_length=season)], part, origin,
                                         "AutoETS", "AutoETS-lo-80", "AutoETS-hi-80", ids)
        idx = pos.loc[ids].to_numpy()
        p10[idx], p50[idx], p90[idx] = a10, a50, a90

    tiny_df = sf_all.loc[sf_all["unique_id"].isin(tiny_ids).to_numpy()]
    if len(tiny_df):
        tids = tiny_df["unique_id"].unique()
        mean = short_mean_quantiles(train, origin, tiny_df, tids)
        disp = series_dispersion(train).set_index("unique_id").loc[tids, "k"].to_numpy()
        idx = pos.loc[tids].to_numpy()
        p50[idx] = mean
        p10[idx] = nb_quantiles(mean, disp, 0.1)
        p90[idx] = nb_quantiles(mean, disp, 0.9)

    timings["ets"] = timings.get("ets", 0.0) + (time.time() - t0)
    log.info("ets: %d seasonal(s=%d), %d non-seasonal, %d tiny (WA12 or HA fallback)",
             len(seasonal_ids), ETS_SEASON_LONG, n - len(seasonal_ids) - len(tiny_ids), len(tiny_ids))
    return common.forecast_frame(_split_keys(uid_order), origin, "ets", p10, p50, p90,
                                 np.arange(1, H + 1))
