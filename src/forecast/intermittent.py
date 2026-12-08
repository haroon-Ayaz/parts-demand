"""Intermittent-demand forecasters: Croston (classic) and TSB, via statsforecast.

statsforecast gives only point forecasts for these two models (no native intervals). P10 and P90 come
from a negative binomial with the model's mean and a per-series dispersion estimated on training data
(method of moments on the weekly qty). P50 is the point forecast (the mean), as for the other
statsforecast models. Quantiles are clipped and sorted by common.forecast_frame.

Why not ConformalIntervals: it needs extra refits per origin with n_windows backtests, and conformal
residuals on series that are zero for most weeks are degenerate. Not tested; NB chosen for runtime.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from scipy.stats import nbinom
from statsforecast.models import TSB, CrostonClassic

from src import config
from src.forecast import common

log = logging.getLogger("src.forecast.intermittent")

TSB_ALPHA = 0.1
K_MIN, K_MAX = 0.02, 1.0e4


def series_dispersion(train: pd.DataFrame) -> pd.DataFrame:
    """Per-series negative binomial size k from training weeks: var = m + m^2 / k.

    Returns sku, site, unique_id, mean, var, k. Series whose variance does not exceed the mean
    are treated as Poisson (k = K_MAX).
    """
    g = train.groupby(["sku", "site"], sort=True)["qty"]
    out = pd.DataFrame({"mean": g.mean(), "var": g.var(ddof=0)}).reset_index()
    m = out["mean"].to_numpy()
    v = out["var"].fillna(0.0).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(v > m, m ** 2 / np.where(v > m, v - m, 1.0), K_MAX)
    out["k"] = np.clip(k, K_MIN, K_MAX)
    out["unique_id"] = out["sku"] + "|" + out["site"]
    return out


def nb_quantiles(mu: np.ndarray, k: np.ndarray, tau: float) -> np.ndarray:
    """tau-quantile of NB(mean=mu, size=k) for each (series, horizon). mu: (n, H); k: (n,)."""
    mu = np.asarray(mu, dtype=float)
    kk = np.broadcast_to(np.asarray(k, dtype=float)[:, None], mu.shape)
    safe_mu = np.where(mu > 0, mu, 1.0)
    p = kk / (kk + safe_mu)
    q = nbinom.ppf(tau, kk, p)
    return np.where(mu > 0, q, 0.0)


def _point_and_quantiles(model, train: pd.DataFrame, origin: pd.Timestamp, model_col: str,
                         uid_order: np.ndarray, disp: pd.DataFrame):
    from src.forecast.baselines import _matrix, run_statsforecast, to_statsforecast

    sf_df = to_statsforecast(train)
    out = run_statsforecast([model], sf_df, origin)
    mean = _matrix(out, model_col, uid_order)
    k = disp.set_index("unique_id").loc[uid_order, "k"].to_numpy()
    p10 = nb_quantiles(mean, k, 0.1)
    p90 = nb_quantiles(mean, k, 0.9)
    return p10, mean, p90


def croston(train: pd.DataFrame, origin: pd.Timestamp, timings: dict) -> pd.DataFrame:
    return _run(CrostonClassic(), "CrostonClassic", "croston", train, origin, timings)


def tsb(train: pd.DataFrame, origin: pd.Timestamp, timings: dict) -> pd.DataFrame:
    return _run(TSB(alpha_d=TSB_ALPHA, alpha_p=TSB_ALPHA), "TSB", "tsb", train, origin, timings)


def _run(model, model_col: str, name: str, train: pd.DataFrame, origin: pd.Timestamp,
         timings: dict) -> pd.DataFrame:
    from src.forecast.baselines import _split_keys, history_keys

    t0 = time.time()
    hk = history_keys(train)
    uid_order = hk["unique_id"].to_numpy()
    disp = series_dispersion(train)
    p10, p50, p90 = _point_and_quantiles(model, train, origin, model_col, uid_order, disp)
    timings[name] = timings.get(name, 0.0) + (time.time() - t0)
    log.info("%s: %d series", name, len(uid_order))
    return common.forecast_frame(_split_keys(uid_order), origin, name, p10, p50, p90,
                                 np.arange(1, config.HORIZON_WEEKS + 1))
