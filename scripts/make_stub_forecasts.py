"""STUB forecasts for developing Stage 4 and 5 before the real forecast stage exists.

Writes files with the PLAN.md Stage 3 schema to a scratch directory (default artefacts/_stub/):
  forecasts_backtest.parquet  model='routed' rows at every BACKTEST_ORIGIN
  forecasts_live.parquet      model='stub_trailing_mean' rows at LIVE_ORIGIN
p50 = mean of the trailing 12 weeks before the origin; p10 / p90 = Poisson 10th / 90th percentiles.
Only history with week_start < origin is used. Series with no sale before an origin get no rows,
so the naive fallback path is exercised.

These numbers are NOT results. Never write to artefacts/forecasts_*.parquet from here.
Run: .venv/bin/python scripts/make_stub_forecasts.py [--out DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config
from src.recommend import N_WEEKS, WEEK0, series_keys, weekly_matrix

TRAIL = 12


def stub_frame(W: np.ndarray, keys: pd.DataFrame, origin: pd.Timestamp, model: str) -> pd.DataFrame:
    o = int((origin - WEEK0).days // 7)
    hist = W[:, max(0, o - TRAIL):o]
    has_hist = (W[:, :o] > 0).any(axis=1) if o > 0 else np.zeros(len(keys), bool)
    mean = hist.mean(axis=1)[has_hist]
    p10 = poisson.ppf(0.1, mean)
    p50 = mean
    p90 = poisson.ppf(0.9, mean)
    lo = np.minimum(np.minimum(p10, p50), p90)
    hi = np.maximum(np.maximum(p10, p50), p90)
    rows = []
    sub = keys.loc[has_hist, ["sku", "site"]].reset_index(drop=True)
    for h in range(1, config.HORIZON_WEEKS + 1):
        df = sub.copy()
        df["origin"] = origin
        df["week_start"] = origin + pd.Timedelta(weeks=h - 1)
        df["h"] = h
        df["model"] = model
        df["p10"] = np.clip(lo, 0, None)
        df["p50"] = np.clip(p50, 0, None)
        df["p90"] = np.clip(hi, 0, None)
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    return out[["sku", "site", "origin", "week_start", "h", "model", "p10", "p50", "p90"]]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(config.ARTEFACTS / "_stub"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dw = pd.read_parquet(config.CLEAN / "demand_weekly.parquet")
    keys = series_keys(dw)
    W = weekly_matrix(dw, keys, n_cols=N_WEEKS)

    bt = pd.concat([stub_frame(W, keys, o, "routed") for o in config.BACKTEST_ORIGINS], ignore_index=True)
    live = stub_frame(W, keys, config.LIVE_ORIGIN, "stub_trailing_mean")
    bt.to_parquet(out / "forecasts_backtest.parquet", index=False)
    live.to_parquet(out / "forecasts_live.parquet", index=False)
    print(f"STUB forecasts written to {out}: backtest {len(bt)} rows over "
          f"{bt['origin'].nunique()} origins; live {len(live)} rows ({live[['sku','site']].drop_duplicates().shape[0]} series)")


if __name__ == "__main__":
    main()
