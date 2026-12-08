"""Single source of truth for paths, dates, seeds and policy constants.

Every stage imports from here. Do not hard-code these values elsewhere.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"                  # legacy ERP CSV dumps (generated, contain faults)
GROUND_TRUTH = DATA / "ground_truth"  # what the generator broke, for scoring the cleaner
CLEAN = DATA / "clean"              # cleaned parquet tables
ARTEFACTS = ROOT / "artefacts"      # intermediate model outputs (parquet)
RESULTS = ROOT / "results"          # every figure / table the README cites
MLRUNS = ROOT / "mlruns"

# ---- Synthetic ERP shape -------------------------------------------------
N_SKUS = 2000
N_CUSTOMERS = 300
SITES = ["GB-NORTH", "GB-SOUTH", "IE-EAST"]  # generic UK + Ireland footprint
START_DATE = pd.Timestamp("2023-01-02")  # a Monday
END_DATE = pd.Timestamp("2025-12-28")    # a Sunday -> exactly 156 weeks
WEEK_FREQ = "W-MON"                      # weeks start Monday; week_start is the Monday
BOX_SIZE = 10                            # "BOX10" unit = 10 each

# ---- Time split (strict, no leakage) ------------------------------------
TEST_START = pd.Timestamp("2025-06-30")  # Monday; final 26 weeks are held out
VALID_START = TEST_START - pd.Timedelta(weeks=12)  # last 12 train weeks, for model routing
HORIZON_WEEKS = 12
QUANTILES = [0.1, 0.5, 0.9]
# Rolling forecast origins across the test period, every 4 weeks.
BACKTEST_ORIGINS = list(pd.date_range(TEST_START, END_DATE, freq="4W-MON"))
LIVE_ORIGIN = END_DATE + pd.Timedelta(days=1)  # 2025-12-29: "this week" for the buyer view

# ---- Inventory policy ----------------------------------------------------
SERVICE_LEVEL = 0.95
REVIEW_PERIOD_WEEKS = 1      # buyer reviews and orders weekly (Mondays)
CYCLE_STOCK_WEEKS = 4        # order-up-to adds this many weeks of mean demand
NAIVE_REORDER_WEEKS = 4      # naive rule: reorder when IP < 4 weeks' avg demand
NAIVE_LOOKBACK_WEEKS = 12    # naive rule averages the trailing 12 weeks

# ---- Cleaning -------------------------------------------------------------
LATE_GRACE_DAYS = 14         # a PO is late if first receipt > order + item lead time + 14 days


def ensure_dirs() -> None:
    for p in (RAW, GROUND_TRUTH, CLEAN, ARTEFACTS, RESULTS):
        p.mkdir(parents=True, exist_ok=True)
