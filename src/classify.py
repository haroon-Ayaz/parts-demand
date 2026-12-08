"""Stage 2: classify each (sku, site) series. Run: ``.venv/bin/python -m src.classify``.

Writes:
  artefacts/classes_backtest.parquet  computed on weeks with week_start < TEST_START only
  artefacts/classes_live.parquet      computed on all data
  results/class_summary.csv           counts and revenue share per abc x sb_class (live)
  results/class_vs_truth.csv          true_profile x sb_class counts (live). Evaluation only.

Definitions
-----------
* abc: SKU-level, by revenue summed over sites. Sorted descending; A while the cumulative share
  before the SKU is < 80%, B while < 95%, C otherwise. Every site of a SKU gets the SKU's class.
* xyz: CV (population std / mean) of weekly demand over the series' active span
  (first sale week to the last week of the slice, zeros included). X < 0.5, Y < 1.0, Z otherwise.
* adi: active-span weeks / non-zero weeks.
* cv2: (population std / mean)^2 of the non-zero weekly sizes.
* sb_class: Syntetos-Boylan with ADI cut-off 1.32 and CV^2 cut-off 0.49.
  smooth: ADI < 1.32 and CV^2 < 0.49; erratic: ADI < 1.32 and CV^2 >= 0.49;
  intermittent: ADI >= 1.32 and CV^2 < 0.49; lumpy: ADI >= 1.32 and CV^2 >= 0.49.
  Series with fewer than 2 non-zero weeks have no defined CV^2 (cv2 is NaN). Their class is
  'lumpy' if they have any demand, otherwise 'intermittent' (a single order is a lumpy event).
* is_new: fewer than 26 weeks of history in the slice.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger("src.classify")

ADI_CUT = 1.32
CV2_CUT = 0.49
ABC_A = 0.80
ABC_B = 0.95
XYZ_X = 0.5
XYZ_Y = 1.0
NEW_WEEKS = 26
OUT_COLS = ["sku", "site", "abc", "xyz", "adi", "cv2", "sb_class", "n_nonzero_weeks",
            "mean_weekly_qty", "revenue", "is_new"]


def revenue_by_series(sales: pd.DataFrame) -> pd.DataFrame:
    """sales: date, sku, site, qty, unit_price (clean). Returns sku, site, revenue."""
    rev = sales.assign(revenue=sales["qty"] * sales["unit_price"])
    return rev.groupby(["sku", "site"], as_index=False)["revenue"].sum()


def classify_series(demand: pd.DataFrame, revenue: pd.DataFrame) -> pd.DataFrame:
    """Pure classifier.

    demand: sku, site, week_start, qty. Must be a complete weekly grid per series inside the
            slice (as built by ``rules.build_demand_weekly``), so that row count = span weeks.
    revenue: sku, site, revenue for the same slice.
    """
    qty = demand["qty"].to_numpy(dtype=float)
    nz = (qty > 0).astype(float)
    frame = pd.DataFrame({
        "sku": demand["sku"].to_numpy(), "site": demand["site"].to_numpy(),
        "q": qty, "q2": qty * qty, "nz": nz, "q_nz": qty * nz, "q2_nz": qty * qty * nz,
    })
    agg = frame.groupby(["sku", "site"], sort=True).agg(
        n=("q", "size"), total=("q", "sum"), sumsq=("q2", "sum"),
        n_nz=("nz", "sum"), tot_nz=("q_nz", "sum"), sumsq_nz=("q2_nz", "sum"),
    ).reset_index()

    n = agg["n"].to_numpy(dtype=float)
    n_nz = agg["n_nz"].to_numpy(dtype=float)
    mean = agg["total"].to_numpy() / n
    var = np.maximum(agg["sumsq"].to_numpy() / n - mean ** 2, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.sqrt(var) / mean
        adi = np.where(n_nz > 0, n / n_nz, np.nan)
        m_nz = agg["tot_nz"].to_numpy() / n_nz
        var_nz = np.maximum(agg["sumsq_nz"].to_numpy() / n_nz - m_nz ** 2, 0.0)
        cv2 = np.where(n_nz >= 2, var_nz / m_nz ** 2, np.nan)

    xyz = np.select([cv < XYZ_X, cv < XYZ_Y], ["X", "Y"], default="Z")
    smooth_or_erratic = np.where(
        n_nz >= 2,
        np.select(
            [(adi >= ADI_CUT) & (cv2 >= CV2_CUT), (adi >= ADI_CUT), (cv2 >= CV2_CUT)],
            ["lumpy", "intermittent", "erratic"],
            default="smooth",
        ),
        np.where(n_nz >= 1, "lumpy", "intermittent"),
    )

    out = pd.DataFrame({
        "sku": agg["sku"].to_numpy(), "site": agg["site"].to_numpy(),
        "xyz": xyz, "adi": adi, "cv2": cv2, "sb_class": smooth_or_erratic,
        "n_nonzero_weeks": n_nz.astype("int64"), "mean_weekly_qty": mean,
        "is_new": n < NEW_WEEKS,
    })

    sku_rev = revenue.groupby("sku", as_index=False)["revenue"].sum()
    out = out.merge(revenue, on=["sku", "site"], how="left")
    out["revenue"] = out["revenue"].fillna(0.0)
    out["abc"] = _abc(sku_rev, out)
    return out[OUT_COLS]


def _abc(sku_rev: pd.DataFrame, series: pd.DataFrame) -> np.ndarray:
    s = sku_rev.sort_values(["revenue", "sku"], ascending=[False, True]).reset_index(drop=True)
    total = s["revenue"].sum()
    before = (s["revenue"].cumsum() - s["revenue"]).to_numpy() / total if total > 0 else np.zeros(len(s))
    s = s.assign(abc=np.select([before < ABC_A, before < ABC_B], ["A", "B"], default="C"))
    return series["sku"].map(s.set_index("sku")["abc"]).to_numpy()


def build_classes(demand: pd.DataFrame, sales: pd.DataFrame, slice_end_week: pd.Timestamp | None) -> pd.DataFrame:
    """Classify the data up to and including ``slice_end_week`` (None = all data)."""
    if slice_end_week is not None:
        demand = demand.loc[demand["week_start"] < slice_end_week]
        sales = sales.loc[sales["date"] < slice_end_week]
    demand = demand.loc[demand.groupby(["sku", "site"])["qty"].transform("sum") > 0]
    rev = revenue_by_series(sales)
    return classify_series(demand, rev)


def crosstab_vs_truth(live: pd.DataFrame) -> pd.DataFrame:
    truth = pd.read_csv(config.GROUND_TRUTH / "sku_truth.csv", usecols=["sku", "true_profile"])
    m = live.merge(truth, on="sku", how="left")
    return pd.crosstab(m["true_profile"], m["sb_class"], margins=True)


def summary(live: pd.DataFrame) -> pd.DataFrame:
    total = live["revenue"].sum()
    g = live.groupby(["abc", "sb_class"]).agg(n_series=("sku", "size"), revenue=("revenue", "sum")).reset_index()
    g["revenue_share"] = g["revenue"] / total if total else 0.0
    return g


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    t0 = time.time()
    config.ensure_dirs()
    demand = pd.read_parquet(config.CLEAN / "demand_weekly.parquet")
    sales = pd.read_parquet(config.CLEAN / "sales_lines.parquet", columns=["date", "sku", "site", "qty", "unit_price"])

    backtest = build_classes(demand, sales, config.TEST_START)
    live = build_classes(demand, sales, None)
    backtest.to_parquet(config.ARTEFACTS / "classes_backtest.parquet", index=False)
    live.to_parquet(config.ARTEFACTS / "classes_live.parquet", index=False)

    config.RESULTS.mkdir(parents=True, exist_ok=True)
    summary(live).to_csv(config.RESULTS / "class_summary.csv", index=False)
    crosstab_vs_truth(live).to_csv(config.RESULTS / "class_vs_truth.csv")
    log.info("classified: backtest %d series, live %d series in %.1fs",
             len(backtest), len(live), time.time() - t0)
    print(f"classify done in {time.time() - t0:.1f}s: backtest {len(backtest):,} series, live {len(live):,} series")
    print(summary(live).to_string(index=False))


if __name__ == "__main__":
    main()
