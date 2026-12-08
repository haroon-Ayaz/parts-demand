"""Score the cleaning rules against ground truth: ``.venv/bin/python -m src.clean.score``.

Evaluation only. The cleaning rules never read ground truth; this module does, after the fact.

Writes:
  results/cleaning_scores.csv        per fault_type precision / recall vs faults.csv
  results/cleaning_scores_extra.csv  lead-time imputation MAE, duplicate-SKU pair precision / recall
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger("src.clean.score")

NOTES = {
    "duplicate_line": "truth key is the copy's line_id; the lowest line_id is kept, so the copy is dropped",
    "return_negative_qty": "returns separated by qty < 0",
    "uom_box": "every BOX10 line is converted; truth counts only the seeded BOX10 lines",
    "uom_dirty_label": "any label not already 'EA'/'BOX10' is flagged",
    "duplicate_sku": "duplicates found by text + size + cost + lead-time + sales-overlap gates",
    "missing_lead_time": "blank lead times on duplicate SKUs are discarded with the duplicate, "
                         "so they are not reachable; recall_reachable excludes them",
    "snapshot_gap": "only gaps inside each series' first..last snapshot range are detectable",
    "negative_stock": "clipped to 0 per snapshot row",
    "late_receipt": "late = first receipt > order + lead time + 14-day grace; truth is +2-6 weeks",
    "partial_delivery": "2+ receipt rows per po_id",
}


def score_faults(flags: pd.DataFrame, faults: pd.DataFrame, dup_skus: set[str]) -> pd.DataFrame:
    rows = []
    for ft, g in faults.groupby("fault_type", sort=True):
        truth = set(g["key"])
        flagged = set(flags.loc[flags["fault_type"] == ft, "key"])
        tp = len(truth & flagged)
        if ft == "missing_lead_time":
            reachable = {k for k in truth if k not in dup_skus}
        else:
            reachable = truth
        rows.append({
            "fault_type": ft,
            "n_truth": len(truth),
            "n_flagged": len(flagged),
            "true_positives": tp,
            "precision": round(tp / len(flagged), 4) if flagged else np.nan,
            "recall": round(tp / len(truth), 4) if truth else np.nan,
            "n_reachable": len(reachable),
            "recall_reachable": round(len(reachable & flagged) / len(reachable), 4) if reachable else np.nan,
            "note": NOTES.get(ft, ""),
        })
    # flagged fault types with no truth at all (should not happen, but report them)
    for ft in sorted(set(flags["fault_type"]) - set(faults["fault_type"])):
        n = int((flags["fault_type"] == ft).sum())
        rows.append({"fault_type": ft, "n_truth": 0, "n_flagged": n, "true_positives": 0,
                     "precision": 0.0, "recall": np.nan, "n_reachable": 0, "recall_reachable": np.nan,
                     "note": NOTES.get(ft, "")})
    return pd.DataFrame(rows)


def score_lead_times(item_clean: pd.DataFrame, sku_truth: pd.DataFrame) -> dict:
    imp = item_clean.loc[item_clean["lead_time_source"] != "erp", ["sku", "lead_time_days", "lead_time_source"]]
    m = imp.merge(sku_truth[["sku", "true_lead_time_days"]], on="sku", how="left")
    err = (m["lead_time_days"] - m["true_lead_time_days"]).abs()
    out = {"lead_time_mae_imputed_days": round(float(err.mean()), 2),
           "lead_time_n_imputed": len(m),
           "lead_time_median_abs_err_days": round(float(err.median()), 2)}
    for src, g in m.assign(err=err).groupby("lead_time_source"):
        out[f"lead_time_mae_{src}_days"] = round(float(g["err"].mean()), 2)
        out[f"lead_time_n_{src}"] = len(g)
    return out


def score_duplicate_pairs(sku_map: pd.DataFrame, dup_truth: pd.DataFrame) -> dict:
    truth = set(map(tuple, dup_truth[["canonical_sku", "duplicate_sku"]].itertuples(index=False)))
    found = set(map(tuple, sku_map[["canonical_sku", "duplicate_sku"]].itertuples(index=False)))
    tp = len(truth & found)
    return {
        "dup_pairs_truth": len(truth),
        "dup_pairs_found": len(found),
        "dup_pairs_true_positives": tp,
        "dup_pair_precision": round(tp / len(found), 4) if found else np.nan,
        "dup_pair_recall": round(tp / len(truth), 4) if truth else np.nan,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    flags = pd.read_parquet(config.CLEAN / "flags.parquet")
    faults = pd.read_csv(config.GROUND_TRUTH / "faults.csv", dtype=str)
    sku_truth = pd.read_csv(config.GROUND_TRUTH / "sku_truth.csv")
    dup_truth = pd.read_csv(config.GROUND_TRUTH / "dup_sku_pairs.csv")
    item_clean = pd.read_parquet(config.CLEAN / "item_master.parquet")
    sku_map = pd.read_parquet(config.CLEAN / "sku_map.parquet")

    dup_skus = set(dup_truth["duplicate_sku"])
    scores = score_faults(flags, faults, dup_skus)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(config.RESULTS / "cleaning_scores.csv", index=False)

    extra = {**score_lead_times(item_clean, sku_truth), **score_duplicate_pairs(sku_map, dup_truth)}
    pd.DataFrame([{"metric": k, "value": v} for k, v in extra.items()]).to_csv(
        config.RESULTS / "cleaning_scores_extra.csv", index=False)

    print(scores[["fault_type", "n_truth", "n_flagged", "true_positives", "precision", "recall",
                  "recall_reachable"]].to_string(index=False))
    for k, v in extra.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
