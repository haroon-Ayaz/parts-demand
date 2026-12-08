"""Stage 1 cleaning rules. One pure function per rule.

Every rule takes DataFrames and returns ``(result, flags)`` where ``flags`` is a dict
``{fault_type: [key, ...]}``. Rules never read ground truth. ``__main__`` writes the flags and the
cleaning log; ``score.py`` compares flags to ground truth afterwards.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from src import config

log = logging.getLogger(__name__)

Flags = dict[str, list[str]]

# ---- rule 1: UoM -----------------------------------------------------------
UOM_LABELS = {"EA": "EA", "EACH": "EA", "BOX10": "BOX10"}  # stripped, upper-cased labels

# ---- rule 4: duplicate SKUs ------------------------------------------------
# Abbreviations seen in duplicate-SKU descriptions (checked against item_master.csv
# abbreviations; the rule never reads ground truth). Expanded before comparing words.
ABBREVIATIONS = {
    "BRG": "BEARING", "BL": "BALL", "BLT": "BELT", "RLY": "RELAY", "FLTER": "FILTER",
    "FLTR": "FILTER", "HX": "HEX", "STL": "STEEL", "PLTD": "PLATED", "ZN": "ZINC",
    "HYD": "HYDRAULIC", "RLR": "ROLLER", "DRV": "DRIVE", "DTY": "DUTY", "HVY": "HEAVY",
    "SLD": "SEALED", "SL": "SEAL", "SHFT": "SHAFT", "GRD": "GUARD", "TMG": "TIMING",
    "SPR": "SPRING", "CYL": "CYLINDER", "VLV": "VALVE", "FLG": "FLANGE", "TPR": "TAPER",
    "SCR": "SCREW", "FLT": "FLAT",
}
# Word-level text similarity floor (token_sort_ratio on expanded words, 0-100). Size tokens,
# cost and lead time do most of the work; this only has to tolerate residual wording.
TEXT_THRESHOLD = 70.0

# ---- rule 7: late receipts -------------------------------------------------
LATE_GRACE_DAYS = config.LATE_GRACE_DAYS


def _keys(values) -> list[str]:
    return [str(v) for v in values]


def _sku_keys(sku: pd.Series, site: pd.Series, date: pd.Series) -> np.ndarray:
    d = pd.to_datetime(date).dt.strftime("%Y-%m-%d")
    return (sku.astype(str) + "|" + site.astype(str) + "|" + d).to_numpy()


def complete_weekly_grid(ranges: pd.DataFrame, key_cols: list[str], start: str, end: str) -> pd.DataFrame:
    """Every (key, Monday) from ``ranges[start]`` to ``ranges[end]`` inclusive, vectorised."""
    n_weeks = ((ranges[end] - ranges[start]).dt.days // 7 + 1).to_numpy()
    total = int(n_weeks.sum())
    rep = np.repeat(np.arange(len(ranges)), n_weeks)
    offsets = np.arange(total) - np.repeat(np.cumsum(n_weeks) - n_weeks, n_weeks)
    out = {c: ranges[c].to_numpy()[rep] for c in key_cols}
    out["date"] = ranges[start].to_numpy()[rep] + (offsets * 7).astype("timedelta64[D]")
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Rule 1: normalise UoM labels, convert BOX10 to each
# ---------------------------------------------------------------------------
def normalise_uom(lines: pd.DataFrame) -> tuple[pd.DataFrame, Flags]:
    raw = lines["uom"].astype(str).to_numpy()
    stripped_upper = pd.Series(raw).str.strip().str.upper()
    uniq = stripped_upper.unique()
    mapping = {u: UOM_LABELS.get(u, u) for u in uniq}
    unknown = [u for u in uniq if u not in UOM_LABELS]
    if unknown:
        log.warning("unknown UoM labels left untouched (validation will reject): %s", unknown)
    canon = stripped_upper.map(mapping).to_numpy()
    dirty = raw != canon  # label was not already the canonical spelling
    box = canon == "BOX10"
    qty = lines["qty"].to_numpy() * np.where(box, config.BOX_SIZE, 1)
    out = lines.assign(qty=qty.astype("int64"), uom=np.where(box, "EA", canon))
    flags: Flags = {
        "uom_dirty_label": _keys(lines["line_id"].to_numpy()[dirty]),
        "uom_box": _keys(lines["line_id"].to_numpy()[box]),
    }
    return out, flags


# ---------------------------------------------------------------------------
# Rule 2: deduplicate lines on (order_id, line_no, sku, qty, date)
# ---------------------------------------------------------------------------
def dedupe_lines(lines: pd.DataFrame) -> tuple[pd.DataFrame, Flags]:
    ordered = lines.sort_values("line_id", kind="stable").reset_index(drop=True)
    dup = ordered.duplicated(subset=["order_id", "line_no", "sku", "qty", "date"], keep="first")
    flags: Flags = {"duplicate_line": _keys(ordered.loc[dup, "line_id"])}
    return ordered.loc[~dup].reset_index(drop=True), flags


# ---------------------------------------------------------------------------
# Rule 3: separate returns (qty < 0) from demand
# ---------------------------------------------------------------------------
def split_returns(lines: pd.DataFrame) -> tuple[tuple[pd.DataFrame, pd.DataFrame], Flags]:
    sales = lines.loc[lines["qty"] > 0].reset_index(drop=True)
    returns = lines.loc[lines["qty"] < 0].reset_index(drop=True)
    flags: Flags = {"return_negative_qty": _keys(returns["line_id"])}
    return (sales, returns), flags


# ---------------------------------------------------------------------------
# Rule 4: merge duplicate SKUs
# ---------------------------------------------------------------------------
def split_description(text: str) -> tuple[str, str]:
    """Return (expanded words, sorted size tokens). Size tokens are any token containing a digit."""
    s = str(text).upper().replace('"', "IN")
    s = re.sub(r"[^A-Z0-9/. ]+", " ", s)
    words, sizes = [], []
    for tok in s.split():
        if re.search(r"\d", tok):
            sizes.append(tok)
        else:
            words.append(ABBREVIATIONS.get(tok, tok))
    return " ".join(words), "|".join(sorted(sizes))


def find_duplicate_skus(
    item_master: pd.DataFrame, sales: pd.DataFrame, text_threshold: float = TEXT_THRESHOLD
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return (candidate pairs, {duplicate_sku: canonical_sku}).

    Gates, all within one category:
      * RapidFuzz token_sort_ratio on expanded words >= ``text_threshold``
      * identical size-token multiset (hard: 1/2in vs 3/4in, M8 vs M10 are never merged)
      * identical unit_cost (the duplicate carries the same cost; text alone matches 13k pairs)
      * identical lead_time_days where both are present
      * when both SKUs have sales, their active spans overlap
    Canonical = the SKU with more sales lines (longer sales history); ties go to the lower SKU.
    Greedy by score: a SKU is merged at most once and a merged SKU cannot become canonical.
    """
    im = item_master.reset_index(drop=True)
    parsed = [split_description(d) for d in im["description"]]
    words = np.array([p[0] for p in parsed], dtype=object)
    sizes = np.array([p[1] for p in parsed], dtype=object)
    cost = im["unit_cost"].to_numpy(dtype=float)
    lead = pd.to_numeric(im["lead_time_days"]).to_numpy(dtype=float)
    span = sales.groupby("sku")["date"].agg(["min", "max", "size"]).reindex(im["sku"])
    first = span["min"].to_numpy()
    last = span["max"].to_numpy()
    n_lines = span["size"].fillna(0).to_numpy(dtype=int)
    has = ~pd.isna(first)
    skus = im["sku"].to_numpy(dtype=object)

    rows = []
    for idx in im.groupby("category", sort=True).indices.values():
        if len(idx) < 2:
            continue
        w = words[idx]
        score_mat = process.cdist(w, w, scorer=fuzz.token_sort_ratio, dtype=np.float32)
        i, j = np.triu_indices(len(idx), k=1)
        a, b = idx[i], idx[j]
        score = score_mat[i, j]
        ok = score >= text_threshold
        ok &= sizes[a] == sizes[b]
        ok &= cost[a] == cost[b]
        ok &= np.isnan(lead[a]) | np.isnan(lead[b]) | (lead[a] == lead[b])
        both = has[a] & has[b]
        overlap = (first[a] <= last[b]) & (first[b] <= last[a])
        ok &= ~both | overlap
        for k in np.flatnonzero(ok):
            x, y = skus[a[k]], skus[b[k]]
            # canonical = more sales lines, then lower SKU id
            if (n_lines[a[k]], -int(x[4:])) >= (n_lines[b[k]], -int(y[4:])):
                canon, dup = x, y
            else:
                canon, dup = y, x
            rows.append((im.loc[a[k], "category"], canon, dup, float(score[k])))

    pairs = pd.DataFrame(rows, columns=["category", "canonical_sku", "duplicate_sku", "score"])
    pairs = pairs.sort_values(["score", "duplicate_sku"], ascending=[False, True]).reset_index(drop=True)
    mapping: dict[str, str] = {}
    canonicals: set[str] = set()
    kept = []
    for r in pairs.itertuples(index=False):
        if r.duplicate_sku in mapping or r.duplicate_sku in canonicals or r.canonical_sku in mapping:
            continue
        mapping[r.duplicate_sku] = r.canonical_sku
        canonicals.add(r.canonical_sku)
        kept.append(r)
    kept_df = pd.DataFrame(kept, columns=pairs.columns)
    return kept_df, mapping


def merge_duplicate_skus(
    item_master: pd.DataFrame,
    sales: pd.DataFrame,
    returns: pd.DataFrame,
    stock: pd.DataFrame,
    pos: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], Flags, dict[str, str]]:
    """Map duplicates to canonical in every table. Stock on_hand is summed per (sku, site, date).

    Returns ({table: frame}, flags, mapping). ``mapping`` is {duplicate_sku: canonical_sku}.
    """
    pairs, mapping = find_duplicate_skus(item_master, sales)
    flags: Flags = {"duplicate_sku": _keys(sorted(mapping))}
    sales2 = sales.assign(sku=sales["sku"].replace(mapping))
    returns2 = returns.assign(sku=returns["sku"].replace(mapping))
    pos2 = pos.assign(sku=pos["sku"].replace(mapping))
    stock2 = stock.assign(sku=stock["sku"].replace(mapping))
    stock2 = (
        stock2.groupby(["sku", "site", "date"], as_index=False)
        .agg(on_hand=("on_hand", "sum"), was_negative=("was_negative", "any"),
             was_imputed=("was_imputed", "any"))
    )
    canon_rows = item_master.loc[~item_master["sku"].isin(mapping.keys())].reset_index(drop=True)
    merged = pairs.groupby("canonical_sku")["duplicate_sku"].apply(lambda s: ";".join(sorted(s)))
    canon_rows = canon_rows.assign(merged_skus=canon_rows["sku"].map(merged).fillna(""))
    tables = {"item_master": canon_rows, "sales": sales2, "returns": returns2,
              "stock": stock2, "pos": pos2, "pairs": pairs}
    return tables, flags, mapping


# ---------------------------------------------------------------------------
# Rule 5: impute missing lead times
# ---------------------------------------------------------------------------
def impute_lead_times(
    item_master: pd.DataFrame, pos: pd.DataFrame, cutoff: pd.Timestamp = config.TEST_START
) -> tuple[pd.DataFrame, Flags]:
    """Fill blank lead_time_days: PO history for the SKU, then the supplier, then the category.

    Only PO history strictly before ``cutoff`` (order and first receipt) is used, so the value
    cannot leak test-period information into the backtest.
    """
    po = pos.groupby("po_id").agg(
        sku=("sku", "first"), supplier_id=("supplier_id", "first"),
        order_date=("order_date", "first"), first_receipt=("receipt_date", "min"),
    )
    po = po.dropna(subset=["first_receipt"])
    hist = po.loc[(po["order_date"] < cutoff) & (po["first_receipt"] < cutoff)].copy()
    hist["lt_days"] = (hist["first_receipt"] - hist["order_date"]).dt.days.astype(float)

    im = item_master.reset_index(drop=True)
    sku_med = hist.groupby("sku")["lt_days"].median()
    sup_med = hist.groupby("supplier_id")["lt_days"].median()
    cat_of_sku = im.set_index("sku")["category"]
    hist_cat = hist["sku"].map(cat_of_sku)
    cat_med = hist.assign(category=hist_cat.to_numpy()).groupby("category")["lt_days"].median()

    own = pd.to_numeric(im["lead_time_days"]).to_numpy(dtype=float)
    missing = np.isnan(own)
    v_sku = im["sku"].map(sku_med).to_numpy(dtype=float)
    v_sup = im["supplier_id"].map(sup_med).to_numpy(dtype=float)
    v_cat = im["category"].map(cat_med).to_numpy(dtype=float)
    source = np.select(
        [~missing, ~np.isnan(v_sku), ~np.isnan(v_sup)],
        ["erp", "po_sku", "po_supplier"],
        default="category",
    )
    value = np.select([~missing, ~np.isnan(v_sku), ~np.isnan(v_sup)], [own, v_sku, v_sup], default=v_cat)
    out = im.assign(lead_time_days=np.round(value, 1), lead_time_source=source)
    flags: Flags = {"missing_lead_time": _keys(im.loc[missing, "sku"])}
    return out, flags


# ---------------------------------------------------------------------------
# Rule 6: stock snapshots: clip negatives, fill weekly gaps
# ---------------------------------------------------------------------------
def fix_stock(stock: pd.DataFrame) -> tuple[pd.DataFrame, Flags]:
    df = stock.assign(was_negative=stock["on_hand"] < 0,
                      on_hand=stock["on_hand"].clip(lower=0).astype("int64"))
    neg_keys = _sku_keys(stock["sku"][stock["on_hand"] < 0], stock["site"][stock["on_hand"] < 0],
                         stock["date"][stock["on_hand"] < 0])

    ranges = df.groupby(["sku", "site"], as_index=False).agg(start=("date", "min"), end=("date", "max"))
    grid = complete_weekly_grid(ranges, ["sku", "site"], "start", "end")
    merged = grid.merge(df[["sku", "site", "date", "on_hand", "was_negative"]],
                        on=["sku", "site", "date"], how="left", indicator=True)
    merged["was_imputed"] = merged["_merge"].eq("left_only")
    merged = merged.drop(columns="_merge").sort_values(["sku", "site", "date"]).reset_index(drop=True)
    merged["on_hand"] = merged.groupby(["sku", "site"])["on_hand"].ffill().astype("int64")
    merged["was_negative"] = merged["was_negative"].fillna(False).astype(bool)
    imp = merged.loc[merged["was_imputed"]]
    gap_keys = _sku_keys(imp["sku"], imp["site"], imp["date"])
    flags: Flags = {"negative_stock": _keys(neg_keys), "snapshot_gap": _keys(gap_keys)}
    return merged, flags


# ---------------------------------------------------------------------------
# Rule 7: collapse POs to one row each, flag partial and late receipts
# ---------------------------------------------------------------------------
def collapse_pos(pos: pd.DataFrame, item_master: pd.DataFrame) -> tuple[pd.DataFrame, Flags]:
    out = pos.groupby("po_id", sort=True).agg(
        sku=("sku", "first"), site=("site", "first"), supplier_id=("supplier_id", "first"),
        order_date=("order_date", "first"), qty_ordered=("qty_ordered", "first"),
        qty_received_total=("qty_received", "sum"), n_receipts=("receipt_date", "count"),
        first_receipt_date=("receipt_date", "min"), last_receipt_date=("receipt_date", "max"),
    ).reset_index()
    lt = item_master.set_index("sku")["lead_time_days"]
    out["lead_time_days"] = out["sku"].map(lt).astype(float)
    out["is_partial"] = out["n_receipts"] >= 2
    out["actual_lead_days"] = (out["first_receipt_date"] - out["order_date"]).dt.days.astype(float)
    out["is_late"] = (out["actual_lead_days"] > out["lead_time_days"] + LATE_GRACE_DAYS).fillna(False).astype(bool)
    flags: Flags = {
        "partial_delivery": _keys(out.loc[out["is_partial"], "po_id"]),
        "late_receipt": _keys(out.loc[out["is_late"], "po_id"]),
    }
    return out, flags


# ---------------------------------------------------------------------------
# Demand: weekly sales per (sku, site) on a complete Monday grid
# ---------------------------------------------------------------------------
def build_demand_weekly(sales: pd.DataFrame, end_date: pd.Timestamp = config.END_DATE) -> pd.DataFrame:
    week = sales["date"] - pd.to_timedelta(sales["date"].dt.day_of_week, unit="D")
    weekly = (
        sales.assign(week_start=week.to_numpy())
        .groupby(["sku", "site", "week_start"], as_index=False)["qty"].sum()
    )
    last_week = end_date - pd.Timedelta(days=int(end_date.weekday()))
    ranges = weekly.groupby(["sku", "site"], as_index=False).agg(start=("week_start", "min"))
    ranges["end"] = last_week
    grid = complete_weekly_grid(ranges, ["sku", "site"], "start", "end").rename(columns={"date": "week_start"})
    out = grid.merge(weekly, on=["sku", "site", "week_start"], how="left")
    out["qty"] = out["qty"].fillna(0).astype("int64")
    return out.sort_values(["sku", "site", "week_start"]).reset_index(drop=True)
