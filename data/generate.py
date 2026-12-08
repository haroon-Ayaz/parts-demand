"""Stage 0: synthetic legacy-ERP generator.

Writes messy raw CSV dumps to ``data/raw/`` and the ground truth of what was broken to
``data/ground_truth/``. One numpy Generator seeded from ``config.SEED`` drives everything, so the
same seed gives byte-identical files.

Model summary
-------------
* SKUs: ``n_skus`` canonical parts plus ``max(1, round(0.02 * n_skus))`` duplicate SKUs. A duplicate
  has a reworded description and takes ~35% of its canonical's sales inside a random window.
  About 3% of canonicals are near-miss distractors (same part family, different size). They are
  genuinely different parts and are NOT recorded as faults.
* Demand: per (sku, site) Poisson order-event process with a latent profile.
  ``smooth_industrial`` is dense with a mild trend. ``seasonal_ag`` follows a monthly shape with a
  winter trough. ``intermittent_slow`` is a low rate with 1-3 unit orders. ``lumpy_oem`` is rare
  20-200 unit orders, mostly from OEM customers. Lifecycle: ~3% discontinued (demand stops in
  year two) and ~5% new (demand starts after the first six months).
* Each event becomes an order. About 15% of orders are split over 2-3 lines of the same customer.
* Sales are NOT capped by stock: the legacy ERP books all demand. Net stock may go negative
  (backorder). Snapshots record max(0, net stock). Negative values come only from the injected
  ``negative_stock`` fault. Stage 5 backtests use this demand as the truth.
* Legacy buyer: weekly review on Mondays. Reorder when inventory position falls below
  (lead time in weeks + 1) x trailing 8-week average x a per-SKU gut factor, and order up to a
  further 3 weeks of demand, rounded to a pack size. Arrivals follow the true lead time with
  +/-2 days noise. About 6% are late (+2-6 weeks) and about 7% arrive as 2-3 partial receipts.
  The simulation loops over the ~1092 days; series are vectorised.
* Snapshots are written weekly on Mondays for every (sku, site).
* Faults are injected at the rates in ``FAULT_RATES``. Every instance is recorded in faults.csv
  with the key format from PLAN.md.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger(__name__)

PROFILE_NAMES = ["intermittent_slow", "lumpy_oem", "smooth_industrial", "seasonal_ag"]
CUST_TYPES = ["dealer", "farm", "oem", "contractor"]
CUST_P = [0.40, 0.35, 0.10, 0.15]

N_SUPPLIERS = 40
DISCONTINUED_RATE = 0.03
NEW_RATE = 0.05
NEAR_MISS_RATE = 0.03
DUP_SKU_RATE = 0.02
DUP_SHARE = 0.35          # share of a canonical's in-window events that move to the duplicate
MISSING_LT_RATE = 0.08
FAULT_RATES = {
    "duplicate_line": 0.01,
    "return_negative_qty": 0.015,
    "uom_box": 0.30,           # share of eligible (true qty multiple of 10, unsplit) orders
    "uom_dirty_label": 0.03,
    "snapshot_gap": 0.02,
    "negative_stock": 0.005,
    "late_receipt": 0.06,      # of purchase orders
    "partial_delivery": 0.07,  # of purchase orders
}
SPLIT_P = [0.85, 0.10, 0.05]  # an order has 1, 2 or 3 lines

# Profile codes index these arrays (0 intermittent, 1 lumpy, 2 smooth, 3 seasonal).
RATE_LO = np.array([0.05, 0.025, 1.2, 0.6])   # events per day, per SKU, before site share
RATE_HI = np.array([0.15, 0.045, 1.8, 1.3])
MEAN_QTY = np.array([2.0, 78.0, 5.0, 5.0])    # rough mean units per event (for pack sizes)
MONTH_SHAPE = np.array([0.05, 0.1, 0.9, 1.3, 1.2, 0.7, 0.5, 1.2, 1.4, 1.1, 0.4, 0.1])

UOM_LABELS = np.array(["EA", "BOX10", "ea", "Each", "EACH "], dtype=object)
UOM_EA, UOM_BOX = 0, 1
UOM_DIRTY_CODES = np.array([2, 3, 4])

P_LATE = 0.06
P_PARTIAL = 0.07
LEGACY_LOOKBACK_DAYS = 56  # trailing 8 weeks

CATALOG: dict[str, list[tuple[str, list[str]]]] = {
    "bearings": [
        ("Ball Bearing", ["6204-2RS", "6205-2RS", "6206", "6305", "6307-ZZ"]),
        ("Taper Roller Bearing", ["30205", "30206", "32208"]),
        ("Flange Bearing", ["UCF205", "UCF206", "UCF207"]),
    ],
    "belts": [
        ("V Belt", ["A38", "A45", "B52", "B68"]),
        ("Timing Belt", ["T5-400", "T10-600"]),
        ("Drive Belt", ["3L300", "4L450"]),
    ],
    "hydraulic hoses": [
        ("Hydraulic Hose", ["1/4in 1m", "1/2in 2m", "3/4in 3m", "1in 4m"]),
        ("Hose Assembly", ["1/2in 1m", "3/8in 2m"]),
    ],
    "filters": [
        ("Oil Filter", ["SP-1", "SP-2", "HF35"]),
        ("Fuel Filter", ["FF-100", "FF-200"]),
        ("Air Filter", ["AF-45", "AF-61"]),
    ],
    "pto shafts": [
        ("PTO Shaft", ["1-3/8in 6 spline 1m", "1-3/4in 20 spline 1.5m"]),
        ("PTO Guard", ["1m", "1.5m"]),
    ],
    "tines": [
        ("Spring Tine", ["10mm", "12mm"]),
        ("Flat Tine", ["150mm", "200mm"]),
    ],
    "seals": [
        ("Lip Seal", ["25x40x7mm", "35x52x7mm", "45x62x8mm"]),
        ("O-Ring", ["12x2mm", "25x3mm", "50x3mm"]),
    ],
    "fasteners": [
        ("Hex Bolt", ["M8x25", "M10x40", "M12x60"]),
        ("Set Screw", ["M6x12", "M8x16"]),
        ("Hex Nut", ["M8", "M10", "M12"]),
    ],
    "electrical": [
        ("Relay", ["12V 30A", "24V 40A"]),
        ("Connector", ["2-pin", "4-pin", "6-pin"]),
        ("Fuse", ["10A", "15A", "20A"]),
    ],
    "hydraulics": [
        ("Hydraulic Valve", ["DCV 3/8in", "DCV 1/2in"]),
        ("Cylinder Seal Kit", ["40mm bore", "50mm bore"]),
        ("Pump Coupling", ["1in", "1-1/4in"]),
    ],
}
SUFFIXES = ["", "", "", "Heavy Duty", "Zinc Plated", "Sealed", "Steel"]
ABBREV = {
    "Hydraulic": "HYD", "Bearing": "BRG", "Filter": "FLTR", "Hose": "HOSE", "Assembly": "ASSY",
    "Valve": "VLV", "Cylinder": "CYL", "Connector": "CONN", "Heavy": "HVY", "Duty": "DTY",
    "Zinc": "ZN", "Plated": "PLTD", "Spring": "SPR", "Flat": "FLT", "Shaft": "SHFT",
    "Guard": "GRD", "Coupling": "CPLG", "Flange": "FLG", "Timing": "TMG", "Drive": "DRV",
    "Set": "SET", "Hex": "HX", "Nut": "NUT", "Bolt": "BLT", "Relay": "RLY", "Fuse": "FUSE",
    "Steel": "STL", "Sealed": "SLD", "Lip": "LIP", "Seal": "SL", "Kit": "KIT", "Pump": "PMP",
    "Oil": "OIL", "Fuel": "FUEL", "Air": "AIR", "Tine": "TINE", "Belt": "BLT", "Screw": "SCR",
    "Roller": "RLR", "Taper": "TPR", "Ball": "BL",
}


# --------------------------------------------------------------------------- helpers
def _cat(parts: list[np.ndarray], dtype=np.int64) -> np.ndarray:
    return np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)


def _reword(desc: str, rng: np.random.Generator) -> str:
    """Make a messy duplicate description: abbreviations, inch marks, reordering, case, a typo."""
    out = []
    for tok in desc.split():
        if tok in ABBREV and rng.random() < 0.8:
            tok = ABBREV[tok]
        out.append(re.sub(r"(\d)in\b", r'\1"', tok))
    if len(out) >= 3 and rng.random() < 0.5:
        out = [out[-1]] + out[:-1]
    text = " ".join(out)
    if rng.random() < 0.6:
        text = text.upper()
    if rng.random() < 0.4:
        words = text.split(" ")
        i = int(rng.integers(len(words)))
        w = words[i]
        vowels = [j for j, ch in enumerate(w) if j > 0 and ch.upper() in "AEIOU"]
        if len(w) >= 5 and vowels:
            j = vowels[int(rng.integers(len(vowels)))]
            words[i] = w[:j] + w[j + 1:]
            text = " ".join(words)
    return text


def _make_catalogue(rng, n_canon: int, n_dup: int, sup_lt: np.ndarray) -> dict:
    """Descriptions, categories, costs, suppliers, profiles and lifecycle for every SKU.

    Rows 0..n_canon-1 are canonical SKUs. Rows n_canon.. are duplicates of canonical ``canon``.
    """
    cats = list(CATALOG)
    specs = []  # (category, ptype, sizes, size_idx, suffix)
    for i in range(n_canon):
        if i > 0 and rng.random() < NEAR_MISS_RATE:
            j = int(rng.integers(i))
            cat, ptype, sizes, size_j, suffix = specs[j]
            alt = [k for k in range(len(sizes)) if k != size_j]
            specs.append((cat, ptype, sizes, alt[int(rng.integers(len(alt)))], suffix))
        else:
            cat = cats[int(rng.integers(len(cats)))]
            ptype, sizes = CATALOG[cat][int(rng.integers(len(CATALOG[cat])))]
            suffix = SUFFIXES[int(rng.integers(len(SUFFIXES)))]
            specs.append((cat, ptype, sizes, int(rng.integers(len(sizes))), suffix))

    canon_desc = []
    for _, ptype, sizes, si, suffix in specs:
        text = f"{ptype} {sizes[si]}"
        canon_desc.append(f"{text} {suffix}" if suffix else text)

    cost = np.clip(rng.lognormal(np.log(25.0), 0.9, n_canon), 0.5, 800.0).round(2)
    margin = rng.uniform(1.3, 1.8, n_canon)
    sup = rng.integers(N_SUPPLIERS, size=n_canon)
    true_lt = np.clip(sup_lt[sup] + rng.integers(-5, 6, n_canon), 7, 70)

    prof = np.empty(n_canon, dtype=np.int64)
    perm = rng.permutation(n_canon)
    n_int = round(0.35 * n_canon)
    n_lum = round(0.20 * n_canon)
    n_smo = round(0.25 * n_canon)
    prof[perm[:n_int]] = 0
    prof[perm[n_int:n_int + n_lum]] = 1
    prof[perm[n_int + n_lum:n_int + n_lum + n_smo]] = 2
    prof[perm[n_int + n_lum + n_smo:]] = 3

    # 40% of lumpy SKUs also carry a steady base demand ("base_plus_bulk")
    variant_c = np.zeros(n_canon, dtype=bool)
    lum_perm = rng.permutation(np.flatnonzero(prof == 1))
    variant_c[lum_perm[:round(0.4 * lum_perm.size)]] = True

    perm2 = rng.permutation(n_canon)
    n_disc = max(1, round(DISCONTINUED_RATE * n_canon))
    n_new = max(1, round(NEW_RATE * n_canon))
    life_c = np.full(n_canon, "active", dtype=object)
    life_c[perm2[:n_disc]] = "discontinued"
    life_c[perm2[n_disc:n_disc + n_new]] = "new"

    # duplicates
    dup_canon = rng.choice(n_canon, size=n_dup, replace=False)
    dup_desc = [_reword(canon_desc[c], rng) for c in dup_canon]
    dup_sup = np.where(rng.random(n_dup) < 0.5, sup[dup_canon], rng.integers(N_SUPPLIERS, size=n_dup))

    canon_idx = np.concatenate([np.arange(n_canon), dup_canon])
    total = n_canon + n_dup
    is_dup = np.arange(total) >= n_canon
    category = np.array([s[0] for s in specs] + [specs[c][0] for c in dup_canon], dtype=object)
    lifecycle = np.concatenate([life_c, np.full(n_dup, "active", dtype=object)])
    missing = rng.choice(total, size=round(MISSING_LT_RATE * total), replace=False)
    lt_blank = np.zeros(total, dtype=bool)
    lt_blank[missing] = True
    return {
        "desc": np.array(canon_desc + dup_desc, dtype=object),
        "category": category,
        "cost": cost[canon_idx],
        "margin": margin[canon_idx],
        "sup": np.concatenate([sup, dup_sup]),
        "prof": prof[canon_idx],
        "variant": variant_c[canon_idx],
        "lifecycle": lifecycle,
        "canon": canon_idx,
        "true_lt": true_lt[canon_idx],
        "lt_blank": lt_blank,
        "is_dup": is_dup,
        "dup_canon": dup_canon,
    }


def _pick_customers(rng, site, lumpy, is_oem, home_site) -> np.ndarray:
    """Customer index per event. Lumpy events go mostly to OEMs. Others prefer the home site."""
    n = site.size
    oem = np.flatnonzero(is_oem)
    non = np.flatnonzero(~is_oem)
    cust = np.empty(n, dtype=np.int64)
    to_oem = (lumpy & (rng.random(n) < 0.85)) | (~lumpy & (rng.random(n) < 0.08))
    cust[to_oem] = oem[rng.integers(oem.size, size=int(to_oem.sum()))]
    other = ~to_oem
    pref = other & (rng.random(n) < 0.6)
    for s in range(len(config.SITES)):
        pool = non[home_site[non] == s]
        if pool.size == 0:
            pool = non
        m = pref & (site == s)
        cust[m] = pool[rng.integers(pool.size, size=int(m.sum()))]
    rest = other & ~pref
    cust[rest] = non[rng.integers(non.size, size=int(rest.sum()))]
    return cust


def _simulate_legacy_buyer(rng, dem, lt_days, pack, fac_low, fac_up, start_net) -> dict:
    """Legacy gut-feel buyer, vectorised across series, looping over days.

    Net stock may go negative (backorder). Receipts are scheduled at order time, so the loop
    only needs to apply them on their day. Returns snapshots and purchase-order arrays.
    """
    S, D = dem.shape
    cum = np.zeros((S, D + 1), dtype=np.int64)
    cum[:, 1:] = np.cumsum(dem, axis=1)
    lt_wk = lt_days / 7.0
    net = start_net.astype(np.int64).copy()
    on_order = np.zeros(S, dtype=np.int64)
    pending: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    po_series, po_day, po_qty, po_late = [], [], [], []
    rec_po, rec_day, rec_qty = [], [], []
    snap_days, snap_vals = [], []
    n_po = 0

    for d in range(D):
        for rs, rq in pending.pop(d, []):
            np.add.at(net, rs, rq)
            np.subtract.at(on_order, rs, rq)

        if d % 7 == 0:  # Monday: snapshot, then review
            snap_days.append(d)
            snap_vals.append(np.maximum(net, 0))
            if d > 0:
                lo = max(0, d - LEGACY_LOOKBACK_DAYS)
                avg = (cum[:, d] - cum[:, lo]) / ((d - lo) / 7.0)
            else:
                avg = np.zeros(S)
            ip = net + on_order
            rop = (lt_wk + 1.0) * avg * fac_low
            sel = np.flatnonzero((avg > 0) & (ip < rop))
            if sel.size:
                up = rop[sel] + 3.0 * avg[sel] * fac_up[sel]
                pk = pack[sel]
                q = np.maximum(np.ceil((up - ip[sel]) / pk) * pk, pk).astype(np.int64)
                on_order[sel] += q
                n = sel.size
                late = rng.random(n) < P_LATE
                noise = np.round(rng.normal(0.0, 2.0, n)).astype(np.int64)
                lead = np.maximum(
                    3, lt_days[sel].astype(np.int64) + noise
                    + np.where(late, rng.integers(14, 43, n), 0))
                arrive = d + lead
                partial = (rng.random(n) < P_PARTIAL) & (q >= 3)
                k = np.where(partial, rng.integers(2, 4, n), 1)
                gap = rng.integers(2, 8, n)

                po_base = n_po + np.arange(n)
                n_po += n
                po_series.append(sel)
                po_day.append(np.full(n, d, dtype=np.int64))
                po_qty.append(q)
                po_late.append(late)

                rep = np.repeat(np.arange(n), k)
                starts = np.cumsum(k) - k
                j = np.arange(rep.size) - np.repeat(starts, k)
                base_q = q // k
                rem = q % k
                part_q = base_q[rep] + (j < rem[rep])
                rday = arrive[rep] + j * gap[rep]
                rpo = po_base[rep]
                rs_all = sel[rep]
                rec_po.append(rpo)
                rec_day.append(rday)
                rec_qty.append(part_q)

                inwin = rday < D
                if inwin.any():
                    rd = rday[inwin]
                    order = np.argsort(rd, kind="stable")
                    rd = rd[order]
                    rs_s = rs_all[inwin][order]
                    rq_s = part_q[inwin][order]
                    uniq, first = np.unique(rd, return_index=True)
                    bounds = np.append(first, rd.size)
                    for u, a, b in zip(uniq, bounds[:-1], bounds[1:]):
                        pending.setdefault(int(u), []).append((rs_s[a:b], rq_s[a:b]))

        net -= dem[:, d]

    return {
        "snap_days": np.array(snap_days, dtype=np.int64),
        "snap_vals": np.stack(snap_vals) if snap_vals else np.zeros((0, S), dtype=np.int64),
        "po_series": _cat(po_series),
        "po_day": _cat(po_day),
        "po_qty": _cat(po_qty),
        "po_late": _cat(po_late, dtype=bool),
        "rec_po": _cat(rec_po),
        "rec_day": _cat(rec_day),
        "rec_qty": _cat(rec_qty),
    }


def _faults(table: str, ftype: str, keys, details) -> pd.DataFrame:
    return pd.DataFrame({
        "table": table,
        "fault_type": ftype,
        "key": np.asarray(keys, dtype=object),
        "detail": np.asarray(details, dtype=object),
    })


# --------------------------------------------------------------------------- main entry
def generate(
    n_skus: int = config.N_SKUS,
    n_customers: int = config.N_CUSTOMERS,
    seed: int = config.SEED,
    out_raw=config.RAW,
    out_truth=config.GROUND_TRUTH,
    start=config.START_DATE,
    end=config.END_DATE,
) -> dict:
    """Generate the synthetic legacy ERP dump and its ground truth. Returns a summary dict."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start.day_of_week != 0:
        raise ValueError("START_DATE must be a Monday so that snapshots fall on Mondays")
    D = (end - start).days + 1
    n_canon = int(n_skus)
    n_dup = max(1, round(DUP_SKU_RATE * n_canon))
    total = n_canon + n_dup
    n_sites = len(config.SITES)
    S = total * n_sites
    sites = np.array(config.SITES, dtype=object)
    dates = (start + pd.to_timedelta(np.arange(D), unit="D")).strftime("%Y-%m-%d").to_numpy(dtype=object)

    sup_ids = np.array([f"SUP-{i + 1:03d}" for i in range(N_SUPPLIERS)], dtype=object)
    sup_lt = rng.integers(7, 71, size=N_SUPPLIERS)
    sku_cat = _make_catalogue(rng, n_canon, n_dup, sup_lt)
    prof = sku_cat["prof"]
    canon = sku_cat["canon"]
    lifecycle = sku_cat["lifecycle"]
    lt_all = sku_cat["true_lt"]
    sup_all = sku_cat["sup"]
    sku_id = np.array([f"SKU-{n:05d}" for n in rng.permutation(total) + 1], dtype=object)

    cust_ids = np.array([f"CUST-{i + 1:04d}" for i in range(n_customers)], dtype=object)
    cust_type = rng.choice(np.arange(len(CUST_TYPES)), size=n_customers, p=CUST_P)
    if not (cust_type == CUST_TYPES.index("oem")).any():
        cust_type[0] = CUST_TYPES.index("oem")
    cust_home = rng.choice(len(config.SITES), size=n_customers, p=[0.4, 0.4, 0.2])
    is_oem = cust_type == CUST_TYPES.index("oem")

    # ---- demand: per (sku, site) daily event rates -----------------------------------
    dup_canon = sku_cat["dup_canon"]
    dup_win_start = rng.integers(60, D - 200, n_dup)
    dup_win_end = np.minimum(D, dup_win_start + rng.integers(180, 500, n_dup))

    stop = np.full(total, D, dtype=np.int64)
    begin = np.zeros(total, dtype=np.int64)
    disc = lifecycle == "discontinued"
    new = lifecycle == "new"
    stop[disc] = rng.integers(365, 730, int(disc.sum()))
    begin[new] = rng.integers(183, D - 120, int(new.sum()))

    share = np.zeros((total, n_sites))
    # IE-EAST (last) is smaller on average. Smooth SKUs get flatter shares so that most weeks
    # are non-zero at every site.
    flat_c = (prof[:n_canon] == 2) | sku_cat["variant"][:n_canon]
    alpha = np.where(flat_c[:, None], [6.0, 6.0, 3.0], [3.0, 3.0, 1.2])
    share[:n_canon] = np.array([rng.dirichlet(a) for a in alpha])
    base = np.zeros(total)
    base[:n_canon] = rng.uniform(RATE_LO[prof[:n_canon]], RATE_HI[prof[:n_canon]])
    trend = rng.uniform(-0.25, 0.25, total)
    base_rate = np.where(sku_cat["variant"], rng.uniform(1.5, 2.5, total), 0.0)

    t = np.arange(D)
    months = (start + pd.to_timedelta(t, unit="D")).month.to_numpy() - 1
    shape = np.ones((total, D))
    shape[prof == 3] = MONTH_SHAPE[months]
    smo = prof == 2
    shape[smo] = 1.0 + trend[smo, None] * (2.0 * t / max(D - 1, 1) - 1.0)
    alive = (t[None, :] >= begin[:, None]) & (t[None, :] < stop[:, None])

    def _decode(counts):
        flat = np.flatnonzero(counts)
        ef = np.repeat(flat, counts.ravel()[flat])
        si_ = ef // D
        return ef % D, si_ // n_sites, si_ % n_sites

    lam = base[:, None, None] * share[:, :, None] * (shape * alive)[:, None, :]
    ev_day, ev_sku, ev_site = _decode(rng.poisson(lam))
    ev_base = np.zeros(ev_day.size, dtype=bool)
    # steady base stream for base_plus_bulk SKUs (smooth-like sizes, flagged by ev_base)
    lam_b = base_rate[:, None, None] * share[:, :, None] * alive[:, None, :]
    bd, bs, bt = _decode(rng.poisson(lam_b))
    ev_day = np.concatenate([ev_day, bd])
    ev_sku = np.concatenate([ev_sku, bs])
    ev_site = np.concatenate([ev_site, bt])
    ev_base = np.concatenate([ev_base, np.ones(bd.size, dtype=bool)])
    del lam, lam_b

    # duplicates take a share of their canonical's in-window events (same site)
    for j in range(n_dup):
        cand = np.flatnonzero((ev_sku == dup_canon[j])
                              & (ev_day >= dup_win_start[j]) & (ev_day < dup_win_end[j]))
        ev_sku[cand[rng.random(cand.size) < DUP_SHARE]] = n_canon + j

    order = np.lexsort((ev_site, ev_sku, ev_day))
    ev_day, ev_sku, ev_site, ev_base = ev_day[order], ev_sku[order], ev_site[order], ev_base[order]
    E = ev_day.size

    pe = prof[ev_sku]
    ev_qty = np.ones(E, dtype=np.int64)
    m = (pe == 2) | (pe == 3) | ev_base
    ev_qty[m] = 4 + rng.poisson(1.0, int(m.sum()))  # mean 5, low variance for smooth/seasonal
    m = pe == 0
    ev_qty[m] = rng.integers(1, 4, int(m.sum()))
    m = (pe == 1) & ~ev_base
    ev_qty[m] = np.rint(np.exp(rng.uniform(np.log(20), np.log(200), int(m.sum())))).astype(np.int64)
    # True demand is generated in packs where it naturally is: OEM bulk orders are placed in
    # multiples of 10, and 12% of smooth/seasonal/base-stream orders are bought in 10s.
    ev_qty[m] = 10 * np.maximum(2, (ev_qty[m] + 5) // 10)
    m = ((pe == 2) | (pe == 3) | ev_base) & (rng.random(E) < 0.12)
    ev_qty[m] = 10 * np.maximum(1, (ev_qty[m] + 5) // 10)
    # uom_box fault: only on unsplit orders whose TRUE qty is already a multiple of 10.
    # It changes only how the quantity is recorded (qty/10, BOX10), never the demand.
    eligible = ev_qty % 10 == 0
    ev_box = eligible & (rng.random(E) < FAULT_RATES["uom_box"])

    dem = np.bincount((ev_sku * n_sites + ev_site) * D + ev_day, weights=ev_qty,
                      minlength=S * D).astype(np.int64).reshape(S, D)

    ev_cust = _pick_customers(rng, ev_site, (pe == 1) & ~ev_base, is_oem, cust_home)

    # ---- order lines (events split into 1-3 lines) ------------------------------------
    k = np.where(ev_box, 1, rng.choice([1, 2, 3], size=E, p=SPLIT_P))
    k = np.minimum(k, ev_qty)
    rep = np.repeat(np.arange(E), k)
    starts = np.cumsum(k) - k
    line_no = np.arange(rep.size) - np.repeat(starts, k) + 1
    q_rep = ev_qty[rep]
    k_rep = k[rep]
    part = q_rep // k_rep + ((line_no - 1) < (q_rep % k_rep))
    n_b = rep.size
    l_box = ev_box[rep]
    dirty = (~l_box) & (rng.random(n_b) < FAULT_RATES["uom_dirty_label"])
    uom = np.zeros(n_b, dtype=np.int64)
    uom[l_box] = UOM_BOX
    uom[dirty] = rng.choice(UOM_DIRTY_CODES, size=int(dirty.sum()))
    qty_raw = np.where(l_box, part // 10, part)
    price = np.round(sku_cat["cost"][ev_sku[rep]] * sku_cat["margin"][ev_sku[rep]]
                     * rng.normal(1.0, 0.02, n_b), 2)

    base_lines = {
        "day": ev_day[rep], "sku": ev_sku[rep], "site": ev_site[rep],
        "order_no": rep + 1, "line_no": line_no, "cust": ev_cust[rep],
        "qty": qty_raw, "uom": uom, "price": price,
        "kind": np.zeros(n_b, dtype=np.int64), "box": l_box, "dirty": dirty,
    }
    # kind: 0 base line, 1 duplicate_line copy, 2 return
    idx = rng.choice(n_b, size=round(FAULT_RATES["duplicate_line"] * n_b), replace=False)
    dup_lines = {key: v[idx] for key, v in base_lines.items()}
    dup_lines["kind"] = np.ones(idx.size, dtype=np.int64)
    dup_lines["box"] = np.zeros(idx.size, dtype=bool)
    dup_lines["dirty"] = np.zeros(idx.size, dtype=bool)

    n_ret = round(FAULT_RATES["return_negative_qty"] * n_b)
    ri = rng.choice(n_b, size=n_ret, replace=False)
    each_qty = np.where(l_box[ri], qty_raw[ri] * 10, qty_raw[ri])
    ret_lines = {
        "day": np.minimum(D - 1, base_lines["day"][ri] + rng.integers(3, 61, n_ret)),
        "sku": base_lines["sku"][ri], "site": base_lines["site"][ri],
        "order_no": E + 1 + np.arange(n_ret), "line_no": np.ones(n_ret, dtype=np.int64),
        "cust": base_lines["cust"][ri],
        "qty": -rng.integers(1, each_qty + 1), "uom": np.zeros(n_ret, dtype=np.int64),
        "price": base_lines["price"][ri],
        "kind": np.full(n_ret, 2, dtype=np.int64), "box": np.zeros(n_ret, dtype=bool),
        "dirty": np.zeros(n_ret, dtype=bool),
    }

    L = {key: np.concatenate([base_lines[key], dup_lines[key], ret_lines[key]])
         for key in base_lines}
    lorder = np.lexsort((L["kind"], L["line_no"], L["order_no"], L["site"], L["sku"], L["day"]))
    L = {key: v[lorder] for key, v in L.items()}
    n_lines = L["day"].size
    line_id = np.array([f"LN{i:08d}" for i in range(1, n_lines + 1)], dtype=object)
    order_id = np.array([f"SO{o:08d}" for o in L["order_no"]], dtype=object)

    sales = pd.DataFrame({
        "line_id": line_id,
        "order_id": order_id,
        "line_no": L["line_no"],
        "date": dates[L["day"]],
        "customer_id": cust_ids[L["cust"]],
        "sku": sku_id[L["sku"]],
        "qty": L["qty"],
        "uom": UOM_LABELS[L["uom"]],
        "unit_price": L["price"],
        "site": sites[L["site"]],
    })

    # ---- legacy buyer simulation -----------------------------------------------------
    s_sku = np.arange(S) // n_sites
    s_site = np.arange(S) % n_sites
    season_mean = MONTH_SHAPE.mean()
    exp_wk = (base[s_sku] * share[s_sku, s_site] * MEAN_QTY[prof[s_sku]] * 7.0
              * np.where(prof[s_sku] == 3, season_mean, 1.0)
              + base_rate[s_sku] * share[s_sku, s_site] * 5.0 * 7.0)
    pack = np.where(exp_wk >= 30, 10, np.where(exp_wk >= 8, 5, 1)).astype(np.int64)
    fac_low = rng.uniform(0.8, 1.3, S)
    fac_up = rng.uniform(0.8, 1.5, S)
    start_net = np.rint(4.0 * exp_wk).astype(np.int64) + rng.integers(0, 3, S)
    sim = _simulate_legacy_buyer(rng, dem, lt_all[s_sku], pack, fac_low, fac_up, start_net)

    # ---- purchase orders ---------------------------------------------------------------
    po_series = sim["po_series"]
    n_po = po_series.size
    po_sku = po_series // n_sites
    po_site = po_series % n_sites
    r_po_all, r_day_all, r_qty_all = sim["rec_po"], sim["rec_day"], sim["rec_qty"]
    inwin = r_day_all < D
    r_po, r_day, r_qty = r_po_all[inwin], r_day_all[inwin], r_qty_all[inwin]
    n_rec = np.bincount(r_po, minlength=n_po)
    open_po = np.flatnonzero(n_rec == 0)
    rows_po = np.concatenate([r_po, open_po])
    rows_day = np.concatenate([r_day, np.full(open_po.size, -1, dtype=np.int64)])
    rows_qty = np.concatenate([r_qty, np.zeros(open_po.size, dtype=np.int64)])
    po_order = np.lexsort((rows_day, rows_po))
    rows_po, rows_day, rows_qty = rows_po[po_order], rows_day[po_order], rows_qty[po_order]
    po_id_all = np.array([f"PO{i + 1:07d}" for i in range(n_po)], dtype=object)
    po_df = pd.DataFrame({
        "po_id": po_id_all[rows_po],
        "sku": sku_id[po_sku[rows_po]],
        "site": sites[po_site[rows_po]],
        "supplier_id": sup_ids[sup_all[po_sku[rows_po]]],
        "order_date": dates[sim["po_day"][rows_po]],
        "receipt_date": np.where(rows_day >= 0, dates[np.clip(rows_day, 0, None)], None),
        "qty_ordered": sim["po_qty"][rows_po],
        "qty_received": rows_qty,
    })

    # ---- stock snapshots ---------------------------------------------------------------
    n_snap = sim["snap_days"].size
    snap = pd.DataFrame({
        "date": dates[np.repeat(sim["snap_days"], S)],
        "sku": sku_id[np.tile(s_sku, n_snap)],
        "site": sites[np.tile(s_site, n_snap)],
        "on_hand": sim["snap_vals"].ravel().astype(np.int64),
    }).sort_values(["date", "sku", "site"], kind="stable").reset_index(drop=True)
    n_rows = len(snap)
    gap_pos = rng.choice(n_rows, size=round(FAULT_RATES["snapshot_gap"] * n_rows), replace=False)
    rest_mask = np.ones(n_rows, dtype=bool)
    rest_mask[gap_pos] = False
    rest = np.flatnonzero(rest_mask)
    neg_pos = rng.choice(rest, size=round(FAULT_RATES["negative_stock"] * n_rows), replace=False)
    on_hand = snap["on_hand"].to_numpy().copy()
    neg_vals = -rng.integers(1, 6, neg_pos.size)
    on_hand[neg_pos] = neg_vals
    snap_keys = snap["sku"] + "|" + snap["site"] + "|" + snap["date"]
    gap_keys = snap_keys.to_numpy()[gap_pos]
    neg_keys = snap_keys.to_numpy()[neg_pos]
    stock = snap.assign(on_hand=on_hand).drop(index=gap_pos).reset_index(drop=True)

    # ---- customers and item master -----------------------------------------------------
    customers = pd.DataFrame({
        "customer_id": cust_ids,
        "customer_type": np.array(CUST_TYPES, dtype=object)[cust_type],
        "home_site": sites[cust_home],
    }).sort_values("customer_id").reset_index(drop=True)

    lt_arr = pd.array(lt_all, dtype="Int64")
    lt_arr[sku_cat["lt_blank"]] = pd.NA
    item = pd.DataFrame({
        "sku": sku_id,
        "description": sku_cat["desc"],
        "category": sku_cat["category"],
        "uom": "EA",
        "supplier_id": sup_ids[sup_all],
        "lead_time_days": lt_arr,
        "unit_cost": sku_cat["cost"],
    }).sort_values("sku").reset_index(drop=True)

    truth = pd.DataFrame({
        "sku": sku_id,
        "true_profile": np.array(PROFILE_NAMES, dtype=object)[prof],
        "lifecycle": lifecycle,
        "true_lead_time_days": lt_all,
        "canonical_sku": sku_id[canon],
        "profile_variant": np.where(sku_cat["variant"], "base_plus_bulk", ""),
    }).sort_values("sku").reset_index(drop=True)

    dup_pairs = pd.DataFrame({
        "canonical_sku": sku_id[dup_canon],
        "duplicate_sku": sku_id[n_canon:],
    }).sort_values("duplicate_sku").reset_index(drop=True)

    # ---- faults ------------------------------------------------------------------------
    kind = L["kind"]
    f_dup = kind == 1
    f_ret = kind == 2
    f_box = (kind == 0) & L["box"]
    f_dirty = (kind == 0) & L["dirty"]
    dup_pos = np.flatnonzero(f_dup)
    ret_pos = np.flatnonzero(f_ret)
    box_pos = np.flatnonzero(f_box)
    dirty_pos = np.flatnonzero(f_dirty)
    faults = [
        _faults("sales_order_lines", "duplicate_line", line_id[dup_pos],
                [f"copy of {order_id[p]} line {L['line_no'][p]}" for p in dup_pos]),
        _faults("sales_order_lines", "return_negative_qty", line_id[ret_pos],
                [f"return of {-L['qty'][p]} units on {dates[L['day'][p]]}" for p in ret_pos]),
        _faults("sales_order_lines", "uom_box", line_id[box_pos],
                [f"qty {L['qty'][p]} BOX10 = {L['qty'][p] * 10} each" for p in box_pos]),
        _faults("sales_order_lines", "uom_dirty_label", line_id[dirty_pos],
                [f"uom recorded as '{UOM_LABELS[L['uom'][p]]}'" for p in dirty_pos]),
    ]
    dup_sku_ids = sku_id[n_canon:]
    faults.append(_faults("item_master", "duplicate_sku", dup_sku_ids,
                          [f"duplicate of {sku_id[dup_canon[j]]}; sells in "
                           f"{dates[dup_win_start[j]]} to {dates[dup_win_end[j] - 1]}"
                           for j in range(n_dup)]))
    blank = np.flatnonzero(sku_cat["lt_blank"])
    faults.append(_faults("item_master", "missing_lead_time", sku_id[blank],
                          [f"true lead time {lt_all[p]} days" for p in blank]))
    faults.append(_faults("stock_snapshots", "snapshot_gap", gap_keys,
                          ["weekly snapshot row removed"] * gap_keys.size))
    faults.append(_faults("stock_snapshots", "negative_stock", neg_keys,
                          [f"on_hand set to {v}" for v in neg_vals]))

    # purchase-order faults (keyed by po_id, on POs with at least one receipt inside the window)
    n_rec_in = np.bincount(rows_po[rows_day >= 0], minlength=n_po)
    first_rec = np.full(n_po, np.iinfo(np.int64).max)
    np.minimum.at(first_rec, rows_po[rows_day >= 0], rows_day[rows_day >= 0])
    late_idx = np.flatnonzero(sim["po_late"] & (n_rec_in > 0))
    part_idx = np.flatnonzero(n_rec_in >= 2)
    faults.append(_faults("purchase_orders", "late_receipt", po_id_all[late_idx],
                          [f"first receipt {first_rec[p] - sim['po_day'][p]} days after order, "
                           f"true lead {lt_all[po_series[p] // n_sites]}" for p in late_idx]))
    faults.append(_faults("purchase_orders", "partial_delivery", po_id_all[part_idx],
                          [f"{n_rec_in[p]} receipts" for p in part_idx]))
    faults_df = pd.concat(faults, ignore_index=True).sort_values(
        ["table", "fault_type", "key"], kind="stable").reset_index(drop=True)

    # ---- write -------------------------------------------------------------------------
    raw_dir = Path(out_raw)
    truth_dir = Path(out_truth)
    raw_dir.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)
    sales.to_csv(raw_dir / "sales_order_lines.csv", index=False)
    item.to_csv(raw_dir / "item_master.csv", index=False)
    stock.to_csv(raw_dir / "stock_snapshots.csv", index=False)
    po_df.to_csv(raw_dir / "purchase_orders.csv", index=False)
    customers.to_csv(raw_dir / "customers.csv", index=False)
    faults_df.to_csv(truth_dir / "faults.csv", index=False)
    truth.to_csv(truth_dir / "sku_truth.csv", index=False)
    dup_pairs.to_csv(truth_dir / "dup_sku_pairs.csv", index=False)

    summary = {
        "n_skus": total,
        "n_canonical": n_canon,
        "n_duplicate_skus": n_dup,
        "n_days": D,
        "rows": {
            "sales_order_lines": len(sales),
            "item_master": len(item),
            "stock_snapshots": len(stock),
            "purchase_orders": len(po_df),
            "customers": len(customers),
        },
        "faults": faults_df["fault_type"].value_counts().to_dict(),
        "profiles": truth["true_profile"].value_counts().to_dict(),
        "lifecycle": truth["lifecycle"].value_counts().to_dict(),
        "purchase_orders_n": n_po,
        "true_demand_units": int(dem.sum()),
        "out_raw": str(raw_dir),
        "out_truth": str(truth_dir),
    }
    log.info("generated %s", summary["rows"])
    return summary


def main() -> None:
    import time

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config.ensure_dirs()
    t0 = time.perf_counter()
    summary = generate()
    elapsed = time.perf_counter() - t0
    print(f"generated in {elapsed:.1f}s")
    for name, n in summary["rows"].items():
        print(f"  {name}: {n:,} rows")
    print("  faults:", summary["faults"])
    print("  profiles:", summary["profiles"])
    print("  lifecycle:", summary["lifecycle"])


if __name__ == "__main__":
    main()
