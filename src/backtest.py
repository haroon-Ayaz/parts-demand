"""Stage 5: daily inventory replay over the test period, model policy vs naive policy.

Each (sku, site) series is replayed day by day from TEST_START to END_DATE using cleaned actual
daily demand. Reviews happen every Monday. Orders arrive `lead_days` later (deterministic, from
the clean item master, same for both policies) and are available for that day's demand.
Unmet demand is lost. Series are vectorised with numpy; the loop runs over days.

Model policy: the Stage 4 rule (`reorder_policy_vec`) on the routed forecast from the latest
BACKTEST origin <= review date, week 1 = the review week. Series with no forecast at that origin
use the naive rule and are counted in `fallback_reviews`.
Naive policy: reorder when inventory position < NAIVE_REORDER_WEEKS x trailing average weekly
demand; order up to that level + CYCLE_STOCK_WEEKS x the same average. Uses only weeks before
the review date.

Run: .venv/bin/python -m src.backtest [--workdir DIR]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.recommend import (
    N_WEEKS,
    check_forecast_gaps,
    forecast_matrix,
    naive_policy_vec,
    reorder_policy_vec,
    resolve_dirs,
    series_keys,
    week_col,
    weekly_matrix,
)

log = logging.getLogger(__name__)

N_DAYS = (config.END_DATE - config.TEST_START).days + 1  # 182
SERVICE_LEVELS = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
NAIVE_REORDER_GRID = [2, 3, 4, 6, 8, 10, 12]
UNCLASSIFIED = "unclassified"


# ---------------------------------------------------------------------------
# Simulation core
# ---------------------------------------------------------------------------
def run_replay(demand: np.ndarray, on_hand0: np.ndarray, lead_days: np.ndarray,
               review_mask: np.ndarray, decide, record: bool = False,
               warm_start: np.ndarray | None = None) -> dict:
    """Daily replay for all series at once.

    demand:       [S, T] daily demand (day 0 = first test day).
    on_hand0:     [S] stock at the start of day 0. No open orders at the start.
    lead_days:    [S] integer lead times in days, each >= 1.
    review_mask:  [T] True on review days.
    decide:       decide(t, on_hand, on_order) -> [S] order quantities, called on review days.
                  `on_hand` is the stock at the start of day t (after that day's arrivals).

    Order placed on day t with lead L arrives at the start of day t+L, before that day's demand.
    Demand is served from stock; any shortfall is lost. Returns per-series totals.
    warm_start:   [S] first day index counted in the "after warm-up" totals (default 0 = all days).
                  Days before it are still simulated, only excluded from the *_w totals.
    """
    demand = np.asarray(demand, dtype=float)
    S, T = demand.shape
    lead_days = np.asarray(lead_days, dtype=int)
    if (lead_days < 1).any():
        raise ValueError("lead times must be at least 1 day")
    K = int(lead_days.max()) + 1          # ring buffer: slots never collide within a lead time
    pipe = np.zeros((S, K))
    on_hand = np.asarray(on_hand0, dtype=float).copy()
    on_order = np.zeros(S)
    stockout = np.zeros(S)
    demanded = np.zeros(S)
    fulfilled = np.zeros(S)
    lost = np.zeros(S)
    sum_on_hand = np.zeros(S)
    orders = np.zeros(S)
    units_ordered = np.zeros(S)
    traj = np.empty((S, T)) if record else None
    warm = np.zeros(S, dtype=int) if warm_start is None else np.asarray(warm_start, dtype=int)
    stockout_w = np.zeros(S)
    demanded_w = np.zeros(S)
    fulfilled_w = np.zeros(S)

    for t in range(T):
        slot = t % K
        arrivals = pipe[:, slot]
        on_hand += arrivals
        on_order -= arrivals
        pipe[:, slot] = 0.0
        if review_mask[t]:
            q = np.maximum(np.asarray(decide(t, on_hand, on_order), dtype=float), 0.0)
            idx = np.flatnonzero(q > 0)
            if idx.size:
                pipe[idx, (t + lead_days[idx]) % K] += q[idx]
                on_order[idx] += q[idx]
                orders[idx] += 1
                units_ordered[idx] += q[idx]
        d = demand[:, t]
        fill = np.minimum(on_hand, d)
        on_hand -= fill
        short = d - fill
        stockout += short > 0
        active = t >= warm
        stockout_w += (short > 0) & active
        demanded_w += np.where(active, d, 0.0)
        fulfilled_w += np.where(active, fill, 0.0)
        demanded += d
        fulfilled += fill
        lost += short
        sum_on_hand += on_hand
        if record:
            traj[:, t] = on_hand
    return {
        "stockout_days": stockout, "demanded": demanded, "fulfilled": fulfilled, "lost": lost,
        "stockout_days_w": stockout_w, "demanded_w": demanded_w, "fulfilled_w": fulfilled_w,
        "avg_on_hand": sum_on_hand / T, "orders": orders, "units_ordered": units_ordered,
        "traj": traj,
    }


def review_mask_for(days: int) -> np.ndarray:
    """True where the day (counted from TEST_START) is a Monday."""
    dates = pd.date_range(config.TEST_START, periods=days, freq="D")
    return np.asarray(dates.day_of_week == 0)


def origin_for(review_date: pd.Timestamp, origins: list[pd.Timestamp]) -> pd.Timestamp:
    """Latest forecast origin on or before the review date. Never a later origin."""
    eligible = [o for o in origins if o <= review_date]
    if not eligible:
        raise ValueError(f"no forecast origin on or before {review_date.date()}")
    return max(eligible)


def make_model_decide(origin_arrays: dict, origins: list, W: np.ndarray, lead_weeks: np.ndarray,
                      service_level: float, fallback: np.ndarray):
    """Decision closure for the model policy. `fallback` is incremented per series without a forecast."""
    def decide(t, on_hand, on_order):
        review = config.TEST_START + pd.Timedelta(days=t)
        origin = origin_for(review, origins)
        arrs, has = origin_arrays[origin]
        h0 = (review - origin).days // 7
        p = {q: np.nan_to_num(arrs[q][:, h0:]) for q in ("p10", "p50", "p90")}
        pol = reorder_policy_vec(p["p10"], p["p50"], p["p90"], lead_weeks, on_hand, on_order,
                                 service_level=service_level)
        naive = naive_policy_vec(W[:, :week_col(review)], lead_weeks, on_hand, on_order)
        fallback[:] += ~has
        return np.where(has, pol["order_qty"], naive["order_qty"])
    return decide


def make_naive_decide(W: np.ndarray, lead_weeks: np.ndarray, reorder_weeks: float):
    def decide(t, on_hand, on_order):
        review = config.TEST_START + pd.Timedelta(days=t)
        return naive_policy_vec(W[:, :week_col(review)], lead_weeks, on_hand, on_order,
                                reorder_weeks=reorder_weeks)["order_qty"]
    return decide


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_inputs(forecast_dir: Path) -> dict:
    dw = pd.read_parquet(config.CLEAN / "demand_weekly.parquet")
    keys = series_keys(dw)
    W = weekly_matrix(dw, keys, n_cols=N_WEEKS)
    item = pd.read_parquet(config.CLEAN / "item_master.parquet").set_index("sku")
    lead_days = np.maximum(1, np.rint(keys["sku"].map(item["lead_time_days"]).fillna(item["lead_time_days"].median())
                                      .to_numpy(dtype=float))).astype(int)
    unit_cost = keys["sku"].map(item["unit_cost"]).to_numpy(dtype=float)

    sl = pd.read_parquet(config.CLEAN / "sales_lines.parquet", columns=["sku", "site", "date", "qty"])
    sl = sl[(sl["date"] >= config.TEST_START) & (sl["date"] <= config.END_DATE)]
    daily = sl.groupby(["sku", "site", "date"], as_index=False)["qty"].sum().merge(keys, on=["sku", "site"])
    demand = np.zeros((len(keys), N_DAYS))
    np.add.at(demand, (daily["row"].to_numpy(), (daily["date"] - config.TEST_START).dt.days.to_numpy()),
              daily["qty"].to_numpy(dtype=float))

    stock = pd.read_parquet(config.CLEAN / "stock_snapshots.parquet")
    snap = stock[stock["date"] == config.TEST_START][["sku", "site", "on_hand"]]
    on_hand0 = keys.merge(snap, on=["sku", "site"], how="left")["on_hand"].fillna(0).to_numpy(dtype=float)

    cls = pd.read_parquet(config.ARTEFACTS / "classes_backtest.parquet")
    cm = keys.merge(cls[["sku", "site", "abc", "sb_class"]], on=["sku", "site"], how="left")
    sb_class = cm["sb_class"].fillna(UNCLASSIFIED).to_numpy(dtype=object)
    abc = cm["abc"].fillna(UNCLASSIFIED).to_numpy(dtype=object)

    fc = pd.read_parquet(forecast_dir / "forecasts_backtest.parquet")
    fc = fc[fc["model"] == "routed"]
    origins = sorted(pd.to_datetime(fc["origin"]).unique())
    origins = [pd.Timestamp(o) for o in origins]
    origin_arrays = {}
    for o in origins:
        arrs = forecast_matrix(fc[pd.to_datetime(fc["origin"]) == o], keys)
        has = check_forecast_gaps(arrs)
        origin_arrays[o] = (arrs, has)
    return {
        "keys": keys, "W": W, "demand": demand, "on_hand0": on_hand0, "lead_days": lead_days,
        "unit_cost": unit_cost, "sb_class": sb_class, "abc": abc, "origins": origins,
        "origin_arrays": origin_arrays, "review_mask": review_mask_for(N_DAYS),
        # warm-up: the first lead time plus one week. Counted days are t >= lead_days + 7.
        "warm_start": lead_days + 7,
    }


# ---------------------------------------------------------------------------
# Runs and metrics
# ---------------------------------------------------------------------------
def run_model(inp: dict, service_level: float = config.SERVICE_LEVEL, record: bool = False) -> dict:
    fallback = np.zeros(len(inp["keys"]))
    lead_weeks = inp["lead_days"] / 7.0
    decide = make_model_decide(inp["origin_arrays"], inp["origins"], inp["W"], lead_weeks,
                               service_level, fallback)
    res = run_replay(inp["demand"], inp["on_hand0"], inp["lead_days"], inp["review_mask"], decide, record,
                     warm_start=inp["warm_start"])
    res["fallback"] = fallback
    return res


def run_naive(inp: dict, reorder_weeks: float = config.NAIVE_REORDER_WEEKS, record: bool = False) -> dict:
    lead_weeks = inp["lead_days"] / 7.0
    decide = make_naive_decide(inp["W"], lead_weeks, reorder_weeks)
    res = run_replay(inp["demand"], inp["on_hand0"], inp["lead_days"], inp["review_mask"], decide, record,
                     warm_start=inp["warm_start"])
    res["fallback"] = np.zeros(len(inp["keys"]))
    return res


def metrics(res: dict, unit_cost: np.ndarray, mask: np.ndarray) -> dict:
    dem = res["demanded"][mask].sum()
    ful = res["fulfilled"][mask].sum()
    dem_w = res["demanded_w"][mask].sum()
    ful_w = res["fulfilled_w"][mask].sum()
    so = res["stockout_days"][mask].sum()
    so_w = res["stockout_days_w"][mask].sum()
    return {
        "n_series": int(mask.sum()),
        "stockout_days": int(so),
        "fill_rate": float(ful / dem) if dem > 0 else float("nan"),
        # counted from each series' lead time + 7 days (see load_inputs); full period is kept above
        "stockout_days_after_warmup": int(so_w),
        "fill_rate_after_warmup": float(ful_w / dem_w) if dem_w > 0 else float("nan"),
        "warmup_stockout_share": float((so - so_w) / so) if so > 0 else float("nan"),
        "avg_stock_value": float((res["avg_on_hand"][mask] * unit_cost[mask]).sum()),
        "avg_stock_units": float(res["avg_on_hand"][mask].sum()),
        "orders_placed": int(res["orders"][mask].sum()),
        "units_ordered": float(res["units_ordered"][mask].sum()),
        "lost_units": float(res["lost"][mask].sum()),
        "fallback_reviews": int(res["fallback"][mask].sum()),
    }


def policy_table(policy: str, res: dict, inp: dict) -> pd.DataFrame:
    rows = [{"policy": policy, "group_type": "overall", "group": "all",
             **metrics(res, inp["unit_cost"], np.ones(len(inp["keys"]), bool))}]
    for gtype, labels in (("sb_class", inp["sb_class"]), ("abc", inp["abc"])):
        for g in sorted(set(labels)):
            rows.append({"policy": policy, "group_type": gtype, "group": g,
                         **metrics(res, inp["unit_cost"], labels == g)})
    return pd.DataFrame(rows)


def _value_for_target(values: np.ndarray, fill: np.ndarray, target: float) -> float:
    """Smallest stock value whose fill rate reaches `target` (linear interpolation). NaN if never."""
    order = np.argsort(values)
    v, f = values[order], fill[order]
    hit = np.flatnonzero(f >= target)
    if hit.size == 0:
        return float("nan")
    i = hit[0]
    if i == 0:
        return float(v[0])
    span = f[i] - f[i - 1]
    w = 0.0 if span == 0 else (target - f[i - 1]) / span
    return float(v[i - 1] + w * (v[i] - v[i - 1]))


def _interp(x_target: float, xs: np.ndarray, ys: np.ndarray) -> float:
    """Linear interpolation of ys over xs at x_target. NaN outside the frontier's range."""
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    if x_target < xs[0] or x_target > xs[-1]:
        return float("nan")
    return float(np.interp(x_target, xs, ys))


def equal_stock_comparison(frontier: pd.DataFrame, model_default: dict, naive_default: dict) -> dict:
    m = frontier[frontier["policy"] == "model"]
    n = frontier[frontier["policy"] == "naive"]
    mv, nv = m["avg_stock_value"].to_numpy(), n["avg_stock_value"].to_numpy()
    mf, nf = m["fill_rate"].to_numpy(), n["fill_rate"].to_numpy()
    ms, ns = m["stockout_days"].to_numpy(float), n["stockout_days"].to_numpy(float)
    mdv, ndv = model_default["avg_stock_value"], naive_default["avg_stock_value"]
    naive_fill_at_model_value = _interp(mdv, nv, nf)
    naive_so_at_model_value = _interp(mdv, nv, ns)
    naive_value_for_model_fill = _value_for_target(nv, nf, model_default["fill_rate"])
    model_fill_at_naive_value = _interp(ndv, mv, mf)
    model_so_at_naive_value = _interp(ndv, mv, ms)
    model_value_for_naive_fill = _value_for_target(mv, mf, naive_default["fill_rate"])
    pct = lambda a, b: float((a - b) / b * 100) if np.isfinite(a) and b else float("nan")
    # If the model's cheapest sweep point already beats the naive fill rate, the value above is only
    # an upper bound (the cheapest model point in the sweep), not an interpolated crossing.
    model_bound = bool(mf.min() >= naive_default["fill_rate"])
    return {
        "equal_stock_model_value_for_naive_fill_rate_is_bound": model_bound,
        "equal_stock_model_value": mdv,
        "equal_stock_naive_fill_rate_at_model_value": naive_fill_at_model_value,
        "equal_stock_naive_stockout_days_at_model_value": naive_so_at_model_value,
        "equal_stock_naive_value_for_model_fill_rate": naive_value_for_model_fill,
        "equal_stock_naive_value_change_pct": pct(naive_value_for_model_fill, mdv),
        "equal_stock_naive_value_reference": ndv,
        "equal_stock_model_fill_rate_at_naive_value": model_fill_at_naive_value,
        "equal_stock_model_stockout_days_at_naive_value": model_so_at_naive_value,
        "equal_stock_model_value_for_naive_fill_rate": model_value_for_naive_fill,
        "equal_stock_model_value_change_pct": pct(model_value_for_naive_fill, ndv),
    }


def frontier(inp: dict) -> pd.DataFrame:
    rows = []
    for sl in SERVICE_LEVELS:
        res = run_model(inp, service_level=sl)
        mt = metrics(res, inp["unit_cost"], np.ones(len(inp["keys"]), bool))
        rows.append({"policy": "model", "param": sl, "param_name": "service_level", **mt})
    for rw in NAIVE_REORDER_GRID:
        res = run_naive(inp, reorder_weeks=rw)
        mt = metrics(res, inp["unit_cost"], np.ones(len(inp["keys"]), bool))
        rows.append({"policy": "naive", "param": rw, "param_name": "reorder_weeks", **mt})
    return pd.DataFrame(rows)


def headline(summary_overall: pd.DataFrame, eq: dict, forecast_dir: Path) -> dict:
    m = summary_overall[summary_overall["policy"] == "model"].iloc[0]
    n = summary_overall[summary_overall["policy"] == "naive"].iloc[0]
    red = (n["stockout_days"] - m["stockout_days"]) / n["stockout_days"] * 100 if n["stockout_days"] else float("nan")
    vchg = (m["avg_stock_value"] - n["avg_stock_value"]) / n["avg_stock_value"] * 100
    out = {
        "stockout_days_model_after_warmup": int(m["stockout_days_after_warmup"]),
        "stockout_days_naive_after_warmup": int(n["stockout_days_after_warmup"]),
        "stockout_reduction_pct_after_warmup": float(
            (n["stockout_days_after_warmup"] - m["stockout_days_after_warmup"]) / n["stockout_days_after_warmup"] * 100
        ) if n["stockout_days_after_warmup"] else float("nan"),
        "fill_rate_model_after_warmup": float(m["fill_rate_after_warmup"]),
        "fill_rate_naive_after_warmup": float(n["fill_rate_after_warmup"]),
        "warmup_stockout_share_model": float(m["warmup_stockout_share"]),
        "warmup_stockout_share_naive": float(n["warmup_stockout_share"]),
        "warmup_definition": "counted days t >= lead_time_days + 7 from TEST_START, per series",
        "stockout_days_model": int(m["stockout_days"]),
        "stockout_days_naive": int(n["stockout_days"]),
        "stockout_reduction_pct": float(red),
        "fill_rate_model": float(m["fill_rate"]),
        "fill_rate_naive": float(n["fill_rate"]),
        "avg_stock_value_model": float(m["avg_stock_value"]),
        "avg_stock_value_naive": float(n["avg_stock_value"]),
        "stock_value_change_pct": float(vchg),
        "n_series": int(m["n_series"]),
        "test_start": str(config.TEST_START.date()),
        "test_end": str(config.END_DATE.date()),
        "fallback_reviews_model": int(m["fallback_reviews"]),
        "service_level_default": config.SERVICE_LEVEL,
        "naive_reorder_weeks_default": config.NAIVE_REORDER_WEEKS,
        "forecast_dir": str(forecast_dir),
    }
    out.update({k: (v if isinstance(v, bool) else (None if not np.isfinite(v) else float(v)))
                for k, v in eq.items()})
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_frontier(front: pd.DataFrame, model_default: dict, naive_default: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for pol, label, color in (("model", "Model policy (service level sweep)", "#1f4e79"),
                              ("naive", "Naive policy (reorder weeks sweep)", "#b5651d")):
        d = front[front["policy"] == pol].sort_values("avg_stock_value")
        ax.plot(d["avg_stock_value"], d["fill_rate"], "-o", color=color, label=label)
        for _, r in d.iterrows():
            ax.annotate(f"{r['param']:g}", (r["avg_stock_value"], r["fill_rate"]), fontsize=7,
                        xytext=(4, -10), textcoords="offset points", color=color)
    ax.scatter([model_default["avg_stock_value"]], [model_default["fill_rate"]], s=180, marker="*",
               color="#1f4e79", zorder=5, label="Model default")
    ax.scatter([naive_default["avg_stock_value"]], [naive_default["fill_rate"]], s=140, marker="*",
               color="#b5651d", zorder=5, label="Naive default")
    ax.set_xlabel("Average stock value (sum of mean on-hand x unit cost)")
    ax.set_ylabel("Fill rate")
    ax.set_title("Fill rate vs stock value (point labels: service level / reorder weeks)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_stockouts_by_class(by_class: pd.DataFrame, path: Path) -> None:
    d = by_class[by_class["group_type"] == "sb_class"]
    groups = [g for g in ["smooth", "erratic", "intermittent", "lumpy", UNCLASSIFIED] if g in set(d["group"])]
    m = d[d["policy"] == "model"].set_index("group").reindex(groups)["stockout_days"]
    n = d[d["policy"] == "naive"].set_index("group").reindex(groups)["stockout_days"]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, n.to_numpy(), 0.4, label="Naive", color="#b5651d")
    ax.bar(x + 0.2, m.to_numpy(), 0.4, label="Model", color="#1f4e79")
    ax.set_xticks(x, groups)
    ax.set_ylabel("Stock-out series-days")
    ax.set_title("Stock-out days by Syntetos-Boylan class (test period)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_example(inp: dict, res_m: dict, res_n: dict, path: Path) -> None:
    keys = inp["keys"]
    cls = pd.read_parquet(config.ARTEFACTS / "classes_backtest.parquet")
    cand = keys.merge(cls[["sku", "site", "sb_class", "revenue"]], on=["sku", "site"])
    cand = cand[(cand["sb_class"] == "smooth")].sort_values("revenue", ascending=False)
    row = int(cand.iloc[0]["row"])
    sku, site = keys.loc[row, "sku"], keys.loc[row, "site"]
    days = pd.date_range(config.TEST_START, periods=N_DAYS, freq="D")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(days, inp["demand"][row], width=0.8, color="#cccccc", label="Daily demand")
    ax.step(days, res_m["traj"][row], where="post", color="#1f4e79", label="On hand: model")
    ax.step(days, res_n["traj"][row], where="post", color="#b5651d", label="On hand: naive")
    ax.set_title(f"Example series {sku} at {site} (smooth, highest revenue): daily stock under both policies")
    ax.set_ylabel("Units")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=None, help="read forecasts from and write results under DIR (stub runs)")
    args = ap.parse_args(argv)
    forecast_dir, _, results_dir = resolve_dirs(args.workdir)
    results_dir.mkdir(parents=True, exist_ok=True)

    inp = load_inputs(forecast_dir)
    log.info("series %d, days %d, origins %d", len(inp["keys"]), N_DAYS, len(inp["origins"]))
    res_m = run_model(inp, record=True)
    res_n = run_naive(inp, record=True)
    summary = pd.concat([policy_table("model", res_m, inp).iloc[[0]],
                         policy_table("naive", res_n, inp).iloc[[0]]], ignore_index=True)
    by_class = pd.concat([policy_table("model", res_m, inp), policy_table("naive", res_n, inp)],
                         ignore_index=True)
    by_class = by_class[by_class["group_type"] != "overall"].reset_index(drop=True)
    front = frontier(inp)

    model_default = summary[summary["policy"] == "model"].iloc[0].to_dict()
    naive_default = summary[summary["policy"] == "naive"].iloc[0].to_dict()
    eq = equal_stock_comparison(front, model_default, naive_default)
    head = headline(summary, eq, forecast_dir)

    summary.to_csv(results_dir / "backtest_summary.csv", index=False)
    by_class.to_csv(results_dir / "backtest_by_class.csv", index=False)
    front.to_csv(results_dir / "backtest_frontier.csv", index=False)
    (results_dir / "backtest_headline.json").write_text(json.dumps(head, indent=2) + "\n")
    plot_frontier(front, model_default, naive_default, results_dir / "fig_backtest_frontier.png")
    plot_stockouts_by_class(by_class, results_dir / "fig_backtest_stockouts_by_class.png")
    plot_example(inp, res_m, res_n, results_dir / "fig_backtest_example.png")

    print(f"backtest over {len(inp['keys'])} series, {N_DAYS} days")
    print(f"stock-out days: model {head['stockout_days_model']} vs naive {head['stockout_days_naive']} "
          f"({head['stockout_reduction_pct']:.1f}% fewer)")
    print(f"fill rate: model {head['fill_rate_model']:.4f} vs naive {head['fill_rate_naive']:.4f}")
    print(f"avg stock value: model {head['avg_stock_value_model']:,.0f} vs naive "
          f"{head['avg_stock_value_naive']:,.0f} ({head['stock_value_change_pct']:+.1f}%)")


if __name__ == "__main__":
    main()
