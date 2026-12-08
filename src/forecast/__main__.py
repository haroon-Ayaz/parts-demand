"""Stage 3 entrypoint: ``.venv/bin/python -m src.forecast [--quick N]``.

Runs every model at the validation origin (VALID_START), each BACKTEST_ORIGIN and the LIVE_ORIGIN.
Picks a forecaster per sb_class on the validation origin, then writes the artefacts, metrics,
figures, MLflow runs and results/forecast_notes.md.

--quick N runs on a seeded random subset of N series and writes nothing to artefacts/results/mlruns.
"""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd

from src import classify, config
from src.forecast import baselines, common, intermittent, lgbm

log = logging.getLogger("src.forecast")

ALL_MODELS = common.MODELS + ["routed"]
CACHE_SIGNATURE = (f"ets{baselines.ETS_SEASON_LONG}_r{lgbm.N_ROUNDS}_"
                   f"tsb{intermittent.TSB_ALPHA}_h{config.HORIZON_WEEKS}")


# ---- class labels per origin ----------------------------------------------------------

def point_in_time_classes(demand: pd.DataFrame, sales: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Classes computed on weeks before ``origin`` only (used where the stored tables would leak)."""
    return classify.build_classes(demand, sales, origin)[["sku", "site", "abc", "sb_class"]]


def class_table(origin: pd.Timestamp, keys: pd.DataFrame, bt: pd.DataFrame, live: pd.DataFrame,
                demand_full: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Labels (sku, site, abc, sb_class, class_source) for the series with history at origin.

    * LIVE_ORIGIN: classes_live (all data).
    * VALID_START: point-in-time on weeks < VALID_START. classes_backtest uses data up to TEST_START,
      which would include the validation targets.
    * Backtest origins: classes_backtest, with point-in-time labels for series that first sold after
      TEST_START (they are absent from classes_backtest).
    """
    if origin == config.LIVE_ORIGIN:
        src, base = "classes_live", live
    elif origin == config.VALID_START:
        src, base = "point_in_time", point_in_time_classes(demand_full, sales, origin)
    else:
        src, base = "classes_backtest", bt
    table = keys.merge(base[["sku", "site", "abc", "sb_class"]], on=["sku", "site"], how="left")
    table["class_source"] = src
    missing = table["sb_class"].isna()
    if missing.any():
        fb = keys.loc[missing.to_numpy()].merge(
            point_in_time_classes(demand_full, sales, origin), on=["sku", "site"], how="left")
        table.loc[missing.to_numpy(), ["abc", "sb_class"]] = fb[["abc", "sb_class"]].to_numpy()
        table.loc[missing.to_numpy(), "class_source"] = "point_in_time_fallback"
    if table["sb_class"].isna().any():
        raise ValueError(f"unclassified series at origin {origin.date()}")
    table["origin"] = origin
    return table


# ---- running the models at one origin ---------------------------------------------------

def run_origin(demand: pd.DataFrame, origin: pd.Timestamp, class_tab: pd.DataFrame,
               item_cat: pd.DataFrame, levels: dict, timings: dict) -> dict[str, pd.DataFrame]:
    train = common.train_slice(demand, origin)
    hk = baselines.history_keys(train)[["sku", "site"]]
    static = (hk.merge(item_cat, on="sku", how="left")
              .merge(class_tab[["sku", "site", "abc", "sb_class"]], on=["sku", "site"], how="left"))
    static = static[["category", "site", "abc", "sb_class"]].copy()
    static["category"] = static["category"].astype(object)
    # keys are in history order; static is aligned with hk
    tm: dict = {}
    frames = {
        "seasonal_naive": baselines.seasonal_naive(train, origin, tm),
        "ets": baselines.ets(train, origin, tm),
        "croston": intermittent.croston(train, origin, tm),
        "tsb": intermittent.tsb(train, origin, tm),
        "lgbm": lgbm.fit_predict(demand, hk, static, origin, levels, tm),
    }
    for k, v in tm.items():
        timings.setdefault(k, []).append((origin, round(v, 2)))
    base_keys = frames["lgbm"][["sku", "site", "h"]].sort_values(["sku", "site", "h"]).reset_index(drop=True)
    for name, f in frames.items():
        other = f[["sku", "site", "h"]].sort_values(["sku", "site", "h"]).reset_index(drop=True)
        if not other.equals(base_keys):
            raise ValueError(f"{name} key set differs from lgbm at {origin.date()}")
    return frames


def stack_models(frames: dict[str, pd.DataFrame], class_tab: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    all_fc = pd.concat(frames.values(), ignore_index=True)
    return all_fc.merge(class_tab[["sku", "site", "origin", "abc", "sb_class"]],
                        on=["sku", "site", "origin"], how="left")


def apply_routing(all_fc: pd.DataFrame, routing: dict[str, str]) -> pd.DataFrame:
    """Keep, for each series, the rows of the model chosen for its sb_class; relabel 'routed'."""
    chosen = all_fc["sb_class"].map(routing)
    if chosen.isna().any():
        raise ValueError("a series has an sb_class with no routing rule")
    keep = all_fc.loc[all_fc["model"].to_numpy() == chosen.to_numpy()].copy()
    keep["model"] = "routed"
    return keep


# ---- routing -----------------------------------------------------------------------------

def choose_routing(val_fc: pd.DataFrame, val_actual: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Mean pinball on the validation origin per (model, sb_class). Tie or missing -> default."""
    err = val_fc.merge(val_actual[["sku", "site", "week_start", "qty"]],
                       on=["sku", "site", "week_start"], how="inner")
    err["scale"] = np.nan
    rows = common.score_rows(err.assign(abc="all"), ["model", "sb_class"])
    pinb = rows.pivot(index="sb_class", columns="model", values="pinball")
    counts = rows.groupby("sb_class")["n_rows"].first()
    routing, table = {}, []
    for c in common.SB_CLASSES:
        default = common.DEFAULT_ROUTING[c]
        if c not in pinb.index:
            choice, source = default, "default (no validation rows)"
            rec = {m: np.nan for m in common.MODELS}
            n = 0
        else:
            rec = {m: float(pinb.loc[c, m]) for m in common.MODELS if m in pinb.columns}
            best = min(rec, key=rec.get)
            if rec[default] - rec[best] <= 1e-9 * max(abs(rec[best]), 1.0):
                choice, source = default, "default (tied with best)"
            else:
                choice, source = best, "argmin"
            n = int(counts.loc[c])
        routing[c] = choice
        table.append({"sb_class": c, "chosen_model": choice, "source": source, "n_rows": n,
                      **{f"pinball_{m}": rec.get(m, np.nan) for m in common.MODELS}})
    return routing, pd.DataFrame(table)


# ---- metrics and outputs -----------------------------------------------------------------

def scored(fc: pd.DataFrame, demand: pd.DataFrame, classes: pd.DataFrame,
           scales: pd.DataFrame) -> pd.DataFrame:
    actual = demand[["sku", "site", "week_start", "qty"]]
    err = fc.merge(actual, on=["sku", "site", "week_start"], how="inner")  # actuals <= END_DATE only
    err = err.merge(classes[["sku", "site", "origin", "abc", "sb_class"]],
                    on=["sku", "site", "origin"], how="left")
    err = err.merge(scales, on=["sku", "site", "origin"], how="left")
    return err


def scales_for(demand: pd.DataFrame, origins: list) -> pd.DataFrame:
    frames = []
    for o in origins:
        s = common.naive_scale(common.train_slice(demand, o))
        frames.append(s.assign(origin=o))
    return pd.concat(frames, ignore_index=True)


def fmt_metrics(df: pd.DataFrame) -> pd.DataFrame:
    return df.round({"MASE": 4, "MASE_median": 4, "pinball": 4, "coverage_80": 4, "bias": 4})


def write_plots(by_class: pd.DataFrame, routed_fc: pd.DataFrame, demand: pd.DataFrame,
                classes_at_origin: pd.DataFrame, origin: pd.Timestamp) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = common.MODELS + ["routed"]
    classes = common.SB_CLASSES
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / len(models)
    x = np.arange(len(classes))
    for i, m in enumerate(models):
        vals = [by_class.loc[(by_class["model"] == m) & (by_class["sb_class"] == c), "pinball"]
                .to_numpy() for c in classes]
        vals = [v[0] if len(v) else np.nan for v in vals]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=m)
    ax.set_xticks(x, classes)
    ax.set_ylabel("mean pinball loss (units of qty, mean over P10/P50/P90)")
    ax.set_title("Forecast pinball loss by model and sb_class (backtest origins)")
    ax.legend(ncols=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(config.RESULTS / "fig_forecast_pinball_by_class.png", dpi=120)
    plt.close(fig)

    # examples: one series per class, median volume among series with >= 104 weeks of history
    hist = demand[demand["week_start"] < origin]
    wk = hist.groupby(["sku", "site"])["qty"].size().rename("n_weeks")
    mean_w = hist.groupby(["sku", "site"])["qty"].mean().rename("mean_w")
    info = pd.concat([wk, mean_w], axis=1).reset_index()
    info = info.merge(classes_at_origin[["sku", "site", "sb_class"]], on=["sku", "site"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, c in zip(axes.ravel(), classes):
        pool = info[(info["sb_class"] == c) & (info["n_weeks"] >= 104)].sort_values(["mean_w", "sku", "site"])
        if pool.empty:
            ax.set_title(f"{c}: no example series")
            continue
        pick = pool.iloc[len(pool) // 2]
        key = demand[(demand["sku"] == pick["sku"]) & (demand["site"] == pick["site"])]
        past = key[(key["week_start"] < origin) & (key["week_start"] >= origin - pd.Timedelta(weeks=52))]
        fut = key[(key["week_start"] >= origin) & (key["week_start"] < origin + pd.Timedelta(weeks=12))]
        band = routed_fc[(routed_fc["sku"] == pick["sku"]) & (routed_fc["site"] == pick["site"])
                         & (routed_fc["origin"] == origin)].sort_values("h")
        ax.plot(past["week_start"], past["qty"], color="0.3", lw=1, label="actual (history)")
        ax.plot(fut["week_start"], fut["qty"], "o-", color="k", ms=3, lw=1, label="actual")
        ax.fill_between(band["week_start"], band["p10"], band["p90"], color="tab:blue", alpha=0.25,
                        label="P10-P90 (routed)")
        ax.plot(band["week_start"], band["p50"], color="tab:blue", lw=1.5, label="P50 (routed)")
        ax.set_title(f"{c}: {pick['sku']} @ {pick['site']} (model: {band['model'].iloc[0] if len(band) else 'n/a'})",
                     fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Routed forecast with band, origin {origin.date()}", fontsize=10)
    fig.tight_layout()
    fig.savefig(config.RESULTS / "fig_forecast_examples.png", dpi=120)
    plt.close(fig)


def log_mlflow(overall: pd.DataFrame, params: dict) -> None:
    import os
    # MLflow 3.x refuses the file store unless opted in; the plan fixes the file: URI.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow
    mlflow.set_tracking_uri(f"file:{config.MLRUNS}")
    mlflow.set_experiment("parts-demand")
    for _, r in overall.iterrows():
        with mlflow.start_run(run_name=f"forecast_{r['model']}"):
            mlflow.log_params({**params, "model": r["model"]})
            mlflow.log_metrics({
                "MASE": float(r["MASE"]), "MASE_median": float(r["MASE_median"]),
                "pinball": float(r["pinball"]), "coverage_80": float(r["coverage_80"]),
                "bias": float(r["bias"]) if pd.notna(r["bias"]) else 0.0,
                "n_series": float(r["n_series"]), "n_rows": float(r["n_rows"]),
            })


def write_notes(path, meta: dict, timing: pd.DataFrame, routing: pd.DataFrame,
                overall: pd.DataFrame, by_class: pd.DataFrame, by_abc: pd.DataFrame,
                class_src: pd.DataFrame, extra: dict) -> None:
    lines = ["# Forecast stage notes (generated by `python -m src.forecast`)", ""]
    lines += ["## Run", ""]
    for k, v in meta.items():
        lines.append(f"- {k}: {v}")
    lines += ["", "## Timing (wall seconds, summed over origins)", ""]
    lines.append(timing.to_markdown(index=False))
    lines += ["", "## Routing (validation origin, mean pinball per sb_class)", ""]
    lines.append(routing.round(4).to_markdown(index=False))
    lines += ["", "## Overall metrics (backtest origins, 12-week horizon, actuals <= END_DATE)", ""]
    lines.append(fmt_metrics(overall).to_markdown(index=False))
    lines += ["", "## By sb_class", ""]
    lines.append(fmt_metrics(by_class).to_markdown(index=False))
    lines += ["", "## By abc", ""]
    lines.append(fmt_metrics(by_abc).to_markdown(index=False))
    lines += ["", "## Class labels used per origin", ""]
    lines.append(class_src.to_markdown(index=False))
    lines += ["", "## Choices and deviations", ""]
    lines += [f"- {x}" for x in extra.get("choices", [])]
    lines += ["", "## Observations", ""]
    lines += [f"- {x}" for x in extra.get("observations", [])]
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", type=int, default=None, help="run on N seeded random series; write nothing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    t_start = time.time()
    if not args.quick:
        config.ensure_dirs()

    demand_full = common.load_demand()
    sales = pd.read_parquet(config.CLEAN / "sales_lines.parquet",
                            columns=["date", "sku", "site", "qty", "unit_price"])
    item_cat = common.load_item_category()
    bt = common.load_classes("backtest")
    live = common.load_classes("live")
    levels = {"category": sorted(item_cat["category"].dropna().unique()),
              "site": config.SITES, "abc": common.ABC_CLASSES, "sb_class": common.SB_CLASSES}

    if args.quick:
        keys_sub = common.sample_keys(demand_full, args.quick)
        demand = demand_full.merge(keys_sub, on=["sku", "site"])
        log.info("quick mode: %d series", len(keys_sub))
    else:
        demand = demand_full

    origins = [config.VALID_START] + list(config.BACKTEST_ORIGINS) + [config.LIVE_ORIGIN]
    timing_rows: list = []
    model_times: dict = {}  # model -> [(origin, seconds)]
    class_tabs: dict = {}
    frames_by_origin: dict = {}
    cache_dir = config.ARTEFACTS / "_cache"
    if not args.quick:
        cache_dir.mkdir(parents=True, exist_ok=True)
    for o in origins:
        t0 = time.time()
        cache_path = cache_dir / f"origin_{o.date()}_{CACHE_SIGNATURE}.pkl"
        kind = "validation" if o == config.VALID_START else "live" if o == config.LIVE_ORIGIN else "backtest"
        cached_elapsed = float("nan")
        if not args.quick and cache_path.exists():
            obj = pd.read_pickle(cache_path)
            frames, class_tabs[o], tm_o, n_series = obj[:4]
            if len(obj) > 4:
                cached_elapsed = obj[4]
            log.info("origin %s loaded from cache %s", o.date(), cache_path.name)
        else:
            keys = baselines.history_keys(common.train_slice(demand, o))[["sku", "site"]]
            n_series = len(keys)
            class_tabs[o] = class_table(o, keys, bt, live, demand_full, sales)
            tm_o: dict = {}
            frames = run_origin(demand, o, class_tabs[o], item_cat, levels, tm_o)
            cached_elapsed = time.time() - t0
            if not args.quick:
                pd.to_pickle((frames, class_tabs[o], tm_o, n_series, cached_elapsed), cache_path)
        frames_by_origin[o] = frames
        for m, sec in tm_o.items():
            model_times.setdefault(m, []).extend(sec)
        elapsed_o = cached_elapsed
        per_model = {f"{m}_s": round(sum(x for oo, x in v if oo == o), 1) for m, v in model_times.items()}
        log.info("origin %s done in %.1fs (%d series) %s", o.date(), elapsed_o, n_series, per_model)
        timing_rows.append({"origin": o.date().isoformat(), "kind": kind,
                            "seconds_total": round(elapsed_o, 1), "n_series": n_series, **per_model})
    model_time = {m: round(sum(sec for _, sec in lst), 1) for m, lst in model_times.items()}

    # routing on the validation origin
    val_all = stack_models(frames_by_origin[config.VALID_START], class_tabs[config.VALID_START],
                           config.VALID_START)
    val_actual = common.actual_window(demand, config.VALID_START)
    val_fc = val_all.merge(val_actual[["sku", "site", "week_start"]], on=["sku", "site", "week_start"])
    routing, routing_tbl = choose_routing(val_fc, val_actual)
    log.info("routing: %s", routing)

    # backtest forecasts
    bt_frames = []
    bt_classes = []
    for o in config.BACKTEST_ORIGINS:
        all_fc = stack_models(frames_by_origin[o], class_tabs[o], o)
        routed = apply_routing(all_fc, routing).drop(columns=["abc", "sb_class"])
        base = all_fc.drop(columns=["abc", "sb_class"])
        bt_frames.append(pd.concat([base, routed], ignore_index=True))
        bt_classes.append(class_tabs[o])
    backtest = pd.concat(bt_frames, ignore_index=True)[common.FC_COLS]
    backtest = backtest.sort_values(["origin", "model", "sku", "site", "h"]).reset_index(drop=True)
    class_all = pd.concat(class_tabs.values(), ignore_index=True)

    # live forecast: routed rows, model column = chosen model name
    live_all = stack_models(frames_by_origin[config.LIVE_ORIGIN], class_tabs[config.LIVE_ORIGIN],
                            config.LIVE_ORIGIN)
    chosen = live_all["sb_class"].map(routing)
    live_fc = live_all.loc[live_all["model"].to_numpy() == chosen.to_numpy()].copy()
    live_fc = live_fc[common.FC_COLS].sort_values(["sku", "site", "h"]).reset_index(drop=True)

    # metrics on backtest origins
    scales = scales_for(demand, list(config.BACKTEST_ORIGINS))
    cls_bt = class_all.loc[class_all["origin"].isin(config.BACKTEST_ORIGINS)]
    err = scored(backtest, demand, cls_bt, scales)
    by_class = common.score_rows(err, ["model", "sb_class"])
    by_abc = common.score_rows(err, ["model", "abc"])
    overall = common.score_rows(err.assign(sb_class="all", abc="all"), ["model", "sb_class"])
    overall = overall.drop(columns=["sb_class"])
    overall_out = overall[["model", "n_series", "n_rows", "MASE", "MASE_median", "n_series_mase",
                           "n_mase_skipped_pairs", "pinball", "coverage_80", "bias"]]

    elapsed = time.time() - t_start
    meta = {
        "series (after quick subsample)": demand[["sku", "site"]].drop_duplicates().shape[0],
        "quick mode": args.quick or "off",
        "origins": f"validation {config.VALID_START.date()}, {len(config.BACKTEST_ORIGINS)} backtest, live {config.LIVE_ORIGIN.date()}",
        "total runtime (s)": round(elapsed, 1),
    }
    timing_df = pd.DataFrame(
        [{"model": m, "seconds_summed_over_origins": s} for m, s in model_time.items()])
    print(f"runtime {elapsed:.1f}s")
    print("routing:", routing)
    print(fmt_metrics(overall_out).to_string(index=False))
    print(fmt_metrics(by_class).to_string(index=False))

    if args.quick:
        return

    # ---- write everything (full run only) ----
    backtest.to_parquet(config.ARTEFACTS / "forecasts_backtest.parquet", index=False)
    live_fc.to_parquet(config.ARTEFACTS / "forecasts_live.parquet", index=False)
    class_all.to_parquet(config.ARTEFACTS / "forecast_classes.parquet", index=False)
    routing_tbl.to_csv(config.RESULTS / "routing.csv", index=False)
    fmt_metrics(by_class).to_csv(config.RESULTS / "forecast_metrics_by_class.csv", index=False)
    fmt_metrics(by_abc).to_csv(config.RESULTS / "forecast_metrics_by_abc.csv", index=False)
    fmt_metrics(overall_out).to_csv(config.RESULTS / "forecast_metrics_overall.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(config.RESULTS / "forecast_timings_by_origin.csv", index=False)
    timing_df.to_csv(config.RESULTS / "forecast_timings_by_model.csv", index=False)

    o0 = config.BACKTEST_ORIGINS[0]
    write_plots(by_class, backtest[backtest["model"] == "routed"], demand,
                cls_bt[cls_bt["origin"] == o0], o0)
    params = {"horizon": config.HORIZON_WEEKS, "backtest_origins": len(config.BACKTEST_ORIGINS),
              "ets_season_long": baselines.ETS_SEASON_LONG, "tsb_alpha": intermittent.TSB_ALPHA,
              "lgbm_rounds": lgbm.N_ROUNDS, "lgbm_train_origins": lgbm.N_TRAIN_ORIGINS,
              "routing": str(routing)}
    log_mlflow(overall_out, params)

    class_src = (class_all.groupby(["origin", "class_source"]).size().rename("n_series")
                 .reset_index())
    class_src["origin"] = class_src["origin"].dt.date.astype(str)
    write_notes(config.RESULTS / "forecast_notes.md", meta, timing_df, routing_tbl, overall_out,
                by_class, by_abc, class_src, _notes_extra(routing_tbl, overall_out, by_class))
    log.info("wrote artefacts, results, figures, mlflow runs and notes in %.1fs", time.time() - t_start)


def _notes_extra(routing_tbl, overall_out, by_class) -> dict:
    ov = overall_out.set_index("model")
    bc = by_class.set_index(["model", "sb_class"])
    choices = [
        "Models: seasonal_naive = SeasonalNaive(52) with native 80% intervals; WindowAverage(12) "
        "(negative binomial intervals) for series with 12-51 weeks; HistoricAverage (negative binomial) under 12 weeks.",
        "ets = AutoETS with season_length=52 for series with 104+ weeks, season_length=1 for 8-103 weeks, "
        "WindowAverage/HistoricAverage fallback under 8 weeks (AutoETS raises 'tiny datasets' below 8 observations).",
        "croston = CrostonClassic; tsb = TSB(alpha_d=0.1, alpha_p=0.1). Both are point forecasts; P10/P90 from a "
        "negative binomial with per-series dispersion from training weeks (ConformalIntervals not tried).",
        "P50 = point forecast (mean) for statsforecast models, an approximation documented here. Quantiles clipped at 0 and sorted.",
        "lgbm: one model per quantile, 400 rounds, learning rate 0.05, 63 leaves, min_data_in_leaf 50, feature_fraction 0.8; "
        "24 training origins per forecast origin (O-12-4k weeks); all targets asserted before O; target and level features scaled by s = mean(last 13 weeks)+1.",
        f"Routing: decided on the validation origin only ({config.VALID_START.date()}, 12 weeks), with classes computed "
        "on weeks before VALID_START (classes_backtest would include the validation targets). Default mapping used where "
        "the default model ties the best, or where a class has no validation rows.",
        "Class labels: classes_backtest for backtest origins; series first sold after TEST_START have no row there and get "
        "point-in-time labels at their origin (artefacts/forecast_classes.parquet records the source of each label).",
        "routed rows in the backtest file are copies of the chosen model's rows per series' class. In forecasts_live.parquet "
        "the model column holds the chosen model name.",
        "Season decision: AutoETS(season_length=52) kept. A one-origin timing run at 2025-06-30 took 140 s for ets(), "
        "under the 10-minute threshold.",
        "MLflow 3.x refuses the file store unless MLFLOW_ALLOW_FILE_STORE=true, which log_mlflow sets; the plan's file:mlruns URI is kept.",
        "Per-origin results are cached in artefacts/_cache (keyed by ETS season, LightGBM rounds, TSB alpha, horizon). "
        "Delete that folder to force a recompute.",
    ]
    rt = routing_tbl.set_index("sb_class")["chosen_model"].to_dict()
    obs = [
        f"Routing picked {rt} on the validation origin, so 'routed' equals 'lgbm' on the backtest. A single 12-week "
        "validation window decides the routing, so it is sensitive to noise; the 300-series quick run had chosen tsb for smooth.",
        f"Overall MASE (mean over series): lgbm {ov.loc['lgbm','MASE']:.3f}, tsb {ov.loc['tsb','MASE']:.3f}, "
        f"ets {ov.loc['ets','MASE']:.3f}, seasonal_naive {ov.loc['seasonal_naive','MASE']:.3f}, croston {ov.loc['croston','MASE']:.3f}. "
        "LightGBM has the lowest MASE and pinball in every sb_class on this run.",
        f"Coverage of the P10-P90 band: overall lgbm {ov.loc['lgbm','coverage_80']:.3f} (target 0.80). By class, lgbm is "
        f"{bc.loc[('lgbm','erratic'),'coverage_80']:.3f} for erratic and {bc.loc[('lgbm','smooth'),'coverage_80']:.3f} for smooth "
        f"(under-covered), and {bc.loc[('lgbm','intermittent'),'coverage_80']:.3f} for intermittent and "
        f"{bc.loc[('lgbm','lumpy'),'coverage_80']:.3f} for lumpy (over-covered).",
        f"Bias (mean P50 minus actual, over mean actual): lgbm {ov.loc['lgbm','bias']:.3f} overall, "
        f"{bc.loc[('lgbm','intermittent'),'bias']:.3f} intermittent, {bc.loc[('lgbm','lumpy'),'bias']:.3f} lumpy. "
        "LightGBM under-forecasts on the intermittent and lumpy classes; the point forecast for those is biased low, "
        "which matters for the Stage 4 safety stock.",
        f"Lumpy MASE means are dominated by a few series with a very small scale: croston lumpy mean MASE "
        f"{bc.loc[('croston','lumpy'),'MASE']:.2f} vs median {bc.loc[('croston','lumpy'),'MASE_median']:.2f}. Prefer MASE_median "
        "when comparing lumpy series.",
        "Pinball is in units of qty and weighted by volume, so high-volume series dominate it.",
        "Forecasts exist only for series with history before each origin. Series first sold inside the backtest window "
        "have no forecast at earlier origins, so their demand is outside the scored set. This is not quantified in this run.",
        "Timing: seconds_total is NaN for origins loaded from a cache written before total timing was stored. "
        "Per-model columns are from the original computation.",
    ]
    return {"choices": choices, "observations": obs}


if __name__ == "__main__":
    main()
