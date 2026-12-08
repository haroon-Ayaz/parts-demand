#!/usr/bin/env python3
"""Render README.md from README.template.md, filling every number from results/.

Placeholders in the template:
  {{name}}          one formatted value
  {{table:name}}    a markdown table built from a results file
  {{text:name}}     generated sentences; each line carries its own fig marker

An optional block is kept only when its results file exists:
  <!-- optional:name -->
  ...
  <!-- /optional -->

Without --allow-missing, a placeholder with no value (or a missing results file) fails the render,
and the names are listed. With --allow-missing they render as TBD, for drafts. An unknown
placeholder name always fails, because it is a typo in the template.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import labels
from scripts import check_figures
from src import config

TEMPLATE = ROOT / "README.template.md"
OUTPUT = ROOT / "README.md"
TBD = "TBD"
EXAMPLES = 3

PLACEHOLDER_RE = re.compile(r"\{\{\s*([\w:]+)\s*\}\}")
OPTIONAL_RE = re.compile(r"<!-- optional:(\w+) -->\n(.*?)<!-- /optional -->\n?", re.DOTALL)

# Results files, relative to results/.
FC_BY_CLASS = "forecast_metrics_by_class.csv"
FC_OVERALL = "forecast_metrics_overall.csv"
HEADLINE = "backtest_headline.json"
CLEAN_SCORES = "cleaning_scores.csv"
CLEAN_EXTRA = "cleaning_scores_extra.csv"
CLASS_SUMMARY = "class_summary.csv"
CLASS_TRUTH = "class_vs_truth.csv"
REC_SUMMARY = "recommendations_summary.csv"
REC_TOP = "recommendations_live_top50.csv"
RUN_TIMES = "run_times.json"

MODEL_ORDER = [
    ("seasonal_naive", "Seasonal naive"),
    ("ets", "AutoETS"),
    ("croston", "Croston"),
    ("tsb", "TSB"),
    ("lgbm", "LightGBM"),
    ("routed", "Routed (chosen per class)"),
]
STATISTICAL = ["seasonal_naive", "ets", "croston", "tsb"]
CLASS_ORDER = ["smooth", "erratic", "intermittent", "lumpy"]


class Missing(Exception):
    """A value or row that a placeholder needs is not in its results file."""


@dataclass(frozen=True)
class Problem:
    name: str
    reason: str
    file: str = ""
    fatal: bool = False


# ---- formatting ---------------------------------------------------------------------------
# Every formatter works on Decimal(repr(x)), the same way check_figures.py reads a value, so a
# rendered number always passes the figure check.

def _dec(x) -> Decimal:
    if x is None:
        raise Missing("value is empty")
    f = float(x)
    if math.isnan(f) or math.isinf(f):
        raise Missing("value is empty")
    return Decimal(repr(f))


def _q(d: Decimal, places: int) -> Decimal:
    return d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def fmt_int(x) -> str:
    return f"{_q(_dec(x), 0):,}"


def fmt_dec(x, places: int) -> str:
    return f"{_q(_dec(x), places):,.{places}f}"


def fmt_pct(fraction, places: int = 1) -> str:
    """A fraction (0.857) shown as a percentage (85.7%)."""
    return f"{_q(_dec(fraction) * 100, places):,.{places}f}%"


def fmt_points(percent, places: int = 1) -> str:
    """A value already in percent (53.6) shown with a percent sign."""
    return f"{_q(_dec(percent), places):,.{places}f}%"


def fmt_signed_pct(fraction, places: int = 1) -> str:
    q = _q(_dec(fraction) * 100, places)
    sign = "+" if q > 0 else ""
    return f"{sign}{q:,.{places}f}%"


def fmt_money(x) -> str:
    return "£" + fmt_int(x)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _join_and(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _mark(file: str) -> str:
    return f"<!-- fig: results/{file} -->"


# ---- results access -----------------------------------------------------------------------

class Source:
    """Reads results files once each. Missing files are checked before a producer runs."""

    def __init__(self, results: Path):
        self.results = results
        self._csv: dict[str, pd.DataFrame] = {}

    def csv(self, file: str) -> pd.DataFrame:
        if file not in self._csv:
            self._csv[file] = pd.read_csv(self.results / file)
        return self._csv[file]

    def json(self, file: str) -> dict:
        return json.loads((self.results / file).read_text(encoding="utf-8"))


def _pick(df: pd.DataFrame, **conds) -> pd.Series:
    sel = df
    for col, val in conds.items():
        sel = sel[sel[col] == val]
    if sel.empty:
        raise Missing(f"no row where {conds}")
    return sel.iloc[0]


def _extra(s: Source, metric: str):
    return _pick(s.csv(CLEAN_EXTRA), metric=metric)["value"]


# ---- table and text builders --------------------------------------------------------------

def forecast_table(df: pd.DataFrame) -> str:
    """Model x class table of backtest metrics, in the order of MODEL_ORDER and CLASS_ORDER."""
    rows = []
    for key, label in MODEL_ORDER:
        for cls in CLASS_ORDER:
            sel = df[(df["model"] == key) & (df["sb_class"] == cls)]
            if sel.empty:
                continue
            r = sel.iloc[0]
            rows.append([
                label,
                cls,
                _or_na(fmt_dec, r["MASE"], 2),
                _or_na(fmt_dec, r["pinball"], 3),
                _or_na(fmt_pct, r["coverage_80"], 1),
                _or_na(fmt_signed_pct, r["bias"], 1),
            ])
    return md_table(["Model", "Class", "MASE", "Pinball loss", "80% coverage", "Bias"], rows)


def _or_na(fn, value, *args) -> str:
    try:
        return fn(value, *args)
    except Missing:
        return "n/a"


def cleaning_fault_table(df: pd.DataFrame) -> str:
    rows = []
    # The dashboard labels are shared, but the README spells out small numbers, so that every
    # digit in the README is a number from a results file.
    fault_names = {**labels.FAULT_LABELS, "uom_box": "Quantities in boxes of ten"}
    for key, label in fault_names.items():
        r = _pick(df, fault_type=key)
        rows.append([
            label,
            fmt_int(r["n_truth"]),
            fmt_int(r["true_positives"]),
            fmt_pct(r["precision"], 1),
            fmt_pct(r["recall"], 1),
        ])
    return md_table(["Fault in the export", "Seeded", "Caught", "Precision", "Recall"], rows)


def class_share_table(df: pd.DataFrame) -> str:
    """One row per (ABC band, demand class), exactly as the file has them, so every figure
    in the table is a value in the file (no sums, which would be unverifiable)."""
    rows = []
    for abc in ["A", "B", "C"]:
        for cls in CLASS_ORDER:
            r = _pick(df, abc=abc, sb_class=cls)
            rows.append([
                abc,
                f"{cls} ({labels.CLASS_LABELS[cls]})",
                fmt_int(r["n_series"]),
                fmt_pct(r["revenue_share"], 1),
            ])
    return md_table(["Revenue band", "Demand class", "Series", "Share of revenue"], rows)


def class_truth_table(df: pd.DataFrame) -> str:
    cols = ["erratic", "intermittent", "lumpy", "smooth", "All"]
    rows = [[str(r["true_profile"]), *[fmt_int(r[c]) for c in cols]] for _, r in df.iterrows()]
    return md_table(["True profile", *[c if c == "All" else c.capitalize() for c in cols]], rows)


def _ml_lost_text(s: Source) -> str:
    df = s.csv(FC_BY_CLASS)
    names = dict(MODEL_ORDER)
    lost = []
    for cls in CLASS_ORDER:
        sub = df[df["sb_class"] == cls]
        lgbm = sub[sub["model"] == "lgbm"]
        stat = sub[sub["model"].isin(STATISTICAL)].dropna(subset=["MASE"])
        if lgbm.empty or stat.empty:
            continue
        best = stat.loc[stat["MASE"].idxmin()]
        lgbm_mase = float(lgbm.iloc[0]["MASE"])
        if lgbm_mase > float(best["MASE"]):
            lost.append(
                f"{cls} (LightGBM {fmt_dec(lgbm_mase, 2)} against "
                f"{names[best['model']]} {fmt_dec(best['MASE'], 2)})"
            )
    if lost:
        head = f"LightGBM's MASE was worse than the best statistical model in {_join_and(lost)}."
    else:
        head = "On MASE, LightGBM matched or beat the best statistical model in every class."
    worse_bias = []
    for cls in CLASS_ORDER:
        sub = df[df["sb_class"] == cls]
        lgbm = sub[sub["model"] == "lgbm"]
        stat = sub[sub["model"].isin(STATISTICAL)].dropna(subset=["bias"])
        if lgbm.empty or stat.empty:
            continue
        lb = float(lgbm.iloc[0]["bias"])
        if abs(lb) > stat["bias"].abs().min():
            worse_bias.append(f"{cls} ({fmt_pct(lb, 1)})")
    if worse_bias:
        head += (
            " Where it lost is bias: its P50 sat further from the actual total than the "
            f"least-biased statistical model in {_join_and(worse_bias)}. For sparse demand the "
            "median is near zero, so the reorder policy works from a weighted mean of P10, P50 "
            "and P90 rather than from the P50 alone."
        )
    tail = ("Routing was fixed on the validation window before the test period, so these scores "
            "show what happened, not what the routing rule would have chosen with hindsight.")
    return f"{head} {tail} {_mark(FC_BY_CLASS)}"


def _equal_stock_text(s: Source) -> str:
    j = s.json(HEADLINE)
    at_value = fmt_pct(j["equal_stock_naive_fill_rate_at_model_value"], 1)
    model_fill = fmt_pct(j["fill_rate_model"], 1)
    stockouts = fmt_int(j["equal_stock_naive_stockout_days_at_model_value"])
    need = float(j["equal_stock_naive_value_change_pct"])
    need_txt = (f"about {fmt_points(abs(need))} more" if need >= 0
                else f"about {fmt_points(abs(need))} less")
    if float(j["fill_rate_model"]) >= float(j["equal_stock_naive_fill_rate_at_model_value"]):
        verdict = ("At equal stock the forecast-driven policy still has the higher fill rate, so the "
                   "gain is not only the extra stock.")
    else:
        verdict = ("At equal stock the fixed rule has the higher fill rate, so the headline gain comes "
                   "from holding more stock.")
    sentences = (
        (
            "The fairer test gives the fixed rule the same average stock value as the forecast-driven "
            f"policy. At that value it reaches a fill rate of {at_value}, against {model_fill} for "
            f"the forecast-driven policy, with {stockouts} stock-out days."
        ),
        (f"To match the forecast-driven fill rate, it would need {need_txt} average stock value than "
         "the forecast-driven policy."),
        verdict,
    )
    return " ".join(sentences) + " " + _mark(HEADLINE)


def _row_numbers(row: pd.Series) -> list[float]:
    """Finite numeric cells of one row (text cells such as the SKU are skipped)."""
    out = []
    for v in row.to_list():
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            out.append(x)
    return out


def _unverifiable_numbers(text: str, values: list[float]) -> list[str]:
    """Tokens in `text` that no value in `values` rounds to (same rule as the figure check)."""
    bad = []
    for m in check_figures.NUMBER_RE.finditer(text):
        token = m.group(0)
        value, decimals, is_pct = check_figures.parse_token(token)
        if not any(check_figures.rounds_to(x, value, decimals, is_pct) for x in values):
            bad.append(token)
    return bad


def _reason_examples(s: Source) -> str:
    """Quote live reasons whose every number is a cell of the same row.

    recommend.py writes each number in `reason` as its own column, rounded as printed, so the
    check is per row: a number that only matches some other row's cell is rejected.
    """
    df = s.csv(REC_TOP)
    chosen, rejected = [], []
    for _, row in df.iterrows():
        reason = row.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            continue
        bad = _unverifiable_numbers(reason, _row_numbers(row))
        if bad:
            rejected.extend(bad)
            continue
        chosen.append(f"> **{row['sku']}, {row['site']}:** {reason} {_mark(REC_TOP)}")
        if len(chosen) == EXAMPLES:
            break
    if not chosen:
        raise Missing("no live reason has only numbers that appear in the file; "
                      f"unverified: {', '.join(sorted(set(rejected))[:6])}")
    return "\n\n".join(chosen)


# ---- registry -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Spec:
    name: str
    file: str
    make: Callable[[Source], str]


REGISTRY: dict[str, Spec] = {}


def _add(name: str, file: str, make: Callable[[Source], str]) -> None:
    REGISTRY[name] = Spec(name, file, make)


def _json(name: str, key: str, fmt: Callable[..., str], *args, file: str = HEADLINE) -> None:
    _add(name, file, lambda s: fmt(s.json(file)[key], *args))


def _json_points_abs(name: str, key: str, file: str = HEADLINE) -> None:
    _add(name, file, lambda s: fmt_points(abs(float(s.json(file)[key]))))


def _json_word(name: str, key: str, pos: str, neg: str, file: str = HEADLINE) -> None:
    _add(name, file, lambda s: pos if float(s.json(file)[key]) >= 0 else neg)


# Backtest headline, read from results/backtest_headline.json.
_json("stockout_days_model", "stockout_days_model", fmt_int)
_json("stockout_days_naive", "stockout_days_naive", fmt_int)
_json("fill_rate_model", "fill_rate_model", fmt_pct)
_json("fill_rate_naive", "fill_rate_naive", fmt_pct)
_json("avg_stock_value_model", "avg_stock_value_model", fmt_money)
_json("avg_stock_value_naive", "avg_stock_value_naive", fmt_money)
_json_points_abs("stockout_reduction_pct", "stockout_reduction_pct")
_json_word("stockout_change_word", "stockout_reduction_pct", "fewer", "more")
_json_points_abs("stock_value_change_pct", "stock_value_change_pct")
_json_word("stock_value_change_word", "stock_value_change_pct", "more", "less")
_json("n_series", "n_series", fmt_int)
_json("stockout_days_model_after_warmup", "stockout_days_model_after_warmup", fmt_int)
_json("stockout_days_naive_after_warmup", "stockout_days_naive_after_warmup", fmt_int)
_json_points_abs("stockout_reduction_pct_after_warmup", "stockout_reduction_pct_after_warmup")
_json_word("stockout_change_word_after_warmup", "stockout_reduction_pct_after_warmup",
           "fewer", "more")
_json("fill_rate_model_after_warmup", "fill_rate_model_after_warmup", fmt_pct)
_json("fill_rate_naive_after_warmup", "fill_rate_naive_after_warmup", fmt_pct)
_json("warmup_share_model", "warmup_stockout_share_model", fmt_pct, 0)
_json("warmup_share_naive", "warmup_stockout_share_naive", fmt_pct, 0)
_json("equal_stock_naive_fill_rate_at_model_value",
      "equal_stock_naive_fill_rate_at_model_value", fmt_pct)
_json("equal_stock_naive_stockout_days_at_model_value",
      "equal_stock_naive_stockout_days_at_model_value", fmt_int)
_json("fallback_reviews_model", "fallback_reviews_model", fmt_int)
_json("service_level_pct", "service_level_default", fmt_pct, 0)
_add("text:equal_stock", HEADLINE, _equal_stock_text)

# Cleaning.
_add("lt_mae_days", CLEAN_EXTRA, lambda s: fmt_dec(_extra(s, "lead_time_mae_imputed_days"), 2))
_add("lt_n_imputed", CLEAN_EXTRA, lambda s: fmt_int(_extra(s, "lead_time_n_imputed")))
_add("dup_pairs_truth", CLEAN_EXTRA, lambda s: fmt_int(_extra(s, "dup_pairs_truth")))
_add("dup_pairs_found", CLEAN_EXTRA, lambda s: fmt_int(_extra(s, "dup_pairs_found")))
_add("dup_pair_precision", CLEAN_EXTRA, lambda s: fmt_pct(_extra(s, "dup_pair_precision"), 1))
_add("dup_pair_recall", CLEAN_EXTRA, lambda s: fmt_pct(_extra(s, "dup_pair_recall"), 1))
_add("lead_time_recall", CLEAN_SCORES,
     lambda s: fmt_pct(_pick(s.csv(CLEAN_SCORES), fault_type="missing_lead_time")["recall"], 1))
_add("table:cleaning_faults", CLEAN_SCORES, lambda s: cleaning_fault_table(s.csv(CLEAN_SCORES)))

# Classes.
_add("table:class_summary", CLASS_SUMMARY, lambda s: class_share_table(s.csv(CLASS_SUMMARY)))
_add("table:class_vs_truth", CLASS_TRUTH, lambda s: class_truth_table(s.csv(CLASS_TRUTH)))

# Forecasting.
_add("table:forecast_by_class", FC_BY_CLASS, lambda s: forecast_table(s.csv(FC_BY_CLASS)))
_add("text:ml_lost", FC_BY_CLASS, _ml_lost_text)
_add("overall_mase_routed", FC_OVERALL,
     lambda s: fmt_dec(_pick(s.csv(FC_OVERALL), model="routed")["MASE"], 2))
_add("overall_mase_seasonal_naive", FC_OVERALL,
     lambda s: fmt_dec(_pick(s.csv(FC_OVERALL), model="seasonal_naive")["MASE"], 2))
_add("overall_coverage_routed", FC_OVERALL,
     lambda s: fmt_pct(_pick(s.csv(FC_OVERALL), model="routed")["coverage_80"], 1))

# Recommendations.
_add("rec_order_now_count", REC_SUMMARY,
     lambda s: fmt_int(_pick(s.csv(REC_SUMMARY), site="ALL", urgency="order now")["n_orders"]))
_add("rec_order_now_value", REC_SUMMARY,
     lambda s: fmt_money(_pick(s.csv(REC_SUMMARY), site="ALL", urgency="order now")["order_value"]))
_add("rec_order_week_count", REC_SUMMARY,
     lambda s: fmt_int(_pick(s.csv(REC_SUMMARY), site="ALL",
                             urgency="order this week")["n_orders"]))
_add("rec_order_week_value", REC_SUMMARY,
     lambda s: fmt_money(_pick(s.csv(REC_SUMMARY), site="ALL",
                               urgency="order this week")["order_value"]))
_add("text:reason_examples", REC_TOP, _reason_examples)

# Optional: present only once the pipeline has written run timings.
_add("pipeline_runtime_seconds", RUN_TIMES,
     lambda s: fmt_int(s.json(RUN_TIMES)["total_seconds"]))


# ---- rendering ----------------------------------------------------------------------------

def render(template: str, results: Path, allow_missing: bool) -> tuple[str, list[Problem]]:
    """Return (rendered text, problems). Missing values are rendered as TBD either way;
    the caller decides whether to write the file, based on the problems."""
    src = Source(results)
    problems: list[Problem] = []
    cache: dict[str, str | None] = {}

    def value_of(name: str) -> str | None:
        if name in cache:
            return cache[name]
        spec = REGISTRY.get(name)
        if spec is None:
            problems.append(Problem(name, "no producer for this placeholder (typo?)", fatal=True))
            cache[name] = None
            return None
        result = None
        if not (results / spec.file).is_file():
            problems.append(Problem(name, f"results/{spec.file} not found", spec.file))
        else:
            try:
                result = spec.make(src)
            except Missing as exc:
                problems.append(Problem(name, str(exc), spec.file))
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                problems.append(Problem(name, f"{type(exc).__name__}: {exc}", spec.file))
        cache[name] = result
        return result

    def keep_optional(m: re.Match) -> str:
        name, body = m.group(1), m.group(2)
        spec = REGISTRY.get(name)
        if spec is None:
            problems.append(Problem(name, "no producer for this optional block", fatal=True))
            return body
        return body if (results / spec.file).is_file() else ""

    def substitute(m: re.Match) -> str:
        value = value_of(m.group(1))
        return TBD if value is None else value

    text = OPTIONAL_RE.sub(keep_optional, template)
    text = PLACEHOLDER_RE.sub(substitute, text)
    return text, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--allow-missing", action="store_true",
                        help="render TBD for values that are not available yet (drafts only)")
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--results", type=Path, default=config.RESULTS)
    args = parser.parse_args(argv)

    if not args.template.is_file():
        print(f"error: template not found: {args.template}", file=sys.stderr)
        return 1
    text, problems = render(args.template.read_text(encoding="utf-8"), args.results,
                            args.allow_missing)

    fatal = [p for p in problems if p.fatal]
    missing = [p for p in problems if not p.fatal]
    if fatal:
        for p in fatal:
            print(f"error: placeholder '{p.name}': {p.reason}", file=sys.stderr)
        return 1
    if missing:
        files = sorted({p.file for p in missing if p.file})
        for p in missing:
            print(f"  {p.name}: {p.reason}", file=sys.stderr)
        if files:
            print("missing results files: " + ", ".join(files), file=sys.stderr)
        names = ", ".join(p.name for p in missing)
        if not args.allow_missing:
            print(f"error: {len(missing)} placeholder(s) have no value: {names}\n"
                  "Run the pipeline, or pass --allow-missing for a draft. README.md not written.",
                  file=sys.stderr)
            return 1
        print(f"draft: {len(missing)} placeholder(s) rendered as {TBD}: {names}")

    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
