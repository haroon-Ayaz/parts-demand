# parts-demand: build plan and interface contracts

Messy ERP export in, trusted reorder recommendations out. This file is the contract between
pipeline stages. **Any agent working on a stage must read this file and `src/config.py` first,
and must not change another stage's output schema without updating this file.**

## Ground rules (apply to every stage)

- Python 3.11 in the local venv: run everything with `.venv/bin/python` / `.venv/bin/pytest`.
  Do not install packages globally. New deps go in `pyproject.toml`, then
  `uv pip install --python .venv/bin/python -e ".[dev]"`.
- pandas is **3.x** (copy-on-write, default string dtype). Never chain-assign; use `.loc` / `assign`.
- All randomness flows from `config.SEED` via `numpy.random.default_rng`. Same seed means same bytes out.
- Constants (dates, paths, sites, service level) come from `src/config.py`. Never hard-code them.
- Each stage runs on its own: `.venv/bin/python -m src.<module>` reads the previous stage's
  artefact and writes its own. No stage calls another stage's main function.
- **Strict time split.** Anything fitted, classified or tuned for backtest/evaluation uses only
  data with `week_start < TEST_START` (or `< origin` for rolling origins). Live recommendations
  use all data. A test must prove this.
- Numbers in README/results are produced by code and written to `results/`. Never type a metric by hand.
- Logging: use `logging`, not print, in library code. CLI entrypoints print a short summary.

## Stage 0: synthetic ERP (`data/generate.py`)

Run: `.venv/bin/python -m data.generate`. It must be deterministic and finish in under 3 minutes.

Each SKU gets a latent **demand profile** (stored in ground truth):
`seasonal_ag` (spring Mar–May and harvest Aug–Oct peaks), `smooth_industrial`,
`intermittent_slow` (most weeks zero), `lumpy_oem` (rare large bulk orders from OEM customers),
with lifecycle `active` / `discontinued` (demand stops mid-period, ~3%) / `new` (starts mid-period, ~5%).
Aim for about 35% intermittent, 20% lumpy, 25% smooth and 20% seasonal so every Syntetos-Boylan class
is well populated. Site shares differ per SKU (IE-EAST smaller). Categories are agricultural and
industrial components (e.g. bearings, belts, hydraulic hoses, filters, PTO shafts, tines, seals,
fasteners, electrical, hydraulics).

A historical "legacy buyer" simulation (a crude gut-feel rule) drives stock and purchase orders so
that `stock_snapshots` and `purchase_orders` agree with sales. Lead times are per SKU (supplier based,
7–70 days) with noise. Some receipts are late or partial.

### Raw outputs (`data/raw/`, CSV, as a legacy ERP would dump them)

| file | columns |
|---|---|
| `sales_order_lines.csv` | `line_id` (unique export row id), `order_id`, `line_no`, `date`, `customer_id`, `sku`, `qty`, `uom` (`EA` or `BOX10`, plus dirty variants like `ea`, `Each`), `unit_price` (per *each*), `site` |
| `item_master.csv` | `sku`, `description`, `category`, `uom`, `supplier_id`, `lead_time_days` (some blank), `unit_cost` |
| `stock_snapshots.csv` | `date` (weekly, Mondays), `sku`, `site`, `on_hand` |
| `purchase_orders.csv` | `po_id`, `sku`, `site`, `supplier_id`, `order_date`, `receipt_date` (blank if open), `qty_ordered`, `qty_received` (partial deliveries are 2+ rows with the same `po_id`) |
| `customers.csv` | `customer_id`, `customer_type` (`dealer`, `farm`, `oem`, `contractor`), `home_site` |

### Seeded faults (all recorded in ground truth)

| table | fault_type | how it looks |
|---|---|---|
| sales_order_lines | `duplicate_line` | a copy of a real line with a new `line_id` but the same order_id, line_no, sku, qty, date |
| sales_order_lines | `return_negative_qty` | a return booked as negative qty |
| sales_order_lines | `uom_box` | qty recorded in boxes of 10 (`uom`=`BOX10`) |
| sales_order_lines | `uom_dirty_label` | `ea` / `Each` / `EACH ` instead of `EA` |
| item_master | `duplicate_sku` | the same part under a second SKU with a reworded description; some sales go to the duplicate |
| item_master | `missing_lead_time` | blank `lead_time_days` |
| stock_snapshots | `snapshot_gap` | missing weekly snapshot rows |
| stock_snapshots | `negative_stock` | negative `on_hand` from a booking error |
| purchase_orders | `late_receipt` | receipt well after order_date + lead time (a real behaviour, flagged for scoring) |
| purchase_orders | `partial_delivery` | same `po_id` received over 2+ rows |

### Ground truth (`data/ground_truth/`)

- `faults.csv`: `table`, `fault_type`, `key` (line_id / sku / `sku|site|date` / po_id), `detail`
- `sku_truth.csv`: `sku`, `true_profile`, `lifecycle`, `true_lead_time_days`, `canonical_sku`
  (itself unless it is a duplicate), `profile_variant` (`base_plus_bulk` for ~40% of lumpy_oem
  SKUs, which also carry steady base demand so they classify as erratic; blank otherwise)
- `dup_sku_pairs.csv`: `canonical_sku`, `duplicate_sku`

## Stage 1: clean and validate (`src/clean/`)

Run: `.venv/bin/python -m src.clean`. Files: `schemas.py` (Pandera raw and clean schemas),
`rules.py` (one function per rule), `log.py` (cleaning-log writer), `__main__.py`, `score.py`.

Rules, each logging to the cleaning log:
1. Normalise UoM labels and convert `BOX10` to each (qty × 10, unit_price stays per each).
2. Deduplicate lines on (order_id, line_no, sku, qty, date), keeping the lowest `line_id`.
3. Separate returns (qty < 0) into `returns.parquet`; they are not demand.
4. Merge duplicate SKUs: RapidFuzz on normalised descriptions **within category**, plus a
   sales-overlap check (a duplicate's sales period sits inside or alongside the canonical's).
   Map duplicates to canonical in every table.
5. Impute missing lead times: median (receipt_date - order_date) from PO history for that SKU,
   then supplier median, then category median. Record the source of each.
6. Stock snapshots: flag negatives (clip to 0 and keep a flag), fill gaps by forward-fill and flag.
7. POs: collapse partial deliveries per po_id; flag late receipts.

### Clean outputs (`data/clean/`, parquet)

- `sales_lines.parquet`: line_id, order_id, date, customer_id, sku (canonical), qty (each, > 0), unit_price, site
- `returns.parquet`
- `item_master.parquet`: plus `lead_time_source` (`erp`, `po_sku`, `po_supplier`, `category`), `merged_skus`
- `stock_snapshots.parquet`: plus `was_negative`, `was_imputed`
- `purchase_orders.parquet`: one row per po_id, with `qty_received_total`, `is_partial`, `is_late`, `actual_lead_days`
- `demand_weekly.parquet`: `sku`, `site`, `week_start`, `qty`. A complete weekly grid with zeros,
  from each series' first sale to END_DATE. This is the forecasting input.
- `data/clean/cleaning_log.csv`: `step`, `rule`, `table`, `rows_affected`, `rows_before`, `rows_after`, `example_keys`, `note`

Scoring (`src/clean/score.py`) writes `results/cleaning_scores.csv`: per fault_type precision and
recall against `faults.csv`, plus lead-time imputation MAE vs `true_lead_time_days`.

## Stage 2: classify (`src/classify.py`)

Run: `.venv/bin/python -m src.classify`. Writes `artefacts/classes_backtest.parquet` (computed on
`week_start < TEST_START` only) and `artefacts/classes_live.parquet` (all data).
Columns: `sku`, `site`, `abc` (SKU level, by revenue: A=80%, B=next 15%, C=rest),
`xyz` (CV of weekly demand: X<0.5, Y<1.0, Z otherwise), `adi`, `cv2`,
`sb_class` (`smooth`/`erratic`/`intermittent`/`lumpy`, cut-offs ADI 1.32, CV² 0.49, computed on
non-zero demand sizes), `n_nonzero_weeks`, `mean_weekly_qty`, `revenue`, `is_new` (fewer than 26 weeks of history).
Also writes `results/class_summary.csv` and `results/class_vs_truth.csv` (confusion vs true profile).

## Stage 3: forecast (`src/forecast/`)

Run: `.venv/bin/python -m src.forecast`. Weekly series per (sku, site). Horizon 12, quantiles P10/P50/P90.

- `baselines.py`: seasonal naive (52 weeks, falling back to naive mean when history < 52 weeks) and
  AutoETS (statsforecast). Try `season_length=52`; if one origin takes over ~10 minutes, use
  non-seasonal and record that choice in results.
- `intermittent.py`: CrostonClassic and TSB (statsforecast).
- `lgbm.py`: global LightGBM, one model per quantile (objective `quantile`), **direct multi-horizon**
  (one row per (series, origin, h), with features computed only from data before the origin):
  lags, rolling means and zero fractions, week of year, month, category, site, abc, sb_class, h.
- Quantiles for models without native intervals: use ConformalIntervals or an empirical/negative
  binomial approach. Clip at 0 and sort so that P10 ≤ P50 ≤ P90.
- **Routing:** choose the forecaster per `sb_class` by mean pinball loss on the validation window
  (origin = VALID_START, train < VALID_START). The default when tied or missing:
  smooth/erratic → LightGBM, intermittent → TSB, lumpy → TSB. Save to `results/routing.csv`.
- Outputs:
  - `artefacts/forecasts_backtest.parquet`: `sku`, `site`, `origin`, `week_start`, `h`, `model`, `p10`, `p50`, `p90`
    for **every model** at every origin in `BACKTEST_ORIGINS` (training data `< origin`).
  - `artefacts/forecasts_live.parquet`: routed model only, origin `LIVE_ORIGIN`, trained on all data.
  - `results/forecast_metrics_by_class.csv`: model × sb_class × MASE, mean pinball, P10–P90 coverage, bias.
  - `results/forecast_metrics_overall.csv`.
- Log each model's run (params and metrics) to MLflow at `file:./mlruns`, experiment `parts-demand`.

## Stage 4: recommend (`src/recommend.py`)

For each (sku, site) at an as-of date, with lead time L (weeks, from the cleaned item master) and review R=1:
- Weekly demand distribution from the forecast: mean_week = 0.3·P10 + 0.4·P50 + 0.3·P90
  (Swanson's rule; equals P50 for symmetric forecasts, but does not understate the mean of right-skewed
  intermittent demand, where a quantile model's P50 sits well below the mean), σ_week = (P90 − P10) / 2.563.
- Lead-time demand over L+R weeks: μ = Σ mean_week over the first ceil(L+R) weeks, σ = sqrt(Σ σ_week²).
- `rop = max(0, μ + z(SERVICE_LEVEL)·σ)`; `order_up_to = rop + CYCLE_STOCK_WEEKS × average mean_week`.
- Inventory position IP = on_hand + on_order. If IP ≤ rop then `order_qty = ceil(order_up_to − IP)`, else 0.
- `reason`: one or two plain-English sentences built from the facts, e.g. *"Order 40. Expected
  demand over the next 5 weeks (lead time 4 weeks + 1 review) is 31, up 18% on the same period last
  year. You hold 12 with 0 on order, about 1.6 weeks of cover. Ordering now keeps the risk of
  running out under 5%."* Plus structured fields: `trend_pct`, `weeks_of_cover`, `lead_time_weeks`, `forecast_model`.
- **Every number in `reason` is a column of the same row**, already rounded as printed (half-up, the
  figure checker's rule, via `round_half_up`), so the README figure check can verify it exactly.
  Reason columns (`REASON_COLUMNS` in `src/recommend.py`): `cover_weeks` (lead time + review, whole
  weeks), `review_weeks` (1), `stockout_risk_pct` (100 × (1 − service level)), `trend_abs_pct`
  (|`trend_pct`| to a whole percent; "up"/"down" carries the sign), `trend_window_weeks` (12, the
  trailing base when there is no last-year sale), `zero_weeks` (weeks since last sale),
  `history_weeks` (weeks from first sale to end of data), `naive_reorder_weeks` (4, the naive rule's
  reorder level). Existing columns are unchanged.
- Output columns (`artefacts/recommendations_live.parquet`, sorted by `priority_score`; the top-50 CSV
  has the same columns): `sku, site, as_of, description, category, abc, sb_class, forecast_model,
  stock_date, on_hand, on_order, lead_time_weeks, service_level, mu_lt, rop, order_up_to, order_qty,
  unit_cost, order_value, weeks_of_cover, cover_weeks, review_weeks, stockout_risk_pct,
  naive_reorder_weeks, trend_pct, trend_abs_pct, trend_basis, trend_window_weeks, urgency, priority_score, review_flag,
  zero_weeks, history_weeks, typical_gap_weeks, reason` (`LIVE_COLUMNS` in code).
- The function `reorder_policy(p10, p50, p90, lead_time_weeks, on_hand, on_order, service_level)` is
  pure and tested against a hand-worked SKU.
- Outputs `artefacts/recommendations_live.parquet` (as of LIVE_ORIGIN) and
  `results/recommendations_live_top50.csv`.

## Stage 5: backtest (`src/backtest.py`)

A daily inventory replay over the test period (TEST_START to END_DATE), per (sku, site), using
**cleaned actual daily demand**. Vectorise across series with numpy and loop over days.
- Starting on_hand = cleaned stock snapshot at TEST_START (same for both policies); no open POs.
- Review every Monday. Orders arrive after the cleaned lead time (deterministic, same for both policies).
- Lost sales: unmet demand is lost and counted.
- **Model policy:** the stage 4 policy using the latest backtest forecast origin ≤ review date
  (routed model, shifting h so week 1 = the review week).
- **Naive policy:** reorder when IP < `NAIVE_REORDER_WEEKS` × trailing `NAIVE_LOOKBACK_WEEKS` average
  weekly demand; order up to that level + CYCLE_STOCK_WEEKS × the same average.
- Metrics per policy, overall and by sb_class and abc: stock-out days (series-days with unmet
  demand > 0), fill rate (fulfilled / demanded qty), average stock value (on_hand × unit_cost, mean
  over days, summed across series), orders placed.
- Outputs `results/backtest_summary.csv`, `results/backtest_by_class.csv`, `results/backtest_headline.json`
  (`stockout_days_model`, `stockout_days_naive`, `stockout_reduction_pct`, `fill_rate_*`,
  `avg_stock_value_*`, `stock_value_change_pct`), and figures `results/fig_backtest_*.png`.

## Stage 6: dashboard (`app/dashboard.py`, Streamlit with DuckDB over the parquet artefacts)

Pages:
1. **Buyer view:** what to order this week, filter by site/category/class, sort by urgency,
   each row with its reason; drill into a SKU to see history, forecast band, stock and the maths.
2. **Data quality:** the cleaning log, fault scores and before/after counts.
3. **Forecast view:** the P10–P90 band against actuals for any SKU-site and backtest origin, and
   metrics by class.
4. **Backtest:** the headline numbers, model policy vs naive, by class.

Run: `.venv/bin/streamlit run app/dashboard.py`.

## Stage 7: packaging

`Makefile` (`make data clean classify forecast recommend backtest test app all`), `dvc.yaml` stages
mirroring it, `Dockerfile` (python:3.11-slim plus libgomp1 for LightGBM, runs the dashboard),
README per the brief, and `scripts/check_figures.py` that verifies every number in the README
appears in a `results/` file.

## Tests (`tests/`)

Schema checks; one test per cleaning rule against its seeded fault; quantile ordering
P10 ≤ P50 ≤ P90 and non-negativity; no leakage across the time split (training max date < origin;
classes_backtest uses no test data); reorder maths on a hand-worked SKU; generator determinism (same seed, same hash).
Tests must run in under ~2 minutes. Use small fixtures or a small generator config (for example
`generate(n_skus=60, ...)`) rather than the full data.
