# parts-demand

Messy ERP export in, trusted reorder recommendations out.

## The problem

A parts distributor sells agricultural and industrial components (bearings, belts, hydraulic hoses, filters, seals, fasteners and similar) from sites in the UK and Ireland. Its ERP system holds years of order history, but that history cannot be forecast from as it stands:

- **Duplicate sales lines** count the same demand twice.
- **Returns are booked as negative sales**, so they look like demand that never happened.
- **Quantities are mixed.** Some are in boxes of ten and some in single units, under several unit labels.
- **The same part sits under two SKUs**, with reworded descriptions.
- **Lead times are missing** for some items.
- **Stock records have gaps**, and some show negative stock.

Buyers reorder largely by experience. This repository runs the whole job in miniature. It cleans the export, classifies and forecasts demand, turns each forecast into an order suggestion with a plain-English reason, and tests the policy against a replay of the most recent history. The data is synthetic, generated to look like such an export (see [Limitations](#limitations)).

## Headline

The headline comes from a backtest. The final twenty-six weeks of the data are held out: no fitted model and no tuned choice sees them. A daily inventory replay then runs two buying rules over that period, using the demand that actually happened:

- **Forecast-driven policy:** the reorder logic in this repository, using the forecast made at each weekly review.
- **Fixed rule:** reorder when stock plus orders falls below four weeks of average demand, and order up to that level plus four more weeks. The average is taken over the previous twelve weeks.

Both policies start from the same stock, and their deliveries arrive after the same lead times.

<!-- fig: results/backtest_headline.json -->
| Measure over the test period | Fixed rule | Forecast-driven policy |
|---|---|---|
| Stock-out days (series-days with unmet demand) | {{stockout_days_naive}} | {{stockout_days_model}} |
| Fill rate (units delivered over units demanded) | {{fill_rate_naive}} | {{fill_rate_model}} |
| Average stock value (on hand times unit cost, summed over series) | {{avg_stock_value_naive}} | {{avg_stock_value_model}} |

Across {{n_series}} part-site series, the forecast-driven policy had {{stockout_reduction_pct}} {{stockout_change_word}} stock-out days than the fixed rule, and its average stock value was {{stock_value_change_pct}} {{stock_value_change_word}}. <!-- fig: results/backtest_headline.json -->

### Reading the headline honestly

The headline is one replay, so three qualifications matter.

**Start-up.** The replay begins with the stock the ERP recorded on the first day and no open orders, so the first weeks partly measure start-up. Counting only days at least one lead time plus one week into the test period, the forecast-driven policy had {{stockout_days_model_after_warmup}} stock-out days against {{stockout_days_naive_after_warmup}} for the fixed rule ({{stockout_reduction_pct_after_warmup}} {{stockout_change_word_after_warmup}}), with fill rates of {{fill_rate_model_after_warmup}} and {{fill_rate_naive_after_warmup}}. About {{warmup_share_model}} of the forecast-driven policy's stock-out days fall inside that start-up period, against {{warmup_share_naive}} for the fixed rule. <!-- fig: results/backtest_headline.json -->

**Same stock.** {{text:equal_stock}}

![Fill rate against average stock value for the forecast-driven policy and the fixed rule](results/fig_backtest_frontier.png)

The figure plots fill rate against average stock value for both policies across the settings tested, so the two can be compared at similar stock levels.

## What the pipeline does

Four stages turn the export into recommendations. A fifth stage replays those recommendations against history, and a Streamlit dashboard presents the results.

```mermaid
flowchart LR
    raw[Raw ERP CSV dumps] --> clean[1. Clean and validate]
    clean --> classify[2. Classify demand]
    classify --> forecast[3. Forecast]
    forecast --> recommend[4. Recommend]
    recommend --> dashboard[Dashboard]
    clean --> backtest[5. Backtest replay]
    forecast --> backtest
    backtest --> dashboard
```

**1. Clean and validate** (`src/clean/`). Unit labels are normalised, box quantities are converted to single units, duplicate sales lines are removed, and returns are separated from demand. Duplicate SKUs are matched by description within each category, then confirmed on cost, lead time and a check that size tokens agree. Missing lead times are estimated from purchase history, and stock and purchase records are flagged where they are impossible or incomplete. Every rule writes to a cleaning log.

**2. Classify** (`src/classify.py`). Each series is placed in one of the four Syntetos–Boylan classes (smooth, erratic, intermittent or lumpy), according to how often demand occurs and how variable its size is. SKUs are also ranked A, B or C by revenue. The backtest uses classes computed from the training period only.

**3. Forecast** (`src/forecast/`). Five candidate models forecast each series: seasonal naive, AutoETS, Croston, TSB, and a LightGBM model trained across all series at once. Each forecast gives a P10, P50 and P90 for each of the next twelve weeks. A routing table, chosen on a validation window before the test period, picks one model for each demand class.

**4. Recommend** (`src/recommend.py`). Each forecast becomes an order-up-to level, with a safety buffer for the target service level. The position on hand plus on order is compared with that level, and any order is sized to bring the position back up. Each line gets a reason written from its own numbers.

**5. Backtest** (`src/backtest.py`) replays both buying rules day by day over the held-out test period, using the cleaned demand that actually occurred.

**Dashboard** (`app/dashboard.py`). A Streamlit app with four pages: the buyer view, data quality, forecasts against actuals, and the backtest.

Demand classes for every series, from the classifier's output, by revenue band:

<!-- fig: results/class_summary.csv -->
{{table:class_summary}}

The classes describe the shape of demand, not its season, so seasonal series are spread across classes. The classifier was checked against the generator's true demand profile, which the pipeline never sees:

<!-- fig: results/class_vs_truth.csv -->
{{table:class_vs_truth}}

For `intermittent_slow` and `smooth_industrial`, the most common class is the true one. Lumpy OEM profiles are the weak spot: most land in erratic or intermittent. Part of the reason is that the generator gives some of them steady base demand, which makes erratic a reasonable label for them.

## Data quality

The cleaner was scored against the faults the generator seeded into the export. A seeded fault counts as caught when the cleaner flagged or fixed the record it was seeded into. Precision is the share of flagged records that really were faulty.

<!-- fig: results/cleaning_scores.csv -->
{{table:cleaning_faults}}

- **Late deliveries** are defined as a first receipt more than the item's lead time plus a fourteen-day grace period after the order date. The generator makes them two to six weeks late, so the definition catches nearly all of them. <!-- fig: results/cleaning_scores.csv -->
- **Missing lead times.** Lead times were imputed for {{lt_n_imputed}} items, and the imputed values are on average {{lt_mae_days}} days from the true lead times. <!-- fig: results/cleaning_scores_extra.csv -->
- **Missing lead times, recall.** The recall of {{lead_time_recall}} is below one hundred per cent only because blank lead times on duplicate SKUs are dropped along with the duplicate, so they cannot be reached. <!-- fig: results/cleaning_scores.csv -->
- **Duplicate SKUs.** The matcher proposed {{dup_pairs_found}} pairs against {{dup_pairs_truth}} seeded, with precision {{dup_pair_precision}} and recall {{dup_pair_recall}}. <!-- fig: results/cleaning_scores_extra.csv -->

**How much this proves.** The duplicate-SKU matcher combines description similarity within a category with agreement on cost and lead time, and a hard check that size tokens agree, so parts of different sizes are not merged. The scores above show that these rules find the duplicates the generator planted. They do not show how well the matcher would do on a real ERP, where descriptions are messier and the seeded faults are only a stand-in for the real ones.

## Forecasting

Five candidate models are fitted to each weekly series:

- **Seasonal naive** repeats the same week of the previous year, falling back to the average when there is less than a year of history.
- **AutoETS** is exponential smoothing with the model chosen automatically (statsforecast).
- **Croston** and **TSB** are methods for intermittent demand. TSB also tracks how likely a sale is in any given week.
- **LightGBM** is one global model per quantile, trained on every series together. It predicts several weeks ahead directly, from lagged demand, rolling means, zero fractions and calendar and item features, all computed from data before the forecast origin.

The P10, P50 and P90 forecasts give a band that should contain eighty per cent of outcomes.

**Strict time split.** Each model is fitted only on weeks before its forecast origin. The backtest uses seven rolling origins, four weeks apart, across the test period. The routing table, which picks a model for each demand class, is chosen on a validation window of the twelve weeks before the test period, and only then scored on the test period.

MASE scales the mean absolute error by the in-sample error of a one-week naive forecast, so a value below one beats naive forecasting on that series. Pinball loss scores the three quantiles together, and lower is better. Coverage is the share of actual weeks that fall inside the P10 to P90 band. Bias is the mean forecast minus the mean actual, as a share of the mean actual, so a positive value means over-forecasting.

<!-- fig: results/forecast_metrics_by_class.csv -->
{{table:forecast_by_class}}

{{text:ml_lost}}

## Recommendations

For each part and site, the recommendation works from the three quantile forecasts for each week. In order:

- **Mean weekly demand** is a weighted average of P10, P50 and P90, with weights of thirty, forty and thirty per cent (Swanson's rule). A quantile model's P50 can sit well below the mean of skewed, intermittent demand, so the middle value alone would understate it.
- **Weekly spread** is the P10 to P90 range divided by the constant that maps that range to one standard deviation of a normal distribution.
- **Lead-time demand** is the sum of mean weekly demand over the lead time plus one review week. Its spread is the square root of the summed weekly variances.
- **Reorder level** is lead-time demand plus a safety buffer: the normal quantile for the target service level, which is {{service_level_pct}}, times the lead-time spread. <!-- fig: results/backtest_headline.json -->
- **Order-up-to level** is the reorder level plus four weeks of average demand.
- **Order** when stock on hand plus stock on order is at or below the reorder level. The quantity is the order-up-to level minus that position, rounded up.

The arithmetic is a normal approximation, and it treats weekly errors as independent. Both assumptions are discussed under [Limitations](#limitations).

On the live run, as of the day after the last date in the data, {{rec_order_now_count}} order lines are marked order now, worth {{rec_order_now_value}}, and {{rec_order_week_count}} are marked order this week, worth {{rec_order_week_value}}. <!-- fig: results/recommendations_summary.csv -->

Three example reasons from the live top-50 list, exactly as the buyer sees them:

{{text:reason_examples}}

## Evaluation summary

Each row names what was measured, what it was compared against, and the result. Every number is rendered from `results/`.

**Cleaning**

<!-- fig: results/cleaning_scores_extra.csv -->
| Stage | Measure | Compared against | Result |
|---|---|---|---|
| Clean | Duplicate SKU pairs found | Seeded pairs ({{dup_pairs_truth}}) | {{dup_pairs_found}} |
| Clean | Duplicate SKU precision | Pairs the matcher proposed | {{dup_pair_precision}} |
| Clean | Duplicate SKU recall | Seeded pairs | {{dup_pair_recall}} |
| Clean | Lead-time imputation, mean absolute error | True lead times | {{lt_mae_days}} days |

**Forecasting**

<!-- fig: results/forecast_metrics_overall.csv -->
| Stage | Measure | Compared against | Result |
|---|---|---|---|
| Forecast | MASE, routed model | Seasonal naive ({{overall_mase_seasonal_naive}}) | {{overall_mase_routed}} |
| Forecast | Coverage of the P10 to P90 band, routed model | Target: eighty per cent | {{overall_coverage_routed}} |

**Backtest**

<!-- fig: results/backtest_headline.json -->
| Stage | Measure | Compared against | Result |
|---|---|---|---|
| Backtest | Stock-out days | Fixed rule ({{stockout_days_naive}}) | {{stockout_days_model}} |
| Backtest | Fill rate | Fixed rule ({{fill_rate_naive}}) | {{fill_rate_model}} |
| Backtest | Stock-out days after start-up | Fixed rule ({{stockout_days_naive_after_warmup}}) | {{stockout_days_model_after_warmup}} |
| Backtest | Fill rate, with the fixed rule given the same average stock value | Fixed rule at equal stock ({{equal_stock_naive_fill_rate_at_model_value}}) | {{fill_rate_model}} |

## Run it

Everything runs on a CPU. No GPU is needed.

```bash
make setup      # create .venv and install the package with its dev tools
make pipeline   # generate the synthetic export and run every stage
make test       # run the test suite
make app        # start the dashboard (Streamlit prints the local address)
make readme     # render README.md from README.template.md
make figcheck   # check every number in README.md against results/
```

<!-- optional:pipeline_runtime_seconds -->
A full `make pipeline` run took {{pipeline_runtime_seconds}} seconds on the development machine. <!-- fig: results/run_times.json -->
<!-- /optional -->

Use the Python version pinned in `pyproject.toml`. `make setup` creates the environment with `uv`.

The Docker image runs the dashboard:

```bash
make docker-build && make docker-run
```

Building the image runs the whole pipeline, unless `RUN_PIPELINE` is turned off, in which case the data and artefacts must be mounted at run time.

This README is generated. Edit `README.template.md`, run `make readme`, then `make figcheck`, which confirms that every number traces to a file in `results/`.

## Repository layout

```
.
├── README.md                 this file, rendered from the template
├── README.template.md        the template; every number is a placeholder
├── LICENSE
├── Makefile                  build targets
├── pyproject.toml            package and dependencies
├── Dockerfile
├── app/                      Streamlit dashboard and its views
├── artefacts/                intermediate outputs (parquet), built by the pipeline
├── data/
│   ├── generate.py           synthetic ERP generator (fixed seed)
│   ├── raw/                  legacy-style CSV dumps, with seeded faults
│   ├── ground_truth/         what was broken, for scoring the cleaner
│   └── clean/                cleaned tables and the cleaning log
├── docs/                     screenshots used in this README
├── results/                  every number and figure the README cites
├── scripts/
│   ├── render_readme.py      fills the template from results/
│   └── check_figures.py      checks every cited number against results/
├── src/
│   ├── clean/                stage 1: cleaning rules and scoring
│   ├── classify.py           stage 2: demand classes
│   ├── forecast/             stage 3: models, routing and metrics
│   ├── recommend.py          stage 4: reorder policy and reasons
│   ├── backtest.py           stage 5: daily replay
│   └── config.py             dates, paths, seed and policy constants
└── tests/                    unit and integration tests
```

![The buyer view of the dashboard: what to order, and why](docs/dashboard_buyer.png)

## Limitations

- **Synthetic data.** Every record comes from `data/generate.py`, run with a fixed seed. No real company data is used, and nothing here describes any real company's systems, customers or suppliers.
- **Deterministic lead times in the replay.** Each order arrives after its recorded lead time, with no variation. The replay therefore cannot show the cost of the late or partial deliveries that the cleaner detects.
- **Lost sales.** Unmet demand is counted as lost rather than back-ordered. The replay reports stock-out days and fill rate, not money lost.
- **Independent weekly errors.** The safety buffer assumes forecast errors are independent from one week to the next. When they are correlated, the buffer understates the spread over a long lead time.
- **Normal approximation.** The safety buffer assumes lead-time demand is roughly normal. That is a poor fit for intermittent and lumpy series, so the service level is approximate for those classes.
- **P50 as the point forecast.** For the statistical models the P50 is the point forecast. For skewed demand it sits below the mean, which is why the mean uses the weighted rule above.
- **Routing on one window.** The model for each class is chosen on a single validation window. A different window could choose differently.
- **Fallbacks.** Where a series had no usable forecast, the policy fell back to the fixed rule. That happened on {{fallback_reviews_model}} reviews in the backtest. <!-- fig: results/backtest_headline.json -->
- **Not price or supplier optimisation.** Orders consider stock, demand and lead time only. There are no price breaks, supplier choices, minimum order quantities or budget limits.

## Licence

MIT. See [LICENSE](LICENSE).
