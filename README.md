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
| Stock-out days (series-days with unmet demand) | 58,558 | 21,687 |
| Fill rate (units delivered over units demanded) | 70.9% | 87.7% |
| Average stock value (on hand times unit cost, summed over series) | £10,859,734 | £16,324,731 |

Across 5,945 part-site series, the forecast-driven policy had 63.0% fewer stock-out days than the fixed rule, and its average stock value was 50.3% more. <!-- fig: results/backtest_headline.json -->

### Reading the headline honestly

The headline is one replay, so three qualifications matter.

**Start-up.** The replay begins with the stock the ERP recorded on the first day and no open orders, so the first weeks partly measure start-up. Counting only days at least one lead time plus one week into the test period, the forecast-driven policy had 3,019 stock-out days against 38,423 for the fixed rule (92.1% fewer), with fill rates of 96.0% and 74.5%. About 86% of the forecast-driven policy's stock-out days fall inside that start-up period, against 34% for the fixed rule. <!-- fig: results/backtest_headline.json -->

**Same stock.** The fairer test gives the fixed rule the same average stock value as the forecast-driven policy. At that value it reaches a fill rate of 83.4%, against 87.7% for the forecast-driven policy, with 33,137 stock-out days. To match the forecast-driven fill rate, it would need about 32.9% more average stock value than the forecast-driven policy. At equal stock the forecast-driven policy still has the higher fill rate, so the gain is not only the extra stock. <!-- fig: results/backtest_headline.json -->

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
| Revenue band | Demand class | Series | Share of revenue |
|---|---|---|---|
| A | smooth (Steady) | 931 | 54.8% |
| A | erratic (Uneven) | 258 | 15.4% |
| A | intermittent (Occasional) | 376 | 8.5% |
| A | lumpy (Bulk and irregular) | 53 | 1.3% |
| B | smooth (Steady) | 581 | 8.4% |
| B | erratic (Uneven) | 84 | 0.9% |
| B | intermittent (Occasional) | 599 | 4.9% |
| B | lumpy (Bulk and irregular) | 80 | 0.7% |
| C | smooth (Steady) | 222 | 1.2% |
| C | erratic (Uneven) | 13 | 0.1% |
| C | intermittent (Occasional) | 2,589 | 3.3% |
| C | lumpy (Bulk and irregular) | 159 | 0.4% |

The classes describe the shape of demand, not its season, so seasonal series are spread across classes. The classifier was checked against the generator's true demand profile, which the pipeline never sees:

<!-- fig: results/class_vs_truth.csv -->
| True profile | Erratic | Intermittent | Lumpy | Smooth | All |
|---|---|---|---|---|---|
| intermittent_slow | 0 | 2,029 | 42 | 1 | 2,072 |
| lumpy_oem | 342 | 520 | 204 | 108 | 1,174 |
| seasonal_ag | 9 | 811 | 46 | 333 | 1,199 |
| smooth_industrial | 4 | 204 | 0 | 1,292 | 1,500 |
| All | 355 | 3,564 | 292 | 1,734 | 5,945 |

For `intermittent_slow` and `smooth_industrial`, the most common class is the true one. Lumpy OEM profiles are the weak spot: most land in erratic or intermittent. Part of the reason is that the generator gives some of them steady base demand, which makes erratic a reasonable label for them.

## Data quality

The cleaner was scored against the faults the generator seeded into the export. A seeded fault counts as caught when the cleaner flagged or fixed the record it was seeded into. Precision is the share of flagged records that really were faulty.

<!-- fig: results/cleaning_scores.csv -->
| Fault in the export | Seeded | Caught | Precision | Recall |
|---|---|---|---|---|
| Duplicate sales lines | 17,911 | 17,911 | 100.0% | 100.0% |
| Returns booked as negative sales | 26,867 | 26,867 | 100.0% | 100.0% |
| Quantities in boxes of ten | 55,351 | 55,351 | 100.0% | 100.0% |
| Unit labels spelt inconsistently | 51,842 | 51,842 | 100.0% | 100.0% |
| Same part under two codes | 40 | 40 | 100.0% | 100.0% |
| Missing supplier lead times | 163 | 158 | 100.0% | 96.9% |
| Missing weekly stock counts | 19,094 | 18,863 | 100.0% | 98.8% |
| Negative stock counts | 4,774 | 4,774 | 100.0% | 100.0% |
| Late supplier deliveries | 6,458 | 6,121 | 100.0% | 94.8% |
| Deliveries arriving in parts | 7,568 | 7,568 | 100.0% | 100.0% |

- **Late deliveries** are defined as a first receipt more than the item's lead time plus a fourteen-day grace period after the order date. The generator makes them two to six weeks late, so the definition catches nearly all of them. <!-- fig: results/cleaning_scores.csv -->
- **Missing lead times.** Lead times were imputed for 158 items, and the imputed values are on average 0.27 days from the true lead times. <!-- fig: results/cleaning_scores_extra.csv -->
- **Missing lead times, recall.** The recall of 96.9% is below one hundred per cent only because blank lead times on duplicate SKUs are dropped along with the duplicate, so they cannot be reached. <!-- fig: results/cleaning_scores.csv -->
- **Duplicate SKUs.** The matcher proposed 40 pairs against 40 seeded, with precision 100.0% and recall 100.0%. <!-- fig: results/cleaning_scores_extra.csv -->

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
| Model | Class | MASE | Pinball loss | 80% coverage | Bias |
|---|---|---|---|---|---|
| Seasonal naive | smooth | 0.98 | 4.133 | 80.4% | +0.3% |
| Seasonal naive | erratic | 0.99 | 7.981 | 89.9% | +2.9% |
| Seasonal naive | intermittent | 0.95 | 1.513 | 84.0% | +1.4% |
| Seasonal naive | lumpy | 1.12 | 3.359 | 91.3% | +2.9% |
| AutoETS | smooth | 0.84 | 3.461 | 80.1% | +2.1% |
| AutoETS | erratic | 0.73 | 6.024 | 93.1% | +2.0% |
| AutoETS | intermittent | 0.94 | 1.312 | 88.8% | +6.9% |
| AutoETS | lumpy | 1.20 | 2.915 | 93.3% | +15.1% |
| Croston | smooth | 0.85 | 3.417 | 76.5% | +1.8% |
| Croston | erratic | 0.75 | 5.834 | 89.7% | +1.0% |
| Croston | intermittent | 1.23 | 1.442 | 88.2% | +37.1% |
| Croston | lumpy | 7.15 | 4.074 | 92.4% | +138.3% |
| TSB | smooth | 0.85 | 3.413 | 76.5% | +1.9% |
| TSB | erratic | 0.73 | 5.767 | 90.2% | +0.1% |
| TSB | intermittent | 0.91 | 1.244 | 88.0% | +5.0% |
| TSB | lumpy | 1.23 | 2.775 | 92.1% | +20.2% |
| LightGBM | smooth | 0.74 | 3.089 | 79.6% | -7.1% |
| LightGBM | erratic | 0.66 | 5.261 | 78.8% | -19.4% |
| LightGBM | intermittent | 0.62 | 0.977 | 88.4% | -57.2% |
| LightGBM | lumpy | 0.81 | 2.047 | 90.1% | -78.1% |
| Routed (chosen per class) | smooth | 0.74 | 3.089 | 79.6% | -7.1% |
| Routed (chosen per class) | erratic | 0.66 | 5.261 | 78.8% | -19.4% |
| Routed (chosen per class) | intermittent | 0.62 | 0.977 | 88.4% | -57.2% |
| Routed (chosen per class) | lumpy | 0.81 | 2.047 | 90.1% | -78.1% |

On MASE, LightGBM matched or beat the best statistical model in every class. Where it lost is bias: its P50 sat further from the actual total than the least-biased statistical model in smooth (-7.1%), erratic (-19.4%), intermittent (-57.2%) and lumpy (-78.1%). For sparse demand the median is near zero, so the reorder policy works from a weighted mean of P10, P50 and P90 rather than from the P50 alone. Routing was fixed on the validation window before the test period, so these scores show what happened, not what the routing rule would have chosen with hindsight. <!-- fig: results/forecast_metrics_by_class.csv -->

## Recommendations

For each part and site, the recommendation works from the three quantile forecasts for each week. In order:

- **Mean weekly demand** is a weighted average of P10, P50 and P90, with weights of thirty, forty and thirty per cent (Swanson's rule). A quantile model's P50 can sit well below the mean of skewed, intermittent demand, so the middle value alone would understate it.
- **Weekly spread** is the P10 to P90 range divided by the constant that maps that range to one standard deviation of a normal distribution.
- **Lead-time demand** is the sum of mean weekly demand over the lead time plus one review week. Its spread is the square root of the summed weekly variances.
- **Reorder level** is lead-time demand plus a safety buffer: the normal quantile for the target service level, which is 95%, times the lead-time spread. <!-- fig: results/backtest_headline.json -->
- **Order-up-to level** is the reorder level plus four weeks of average demand.
- **Order** when stock on hand plus stock on order is at or below the reorder level. The quantity is the order-up-to level minus that position, rounded up.

The arithmetic is a normal approximation, and it treats weekly errors as independent. Both assumptions are discussed under [Limitations](#limitations).

On the live run, as of the day after the last date in the data, 1,104 order lines are marked order now, worth £4,384,656, and 741 are marked order this week, worth £1,560,305. <!-- fig: results/recommendations_summary.csv -->

Three example reasons from the live top-50 list, exactly as the buyer sees them:

> **SKU-00185, GB-NORTH:** Order 335. Expected demand over the next 8 weeks (lead time 6.1 weeks plus 1 review) is 287, down 11% on the same weeks last year, and you hold 43 with 130 on order (about 1.2 weeks of cover); ordering now keeps the chance of running out during the lead time under 5%. <!-- fig: results/recommendations_live_top50.csv -->

> **SKU-01952, GB-SOUTH:** Order 137. Expected demand over the next 9 weeks (lead time 8.0 weeks plus 1 review) is 251, up 17% on the same weeks last year, and you hold 13 with 280 on order (about 0.5 weeks of cover); ordering now keeps the chance of running out during the lead time under 5%. <!-- fig: results/recommendations_live_top50.csv -->

> **SKU-00607, GB-NORTH:** No order needed. Expected demand over the next 9 weeks (lead time 7.7 weeks plus 1 review) is 209, in line with the same weeks last year, and you hold 73 with 230 on order (about 3.1 weeks of cover); stock plus orders is above the reorder level of 269, which keeps the chance of running out during the lead time under 5%. <!-- fig: results/recommendations_live_top50.csv -->

## Evaluation summary

Each row names what was measured, what it was compared against, and the result. Every number is rendered from `results/`.

**Cleaning**

<!-- fig: results/cleaning_scores_extra.csv -->
| Stage | Measure | Compared against | Result |
|---|---|---|---|
| Clean | Duplicate SKU pairs found | Seeded pairs (40) | 40 |
| Clean | Duplicate SKU precision | Pairs the matcher proposed | 100.0% |
| Clean | Duplicate SKU recall | Seeded pairs | 100.0% |
| Clean | Lead-time imputation, mean absolute error | True lead times | 0.27 days |

**Forecasting**

<!-- fig: results/forecast_metrics_overall.csv -->
| Stage | Measure | Compared against | Result |
|---|---|---|---|
| Forecast | MASE, routed model | Seasonal naive (0.97) | 0.66 |
| Forecast | Coverage of the P10 to P90 band, routed model | Target: eighty per cent | 85.3% |

**Backtest**

<!-- fig: results/backtest_headline.json -->
| Stage | Measure | Compared against | Result |
|---|---|---|---|
| Backtest | Stock-out days | Fixed rule (58,558) | 21,687 |
| Backtest | Fill rate | Fixed rule (70.9%) | 87.7% |
| Backtest | Stock-out days after start-up | Fixed rule (38,423) | 3,019 |
| Backtest | Fill rate, with the fixed rule given the same average stock value | Fixed rule at equal stock (83.4%) | 87.7% |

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
- **Fallbacks.** Where a series had no usable forecast, the policy fell back to the fixed rule. That happened on 436 reviews in the backtest. <!-- fig: results/backtest_headline.json -->
- **Not price or supplier optimisation.** Orders consider stock, demand and lead time only. There are no price breaks, supplier choices, minimum order quantities or budget limits.

## Licence

MIT. See [LICENSE](LICENSE).
