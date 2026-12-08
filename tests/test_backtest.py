"""Backtest replay (Stage 5) on a toy 2-series, 3-week example with hand-checkable numbers.

Series A: demand 1 per day, lead time 3 days, starts with 10 on hand.
Series B: demand 2 per day, lead time 7 days, starts with 4 on hand.
Reviews on day 0, 7 and 14 (the toy's Mondays).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.backtest import (
    make_model_decide,
    make_naive_decide,
    origin_for,
    review_mask_for,
    run_replay,
)
from src.recommend import N_WEEKS, week_col

T = 21
DEMAND = np.vstack([np.ones(T), np.full(T, 2.0)])
ON_HAND0 = np.array([10.0, 4.0])
LEAD_DAYS = np.array([3, 7])
REVIEW = np.zeros(T, bool)
REVIEW[[0, 7, 14]] = True


def _no_order(t, on_hand, on_order):
    return np.zeros(2)


def test_stockouts_and_fill_rate_hand_checked():
    res = run_replay(DEMAND, ON_HAND0, LEAD_DAYS, REVIEW, _no_order)
    # A: stock lasts days 0-9 (10 units, 1 per day). Days 10-20 (11 days) lose demand.
    # B: 4 units, 2 per day. Day 0 leaves 2, day 1 leaves 0, days 2-20 (19 days) lose demand.
    assert res["stockout_days"].tolist() == [11, 19]
    assert res["fulfilled"].tolist() == [10.0, 4.0]
    assert res["demanded"].tolist() == [21.0, 42.0]
    assert res["lost"].tolist() == [11.0, 38.0]
    assert np.allclose(res["fulfilled"] / res["demanded"], [10 / 21, 4 / 42])
    # Average end-of-day stock: A = (9+8+...+0) / 21 = 45 / 21; B = 2 / 21.
    assert np.allclose(res["avg_on_hand"], [45 / 21, 2 / 21])


def test_order_arrives_exactly_lead_days_later():
    def decide(t, on_hand, on_order):
        return np.array([14.0, 0.0]) if t == 0 else np.zeros(2)

    res = run_replay(DEMAND, ON_HAND0, LEAD_DAYS, REVIEW, decide, record=True)
    traj = res["traj"][0]
    # Order on day 0 for A (lead 3 days) arrives at the start of day 3, not before.
    assert traj[0] == 9 and traj[1] == 8 and traj[2] == 7      # end-of-day, no arrival yet
    assert traj[3] == 20                                        # 7 + 14 - 1 on day 3
    assert res["orders"].tolist() == [1, 0]
    assert res["units_ordered"].tolist() == [14.0, 0.0]
    # With the order, A never runs out (10 + 14 = 24 >= 21 units of demand), so no stock-outs.
    assert res["stockout_days"][0] == 0
    assert res["fulfilled"][0] == 21.0


def test_no_order_available_before_arrival_day():
    def decide(t, on_hand, on_order):
        return np.array([14.0, 0.0]) if t == 0 else np.zeros(2)

    res = run_replay(DEMAND, ON_HAND0, LEAD_DAYS, REVIEW, decide, record=True)
    # Before day 3 the stock is only the starting 10 less demand: end of day 2 = 7, not 21.
    assert res["traj"][0][2] == 7


def test_naive_policy_hand_checked_first_review_and_only_past_demand():
    # Weekly history before the test: A sells 7 a week, B 14 a week (matches the toy's daily rates).
    W = np.zeros((2, N_WEEKS))
    first = week_col(config.TEST_START)
    W[0, :first] = 7.0
    W[1, :first] = 14.0
    # Toy weeks (from TEST_START) = the real demand in the same weeks.
    W[0, first:first + 3] = 7.0
    W[1, first:first + 3] = 14.0
    lead_weeks = LEAD_DAYS / 7.0
    # reorder_weeks 2, lookback 12 (default), cycle 4 (default):
    # A: avg 7, rop 14, order_up_to 14 + 28 = 42, IP 10 < 14, so order ceil(42 - 10) = 32.
    # B: avg 14, rop 28, order_up_to 28 + 56 = 84, IP 4 < 28, so order ceil(84 - 4) = 80.
    decide = make_naive_decide(W, lead_weeks, reorder_weeks=2)
    assert decide(0, np.array([10.0, 4.0]), np.zeros(2)).tolist() == [32.0, 80.0]

    # Mutate the future (weeks from the review on) and the daily demand: the first order must not move.
    W_future = W.copy()
    W_future[:, first:] = np.array([[99.0], [0.0]])
    decide_f = make_naive_decide(W_future, lead_weeks, reorder_weeks=2)
    assert decide_f(0, np.array([10.0, 4.0]), np.zeros(2)).tolist() == [32.0, 80.0]


def _origin_arrays(value: float, has: np.ndarray):
    arrs = {q: np.full((2, 12), value) for q in ("p10", "p50", "p90")}
    return arrs, has


def test_model_policy_uses_only_origins_on_or_before_review():
    o1, o2 = pd.Timestamp("2025-06-30"), pd.Timestamp("2025-07-28")
    review = config.TEST_START + pd.Timedelta(days=7)        # 2025-07-07
    assert origin_for(review, [o1, o2]) == o1
    assert origin_for(o2, [o1, o2]) == o2                    # a review on an origin day uses it
    # Changing the later origin's forecast must not change the decision for the 07-07 review.
    W = np.zeros((2, N_WEEKS))
    lead_weeks = LEAD_DAYS / 7.0
    origin_arrays = {o1: _origin_arrays(10.0, np.array([True, True])),
                     o2: _origin_arrays(10.0, np.array([True, True]))}
    fallback = np.zeros(2)
    decide = make_model_decide(origin_arrays, [o1, o2], W, lead_weeks, 0.95, fallback)
    before = decide(7, np.array([0.0, 0.0]), np.zeros(2))
    origin_arrays[o2] = _origin_arrays(1000.0, np.array([True, True]))
    after = decide(7, np.array([0.0, 0.0]), np.zeros(2))
    assert np.array_equal(before, after)
    assert fallback.tolist() == [0.0, 0.0]


def test_model_policy_counts_series_without_forecast_as_fallback():
    o1 = pd.Timestamp("2025-06-30")
    W = np.zeros((2, N_WEEKS))
    first = week_col(config.TEST_START)
    W[:, first - 12:first] = np.array([[7.0], [14.0]])
    origin_arrays = {o1: _origin_arrays(10.0, np.array([True, False]))}
    fallback = np.zeros(2)
    decide = make_model_decide(origin_arrays, [o1], W, LEAD_DAYS / 7.0, 0.95, fallback)
    out = decide(0, np.array([0.0, 0.0]), np.zeros(2))
    assert fallback.tolist() == [0.0, 1.0]
    assert out[1] > 0                                       # naive rule ordered for series B


def test_review_days_are_mondays_only():
    mask = review_mask_for(182)
    dates = pd.date_range(config.TEST_START, periods=182, freq="D")[mask]
    assert len(dates) == 26
    assert all(d.weekday() == 0 for d in dates)


def test_after_warmup_counts_hand_checked():
    # Warm-up: counted days t >= lead_days + 7, so A (lead 3) counts from day 10, B (lead 7) from day 14.
    # No orders: A stocks out on days 10-20 (11 days, all counted). B stocks out on days 2-20 (19 days);
    # counted days 14-20 give 7. B's warm-up share is 12 of 19 days.
    res = run_replay(DEMAND, ON_HAND0, LEAD_DAYS, REVIEW, _no_order, warm_start=LEAD_DAYS + 7)
    assert res["stockout_days"].tolist() == [11, 19]
    assert res["stockout_days_w"].tolist() == [11, 7]
    # Counted demand: A days 10-20 = 11 units, all lost; B days 14-20 = 14 units, all lost.
    assert res["demanded_w"].tolist() == [11.0, 14.0]
    assert res["fulfilled_w"].tolist() == [0.0, 0.0]
