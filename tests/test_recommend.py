"""Reorder policy maths (Stage 4) against a hand-worked SKU, plus vectorised/scalar agreement."""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from scripts import check_figures
from src.recommend import (
    LIVE_COLUMNS,
    REASON_COLUMNS,
    flag_discontinued,
    make_reason,
    naive_policy_vec,
    reorder_policy,
    reorder_policy_vec,
    round_half_up,
)


def _hand_sku():
    """p50 = 10, P10 = 5, P90 = 15 every week; lead time 2 weeks; review 1 week; 95% service."""
    return {"p10": [5.0] * 12, "p50": [10.0] * 12, "p90": [15.0] * 12, "lead_time_weeks": 2.0,
                "on_hand": 20.0, "on_order": 0.0, "service_level": 0.95, "review_weeks": 1, "cycle_weeks": 4}


def test_hand_worked_sku_numbers():
    # n = ceil(L + R) = ceil(2 + 1) = 3 weeks, so mu = 3 x 10 = 30.
    # sigma_week = (15 - 5) / 2.563 = 3.90168; sigma = 3.90168 x sqrt(3) = 6.7583.
    # z(0.95) = 1.644854; rop = 30 + 1.644854 x 6.7583 = 41.117 (about 41.12).
    # order_up_to = rop + 4 x mean(p50) = 41.117 + 40 = 81.117 (about 81.12).
    # IP = 20 + 0 = 20 <= rop, so order = ceil(81.117 - 20) = ceil(61.117) = 62.
    r = reorder_policy(**_hand_sku())
    assert r["mu_lt"] == 30.0
    assert math.isclose(r["sigma_lt"], 10 / 2.563 * math.sqrt(3), rel_tol=1e-9)
    assert abs(r["sigma_lt"] - 6.7583) < 1e-3
    assert abs(r["rop"] - 41.117) < 0.01
    assert abs(r["order_up_to"] - 81.117) < 0.01
    assert r["order_qty"] == 62
    assert r["weeks_of_cover"] == 2.0          # 20 on hand / mean 10 per week
    assert r["cover_weeks"] == 3


def test_skewed_hand_worked_sku_uses_swanson_mean():
    # Skewed weekly forecast: P10 = 0, P50 = 1, P90 = 6 (mean well above the median).
    # mean_week = 0.3 x 0 + 0.4 x 1 + 0.3 x 6 = 0 + 0.4 + 1.8 = 2.2 (P50 alone would give 1.0).
    # n = ceil(2 + 1) = 3, so mu = 3 x 2.2 = 6.6.
    # sigma_week = (6 - 0) / 2.563 = 2.34096; sigma = 2.34096 x sqrt(3) = 4.05467.
    # rop = 6.6 + 1.644854 x 4.05467 = 6.6 + 6.66934 = 13.26934.
    # order_up_to = rop + 4 x mean_week = 13.26934 + 8.8 = 22.06934.
    # on_hand 5, on_order 0: IP = 5 <= rop, so order = ceil(22.06934 - 5) = ceil(17.06934) = 18.
    # weeks_of_cover = 5 / 2.2 = 2.2727.
    kw = {"p10": [0.0] * 12, "p50": [1.0] * 12, "p90": [6.0] * 12, "lead_time_weeks": 2.0,
              "on_hand": 5.0, "on_order": 0.0, "service_level": 0.95, "review_weeks": 1, "cycle_weeks": 4}
    r = reorder_policy(**kw)
    assert abs(r["mean_weekly_demand"] - 2.2) < 1e-12
    assert abs(r["mu_lt"] - 6.6) < 1e-9
    assert abs(r["sigma_lt"] - 4.05467) < 1e-4
    assert abs(r["rop"] - 13.26934) < 1e-3
    assert abs(r["order_up_to"] - 22.06934) < 1e-3
    assert r["order_qty"] == 18
    assert abs(r["weeks_of_cover"] - 5 / 2.2) < 1e-9
    v = reorder_policy_vec(np.array([kw["p10"]]), np.array([kw["p50"]]), np.array([kw["p90"]]),
                           2.0, 5.0, 0.0)
    assert v["order_qty"][0] == 18 and abs(v["mu_lt"][0] - 6.6) < 1e-9


def test_no_order_when_position_above_reorder_point():
    # IP = 45 + 0 = 45 > rop (41.12), so no order.
    kw = _hand_sku()
    kw["on_hand"] = 45.0
    assert reorder_policy(**kw)["order_qty"] == 0


def test_order_when_position_exactly_at_reorder_point():
    # IP equal to rop still orders (rule is IP <= rop). rop 41.117 is not an integer, so use
    # on_hand = 41 (IP 41 <= 41.117): order = ceil(81.117 - 41) = ceil(40.117) = 41.
    kw = _hand_sku()
    kw["on_hand"] = 41.0
    assert reorder_policy(**kw)["order_qty"] == 41


def test_zero_quantiles_give_zero_reorder_point_and_no_order():
    kw = {"p10": [0.0] * 12, "p50": [0.0] * 12, "p90": [0.0] * 12, "lead_time_weeks": 3.0,
              "on_hand": 0.0, "on_order": 0.0}
    r = reorder_policy(**kw)
    assert r["rop"] == 0.0
    assert r["order_up_to"] == 0.0
    assert r["order_qty"] == 0
    assert r["weeks_of_cover"] == 0.0
    assert r["mu_lt"] == 0.0


def test_horizon_shorter_than_cover_extends_with_mean():
    # Only 3 forecast weeks but the cover window is ceil(4 + 1) = 5 weeks.
    # Weeks 4 and 5 are filled with the mean of the 3 available weeks: p50 = 10, so mu = 50.
    r = reorder_policy([5, 5, 5], [10, 10, 10], [15, 15, 15], lead_time_weeks=4.0,
                       on_hand=0.0, on_order=0.0)
    assert r["mu_lt"] == 50.0
    assert r["cover_weeks"] == 5


def test_vectorised_matches_scalar_on_random_series():
    rng = np.random.default_rng(42)
    S, T = 60, 12
    base = rng.uniform(0, 20, size=(S, 1))
    p50 = base * rng.uniform(0.5, 1.5, size=(S, T))
    p10 = p50 * rng.uniform(0.2, 0.9, size=(S, T))
    p90 = p50 * rng.uniform(1.1, 2.5, size=(S, T))
    lead = rng.uniform(0.5, 11.0, size=S)              # weeks; some need extension beyond T
    on_hand = rng.integers(0, 80, size=S).astype(float)
    on_order = rng.integers(0, 40, size=S).astype(float)
    vec = reorder_policy_vec(p10, p50, p90, lead, on_hand, on_order)
    for i in range(S):
        sc = reorder_policy(p10[i], p50[i], p90[i], lead[i], on_hand[i], on_order[i])
        for key in ("rop", "order_up_to", "order_qty", "mu_lt", "sigma_lt", "mu_lead", "weeks_of_cover"):
            assert math.isclose(sc[key], vec[key][i], rel_tol=1e-9, abs_tol=1e-9), (key, i)
        assert sc["cover_weeks"] == vec["cover_weeks"][i]


def test_vectorised_extension_matches_scalar_for_short_horizon():
    p = np.array([[4.0, 6.0, 8.0]])
    vec = reorder_policy_vec(p * 0.5, p, p * 2, np.array([6.0]), np.array([3.0]), np.array([0.0]))
    sc = reorder_policy(list(p[0] * 0.5), list(p[0]), list(p[0] * 2), 6.0, 3.0, 0.0)
    assert math.isclose(vec["mu_lt"][0], sc["mu_lt"], rel_tol=1e-12)
    assert math.isclose(vec["rop"][0], sc["rop"], rel_tol=1e-12)


def test_naive_rule_uses_strict_inequality_and_trailing_average():
    # Trailing average 12 weeks at 10/week. Reorder level 4 x 10 = 40, order-up-to 40 + 4 x 10 = 80.
    hist = np.full((2, 12), 10.0)
    out = naive_policy_vec(hist, lead_time_weeks=np.array([2.0, 2.0]),
                           on_hand=np.array([40.0, 39.0]), on_order=np.array([0.0, 0.0]))
    assert out["rop"].tolist() == [40.0, 40.0]
    assert out["order_qty"][0] == 0          # IP 40 is not < 40
    assert out["order_qty"][1] == 41         # IP 39 < 40, order ceil(80 - 39) = 41


_FORBIDDEN = re.compile(r"quantile|sigma|p10|p50|p90|std", re.IGNORECASE)


def _reason_row(**over):
    row = {
        "stockout_risk_pct": 5, "cover_weeks": 5, "review_weeks": 1, "lead_time_weeks": 4.0,
        "order_qty": 40, "on_hand": 12.0, "on_order": 0.0, "mu_lt": 31.0, "trend_pct": 18.0,
        "trend_abs_pct": 18.0, "trend_basis": "same weeks last year", "trend_window_weeks": 12,
        "review_flag": None,
        "zero_weeks": 0, "forecast_model": "lgbm", "rop": 35.0, "weeks_of_cover": 1.6,
        "history_weeks": 100, "typical_gap_weeks": 2.0, "naive_reorder_weeks": 4,
    }
    row.update(over)
    return pd.Series(row)


def _row_cells(row: pd.Series) -> list[float]:
    out = []
    for v in row.to_list():
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(x):
            out.append(x)
    return out


def test_round_half_up_matches_figure_check_rule():
    assert round_half_up(2.5) == 3.0           # Python's format would print "2"
    assert round_half_up(-0.0) == 0.0
    assert round_half_up(1.25, 1) == 1.3
    assert round_half_up(18.4) == 18.0


def test_every_number_in_a_reason_is_a_column_of_its_row():
    rows = pd.DataFrame([
        _reason_row(),                                                            # order, up
        _reason_row(trend_pct=-18.2, trend_abs_pct=18.0),                         # order, down
        _reason_row(trend_pct=2.0, trend_abs_pct=2.0),                            # in line with
        _reason_row(trend_basis="last 12 weeks", trend_pct=-9.0, trend_abs_pct=9.0),  # no last year
        _reason_row(order_qty=0, on_hand=50.0, rop=35.0),                         # no order
        _reason_row(mu_lt=0.0, order_qty=0, weeks_of_cover=np.inf, on_hand=3.0),  # no demand
        _reason_row(review_flag="possible_discontinued", zero_weeks=30, typical_gap_weeks=3.4),
        _reason_row(review_flag="short_history", history_weeks=12),
        _reason_row(forecast_model="naive_fallback"),
        _reason_row(forecast_model="naive_fallback", order_qty=0, on_hand=50.0, rop=35.0),
    ])
    for _, row in rows.iterrows():
        text = make_reason(row)
        tokens = [m.group(0) for m in check_figures.NUMBER_RE.finditer(text)]
        assert tokens, text
        cells = _row_cells(row)
        for tok in tokens:
            value, decimals, is_pct = check_figures.parse_token(tok)
            assert any(check_figures.rounds_to(x, value, decimals, is_pct) for x in cells), (tok, text)


def test_reason_columns_are_written_to_the_outputs():
    assert set(REASON_COLUMNS) <= set(LIVE_COLUMNS)
    for name in ("sku", "site", "order_qty", "trend_pct", "weeks_of_cover", "reason"):
        assert name in LIVE_COLUMNS


def test_reason_mentions_quantity_and_avoids_jargon():
    text = make_reason(_reason_row())
    assert "Order 40." in text
    assert "31" in text and "up 18%" in text
    assert "1.6 weeks of cover" in text
    assert "5%" in text
    assert not _FORBIDDEN.search(text)
    assert len(re.findall(r"[.!?](\s|$)", text)) <= 3


def test_reason_no_order_wording():
    text = make_reason(_reason_row(order_qty=0, on_hand=50.0, rop=35.0))
    assert text.startswith("No order needed.")
    assert "40" not in text.split(".")[0]


def test_reason_zero_forecast():
    text = make_reason(_reason_row(mu_lt=0.0, order_qty=0, weeks_of_cover=np.inf, on_hand=3.0))
    assert "No demand is forecast" in text
    assert not _FORBIDDEN.search(text)


def test_reason_discontinued_and_naive_fallback():
    disc = make_reason(_reason_row(review_flag="possible_discontinued", zero_weeks=30, typical_gap_weeks=3.4))
    assert ("Demand has stopped: no sale for 30 weeks, against a usual gap of about 3 weeks between sales; "
            "consider not reordering.") in disc
    assert "Order 40" in disc
    fb = make_reason(_reason_row(forecast_model="naive_fallback"))
    assert "simple rule" in fb
    assert not _FORBIDDEN.search(fb)


def test_discontinued_rule_is_relative_to_each_series_rhythm():
    # Weekly seller: span 100 weeks, 90 sale weeks -> typical gap 1.1 weeks, threshold max(26, 4.4) = 26.
    # Slow mover: span 120 weeks, 6 sale weeks -> typical gap 20 weeks, threshold max(26, 80) = 80.
    # Sparse: only 3 sale weeks -> never flagged, however long the silence (just a slow mover).
    zero = np.array([20, 27, 79, 81, 200, 200])
    nonzero = np.array([90, 90, 6, 6, 3, 0])
    span = np.array([100, 100, 120, 120, 150, 0])
    flags = flag_discontinued(zero, nonzero, span)
    assert flags.tolist() == [False, True, False, True, False, False]
