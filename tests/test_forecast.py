"""Stage 3 tests on a tiny synthetic panel (no dependence on the full data). Must run in < 60 s."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.forecast import baselines, common, intermittent, lgbm
from src.forecast.__main__ import choose_routing

ORIGIN_IDX = 80
ORIGIN = config.START_DATE + pd.Timedelta(weeks=ORIGIN_IDX)  # a Monday
LEVELS = {"category": ["c0", "c1"], "site": config.SITES, "abc": ["A", "B", "C"],
          "sb_class": common.SB_CLASSES}


def _panel(n_series: int = 6, weeks: int = ORIGIN_IDX + 10, seed: int = 0) -> pd.DataFrame:
    """Series start at a random week (zero-filled from first sale), Poisson-like demand."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_series):
        site = config.SITES[i % len(config.SITES)]
        start = int(rng.integers(0, 78))  # some series start late: short-history fallbacks
        rate = float(rng.uniform(0.3, 15.0))
        for w in range(start, weeks):
            qty = int(rng.poisson(rate)) if rng.random() < 0.8 else 0
            if w == start:
                qty = max(qty, 1)
            rows.append((f"S{i:03d}", site, config.START_DATE + pd.Timedelta(weeks=w), qty))
    return pd.DataFrame(rows, columns=["sku", "site", "week_start", "qty"])


def _keys_static(train: pd.DataFrame):
    keys = baselines.history_keys(train)[["sku", "site"]]
    n = len(keys)
    static = pd.DataFrame({
        "category": [f"c{i % 2}" for i in range(n)],
        "site": keys["site"].to_numpy(),
        "abc": ["A", "B", "C"][0:1] * n,
        "sb_class": [common.SB_CLASSES[i % 4] for i in range(n)],
    })
    return keys, static


# ---- quantile contracts across models ----------------------------------------------

def test_every_model_is_ordered_and_non_negative(monkeypatch):
    monkeypatch.setattr(baselines, "N_JOBS", 1)
    monkeypatch.setattr(lgbm, "N_ROUNDS", 20)
    demand = _panel()
    train = common.train_slice(demand, ORIGIN)
    keys, static = _keys_static(train)
    tm: dict = {}
    frames = {
        "seasonal_naive": baselines.seasonal_naive(train, ORIGIN, tm),
        "ets": baselines.ets(train, ORIGIN, tm),
        "croston": intermittent.croston(train, ORIGIN, tm),
        "tsb": intermittent.tsb(train, ORIGIN, tm),
        "lgbm": lgbm.fit_predict(demand, keys, static, ORIGIN, LEVELS, tm),
    }
    n_series = len(keys)
    for name, f in frames.items():
        assert (f["p10"] <= f["p50"]).all(), name
        assert (f["p50"] <= f["p90"]).all(), name
        assert (f[["p10", "p50", "p90"]] >= 0).all().all(), name
        assert f[["p10", "p50", "p90"]].notna().all().all(), name
        assert f["h"].between(1, config.HORIZON_WEEKS).all(), name
        assert len(f) == n_series * config.HORIZON_WEEKS, name
        assert (f["origin"] == ORIGIN).all(), name
        assert (f["week_start"] == ORIGIN + pd.to_timedelta(7 * (f["h"] - 1), unit="D")).all(), name


def test_finalize_quantiles_clips_and_sorts():
    p10, p50, p90 = common.finalize_quantiles([5.0, 1.0], [2.0, -3.0], [-1.0, 4.0])
    assert list(p10) == [0.0, 0.0]
    assert list(p50) == [2.0, 1.0]
    assert list(p90) == [5.0, 4.0]


def test_nb_quantiles_are_ordered_and_zero_when_mean_zero():
    mu = np.array([[0.0, 1.0, 3.0], [0.2, 0.2, 0.2]])
    k = np.array([1.0, 1e4])
    q10 = intermittent.nb_quantiles(mu, k, 0.1)
    q90 = intermittent.nb_quantiles(mu, k, 0.9)
    assert (q10 >= 0).all() and (q90 >= q10).all()
    assert (q10[0, 0] == 0) and (q90[0, 0] == 0)


# ---- leakage -------------------------------------------------------------------------

def test_lgbm_features_identical_when_weeks_from_origin_are_mutated(monkeypatch):
    demand = _panel()
    mutated = demand.copy()
    mutated.loc[mutated["week_start"] >= ORIGIN, "qty"] = 999
    train = common.train_slice(demand, ORIGIN)
    keys, static = _keys_static(train)

    X1, _ = lgbm.prediction_matrix(demand, keys, static, ORIGIN, LEVELS)
    X2, _ = lgbm.prediction_matrix(mutated, keys, static, ORIGIN, LEVELS)
    pd.testing.assert_frame_equal(X1, X2)

    Xa, ya, _ = lgbm.training_matrix(demand, keys, static, ORIGIN, LEVELS)
    Xb, yb, _ = lgbm.training_matrix(mutated, keys, static, ORIGIN, LEVELS)
    pd.testing.assert_frame_equal(Xa, Xb)
    np.testing.assert_array_equal(ya, yb)


def test_training_targets_all_before_origin():
    demand = _panel()
    train = common.train_slice(demand, ORIGIN)
    keys, static = _keys_static(train)
    _, _, ex = lgbm.training_matrix(demand, keys, static, ORIGIN, LEVELS)
    assert len(ex) > 0
    assert ex["target_week"].max() < ORIGIN_IDX
    assert ex["target_week"].min() >= 0


def test_slicing_helper_raises_when_train_contains_origin_or_later():
    demand = _panel()
    with pytest.raises(ValueError, match="leakage"):
        common.assert_before(demand, ORIGIN)  # full panel runs past the origin
    ok = common.train_slice(demand, ORIGIN)
    assert ok["week_start"].max() < ORIGIN


# ---- routing -------------------------------------------------------------------------

def _toy_routing_inputs():
    """Four classes. smooth: ets wins. intermittent: croston wins. erratic: every model ties (default
    lgbm). lumpy: no validation rows (default tsb)."""
    origin = ORIGIN
    weeks = pd.date_range(origin, periods=3, freq="7D")
    spec = {  # sku -> (sb_class, winner)
        "A": ("smooth", "ets"), "B": ("intermittent", "croston"), "C": ("erratic", None),
    }
    fc_rows, act_rows = [], []
    for sku, (cls, winner) in spec.items():
        for w in weeks:
            qty = 4.0
            act_rows.append((sku, "GB-NORTH", w, qty))
            for m in common.MODELS:
                if winner is None or m == winner:
                    p = qty
                else:
                    p = qty + 5.0
                fc_rows.append((sku, "GB-NORTH", origin, w, m, p, p, p, cls, "A"))
    fc = pd.DataFrame(fc_rows, columns=["sku", "site", "origin", "week_start", "model",
                                        "p10", "p50", "p90", "sb_class", "abc"])
    act = pd.DataFrame(act_rows, columns=["sku", "site", "week_start", "qty"])
    return fc, act


def test_routing_picks_lowest_pinball_per_class_with_default_fallbacks():
    fc, act = _toy_routing_inputs()
    routing, table = choose_routing(fc, act)
    assert routing["smooth"] == "ets"
    assert routing["intermittent"] == "croston"
    assert routing["erratic"] == "lgbm"          # all tied -> default
    assert routing["lumpy"] == "tsb"             # no validation rows -> default
    row = table.set_index("sb_class").loc["lumpy"]
    assert row["source"].startswith("default")
    assert table.set_index("sb_class").loc["smooth", "pinball_ets"] == 0.0


# ---- metrics -------------------------------------------------------------------------

def test_naive_scale_is_mean_absolute_one_step_difference():
    train = pd.DataFrame({"sku": ["S", "S", "S"], "site": ["X"] * 3,
                          "week_start": pd.date_range("2024-01-01", periods=3, freq="7D"),
                          "qty": [1.0, 3.0, 2.0]})
    s = common.naive_scale(train)
    assert s["scale"].iloc[0] == pytest.approx(1.5)  # mean(|3-1|, |2-3|) = mean(2, 1)


def test_pinball_and_mase_match_hand_computed_example():
    # actuals 3 and 1; P10/P50/P90 = 1/2/3 each week; scale 1.5
    err = pd.DataFrame({
        "model": ["m", "m"], "sb_class": ["smooth", "smooth"], "abc": ["A", "A"],
        "sku": ["S", "S"], "site": ["X", "X"], "origin": [ORIGIN, ORIGIN], "h": [1, 2],
        "qty": [3.0, 1.0], "p10": [1.0, 1.0], "p50": [2.0, 2.0], "p90": [3.0, 3.0],
        "scale": [1.5, 1.5],
    })
    out = common.score_rows(err, ["model", "sb_class"]).iloc[0]
    # pinball: row 3: (0.2 + 0.5 + 0)/3 ; row 1: (0 + 0.5 + 0.2)/3 ; mean = 0.7/3
    assert out["pinball"] == pytest.approx(0.7 / 3)
    # MASE: MAE = mean(|3-2|, |1-2|) = 1, divided by scale 1.5
    assert out["MASE"] == pytest.approx(1.0 / 1.5)
    assert out["coverage_80"] == pytest.approx(1.0)
    assert out["bias"] == pytest.approx(0.0)
    assert out["n_series"] == 1
