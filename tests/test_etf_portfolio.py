"""ETF組み合わせ検証のテスト。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))
from etf_portfolio import (  # noqa: E402
    DIVIDENDS_FROM,
    decide_weights,
    drop_bad_ticks,
    evaluate,
    horizon_paths,
    month_ends,
    nikkei_total_return,
    simulate,
    sizing,
    to_tokyo,
)
from fetch_data import fix_split_jumps  # noqa: E402


def make_prices(n=900, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2015-01-01", periods=n)
    steps = rng.normal(0.0003, 0.01, (n, 4))
    cols = ["nikkei", "gold", "oil", "semi"]
    return pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), index=index, columns=cols)


def test_fix_split_jumps_handles_missing_and_misplaced_split():
    # 1:10の未補正（2日目）と、2日間だけ1/10になる誤補正
    raw = pd.Series([1000.0, 101.0, 102.0, 10.3, 10.4, 105.0])
    fixed = fix_split_jumps(raw)
    assert fixed.iloc[-1] == 105.0
    assert fixed.pct_change().abs().max() < 0.05
    # ふつうの急落は触らない
    crash = pd.Series([100.0, 60.0, 90.0])
    pd.testing.assert_series_equal(fix_split_jumps(crash), crash)


def test_us_close_is_used_from_the_next_tokyo_day():
    us = pd.to_datetime(["2026-01-05", "2026-01-06"])
    tokyo = pd.to_datetime(["2026-01-06", "2026-01-07"])
    out = to_tokyo(
        pd.Series([10.0, 20.0], index=us), pd.Series([100.0, 150.0], index=us), tokyo
    )
    assert out.tolist() == [1000.0, 3000.0]


def test_drop_bad_ticks():
    fx = pd.Series([92.4, 92.8, 109.2, 92.3, 92.8])
    assert drop_bad_ticks(fx).tolist() == [92.4, 92.8, 92.3, 92.8]


def test_nikkei_join_is_continuous_and_adds_dividends_only_before_2013():
    days = pd.DatetimeIndex(
        [DIVIDENDS_FROM - pd.Timedelta(days=d) for d in (731, 366, 0)]
    )
    out = nikkei_total_return(
        pd.Series([100.0, 100.0, 100.0], index=days),
        pd.Series([10.0, 10.0], index=days[1:]),
    )
    assert out.iloc[-1] == 10.0
    assert out.pct_change().dropna().tolist() == pytest.approx([0.015] * 2, rel=0.01)


def test_weights_do_not_look_ahead():
    prices = make_prices()
    cut = month_ends(prices.index)[-5]
    changed = prices.copy()
    changed.loc[changed.index > cut] *= 3
    before, after = decide_weights(prices), decide_weights(changed)
    for name in before:
        pd.testing.assert_frame_equal(
            before[name].loc[:cut], after[name].loc[:cut], obj=name
        )
        assert (before[name].sum(axis=1) <= 1 + 1e-9).all()


def test_simulate_trades_next_close_with_cost():
    index = pd.bdate_range("2026-01-01", periods=4)
    prices = pd.DataFrame({"a": [100.0, 200.0, 400.0, 440.0]}, index=index)
    weights = pd.DataFrame({"a": [1.0]}, index=index[:1])
    ret = simulate(prices, weights, cost=0.01)
    # 判断日の翌終値で買うので、2日目の上昇は取れない
    assert ret.tolist() == pytest.approx([0.0, -0.01, 1.0, 0.1])


def test_sizing_caps_past_loss():
    ret = pd.Series([-0.5] + [0.0] * 40)
    worst, final = horizon_paths(ret, 20)
    assert worst.tolist() == pytest.approx([-0.5, 0.0])
    assert final.tolist() == pytest.approx([-0.5, 0.0])
    falling = pd.Series(np.full(600, -0.001))
    out = sizing(falling, horizon=300)
    assert out["worst_loss_yen"] == pytest.approx(-100_000, rel=1e-3)


def test_evaluate_runs_and_judges_each_rule():
    table = evaluate(make_prices())
    assert set(table.index) >= {"equal4", "momentum_top2", "nikkei_trend"}
    assert table.drop(index="hold_nikkei")["pass"].isin([True, False]).all()
