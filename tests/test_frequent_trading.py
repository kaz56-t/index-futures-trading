"""日々・分足で売買するルールのテスト。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))
from frequent_trading import (  # noqa: E402
    daily_weights,
    evaluate_daily,
    evaluate_intraday,
    mean_interval,
    one_trade_a_day,
    opening_range,
    session_table,
)


def make_prices(n=700):
    rng = np.random.default_rng(1)
    index = pd.bdate_range("2015-01-01", periods=n)
    steps = rng.normal(0.0004, 0.01, (n, 4)).cumsum(axis=0)
    cols = ["nikkei", "a", "b", "c"]
    return pd.DataFrame(100 * np.exp(steps), index=index, columns=cols)


def make_bars(days=60, drift=10.0):
    frames = []
    for i, d in enumerate(pd.bdate_range("2026-01-05", periods=days)):
        index = pd.date_range(f"{d.date()} 08:45", f"{d.date()} 15:30", freq="15min")
        step = drift if i % 2 else -drift
        opens = 60_000 + step * np.arange(len(index))
        frames.append(
            pd.DataFrame(
                {
                    "open": opens,
                    "high": opens + abs(step),
                    "low": opens - abs(step),
                    "close": opens + step,
                    "volume": 1.0,
                },
                index=index.tz_localize("Asia/Tokyo"),
            )
        )
    return pd.concat(frames)


def test_daily_weights_do_not_look_ahead_and_never_borrow():
    prices = make_prices()
    cut = prices.index[500]
    changed = prices.copy()
    changed.loc[changed.index > cut] *= np.linspace(1, 3, 199)[:, None]
    before, after = daily_weights(prices), daily_weights(changed)
    for name in before:
        pd.testing.assert_frame_equal(before[name].loc[:cut], after[name].loc[:cut])
        assert (before[name].sum(axis=1) <= 1 + 1e-9).all()


def test_one_trade_a_day_direction():
    table = pd.DataFrame(
        {
            "previous_close": [100.0],
            "open": [101.0],
            "after_15m": [102.0],
            "after_30m": [103.0],
            "noon": [104.0],
            "before_30m": [105.0],
            "close": [106.0],
        }
    )
    out = {k: v.gross.iloc[0] for k, v in one_trade_a_day(table).items()}
    assert out["last_30m"] == pytest.approx((106 / 105 - 1) * 1e4)
    assert out["gap_fade"] == pytest.approx(-(106 / 102 - 1) * 1e4)
    assert out["morning_follow"] == pytest.approx((106 / 104 - 1) * 1e4)


def test_session_table_and_opening_range_follow_a_trending_day():
    bars = make_bars()
    table = session_table(bars)
    assert len(table) == 59  # 初日は前日終値がない
    assert (table["close"] != table["open"]).all()
    daily = opening_range(bars)
    assert (daily.gross > 0).all()  # 一方向に動く日は順張りが必ず勝つ
    assert (daily.sides == 2).all()  # 1日1往復、持ち越しなし


def test_mean_interval_contains_mean():
    x = pd.Series(np.random.default_rng(0).normal(1, 1, 500))
    low, high = mean_interval(x)
    assert low < x.mean() < high


def test_evaluations_run():
    assert evaluate_daily(make_prices()).shape[0] == 5
    bars = make_bars()
    skipped = {bars.index[-1].date()}
    out = evaluate_intraday(bars, skipped)
    assert set(out["days"]) == {58}
    assert bool(out.loc["opening_range", "pass"])
