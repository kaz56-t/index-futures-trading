"""ETFへのテクニカル手法の検証コードのテスト。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))
from technical_etf import (  # noqa: E402
    DAILY_RULES,
    INTRADAY_RULES,
    evaluate_daily,
    evaluate_intraday,
    intraday_daily,
    rsi_long,
    rule_returns,
)


def make_prices(n=700, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2015-01-01", periods=n)
    steps = rng.normal(0.0004, 0.01, (n, 3)).cumsum(axis=0)
    return pd.DataFrame(100 * np.exp(steps), index=index, columns=["a", "b", "c"])


def make_bars(days=40, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.DatetimeIndex(
        [
            d + pd.Timedelta(hours=h)
            for d in pd.bdate_range("2026-01-05", periods=days)
            for h in range(9, 16)
        ]
    ).tz_localize("Asia/Tokyo")
    close = 1000 * np.exp(rng.normal(0, 0.003, len(index)).cumsum())
    opens = np.r_[1000, close[:-1]]
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, close),
            "low": np.minimum(opens, close),
            "close": close,
            "volume": 1.0,
        },
        index=index,
    )


def test_rsi_long_holds_from_oversold_to_overbought():
    path = np.r_[np.full(20, 100.0), 100 - np.arange(1, 16), 85 + np.arange(1, 30)]
    state = rsi_long(pd.DataFrame({"close": path + np.tile([0, 0.1], 32)}))
    assert set(state) == {0.0, 1.0}
    assert state.iloc[34] == 1.0  # 下げ続けた後は保有
    assert state.iloc[-1] == 0.0  # 上げ続けた後は手仕舞い


@pytest.mark.parametrize("name", DAILY_RULES)
def test_daily_rules_are_long_only_and_do_not_look_ahead(name):
    price = make_prices()["a"]
    changed = price.copy()
    changed.iloc[500:] *= np.linspace(1, 3, 200)
    rule = DAILY_RULES[name]
    before, after = rule(price.to_frame("close")), rule(changed.to_frame("close"))
    pd.testing.assert_series_equal(before.iloc[:500], after.iloc[:500])
    assert set(before) <= {0.0, 1.0}


def test_rule_returns_match_holding_when_always_long():
    price = make_prices()["a"]
    ret = rule_returns(price, lambda d: pd.Series(1.0, index=d.index), 0.0)
    hold = price.pct_change()
    # 判断の翌日の終値で買うので、2日目までは0
    assert ret.iloc[2:].tolist() == pytest.approx(hold.iloc[2:].tolist())


@pytest.mark.parametrize("name", INTRADAY_RULES["60m"])
def test_intraday_rules_never_hold_overnight(name):
    bars = make_bars()
    base = intraday_daily(bars, INTRADAY_RULES["60m"][name])
    jumped = bars.copy()
    # 夜間だけ価格が動いても、日中の成績は最終バー以外から決まる
    last = jumped.index.hour == 15
    jumped.loc[last, "close"] *= 1.001
    held = intraday_daily(jumped, INTRADAY_RULES["60m"][name])
    assert (base.sides % 2 == 0).all()
    assert (held.sides % 2 == 0).all()


def test_evaluations_run():
    summary, detail = evaluate_daily(make_prices())
    assert summary["pass"].isin([True, False]).all()
    assert len(detail) == 5 * 3
    data = {"x": make_bars(seed=1), "y": make_bars(seed=2)}
    out = evaluate_intraday(data, "60m")
    assert set(out.index) == set(INTRADAY_RULES["60m"])
