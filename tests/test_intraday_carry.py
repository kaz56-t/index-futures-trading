"""分足で判断し、持ち越す検証のテスト。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))
from intraday_carry import (  # noqa: E402
    LONG_CASH,
    LONG_SHORT,
    daily,
    evaluate_etfs,
    evaluate_futures,
    trading_dates,
)


def make_bars(days=80, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.DatetimeIndex(
        [
            d + pd.Timedelta(hours=h)
            for d in pd.bdate_range("2026-01-05", periods=days)
            for h in range(9, 16)
        ]
    ).tz_localize("Asia/Tokyo")
    close = 50_000 * np.exp(rng.normal(0, 0.003, len(index)).cumsum())
    # 寄り付きは前のバーの終値から離れる（夜間の値動き）
    opens = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.002, len(index)))
    return pd.DataFrame({"open": opens, "close": close}, index=index)


def test_night_session_belongs_to_next_trading_day():
    times = ["2026-12-04 10:00", "2026-12-04 17:00", "2026-12-05 02:00"]
    times += ["2026-12-07 02:00", "2026-12-07 09:00"]
    out = trading_dates(pd.DatetimeIndex(times).tz_localize("Asia/Tokyo"))
    assert [d.day for d in out] == [4, 7, 7, 7, 7]


def test_holding_earns_overnight_moves():
    bars = make_bars()
    out = daily(bars, pd.Series(1.0, index=bars.index))
    expected = bars.close.iloc[-1] - bars.open.iloc[1]
    steps = out.ret.sum()
    assert steps == pytest.approx(np.log(expected / bars.open.iloc[1] + 1), abs=0.02)
    assert out.sides.sum() == pytest.approx(1.0)
    assert out.invested.sum() == pytest.approx(1 - 1 / len(bars))


def test_roll_gap_is_removed_and_costs_a_round_trip():
    bars = make_bars()
    day = bars.index[70].normalize().tz_localize(None)
    jumped = bars.copy()
    jumped.loc[jumped.index.tz_localize(None) >= day] *= 1.02
    ones = pd.Series(1.0, index=bars.index)
    plain = daily(bars, ones)
    fixed = daily(jumped, ones, pd.Series({day: 0.02}))
    assert fixed.ret.sum() == pytest.approx(plain.ret.sum(), abs=1e-3)
    assert fixed.sides.sum() == pytest.approx(plain.sides.sum() + 2, abs=0.01)


@pytest.mark.parametrize("rules", [LONG_CASH, LONG_SHORT])
def test_rules_do_not_look_ahead(rules):
    bars = make_bars()
    changed = bars.copy()
    changed.iloc[300:] *= np.linspace(1, 2, len(bars) - 300)[:, None]
    low = 0 if rules is LONG_CASH else -1
    for rule in rules.values():
        before, after = rule(bars), rule(changed)
        assert before.iloc[:300].tolist() == after.iloc[:300].tolist()
        assert before.between(low, 1).all()


def test_evaluations_run():
    rolls = pd.Series({pd.Timestamp("2026-03-13"): 0.001})
    table = evaluate_futures(make_bars(), rolls)
    assert len(table) == 1 + 6
    out = evaluate_etfs({"x": make_bars(seed=1), "y": make_bars(seed=2)})
    assert set(out.index) == set(LONG_CASH)
