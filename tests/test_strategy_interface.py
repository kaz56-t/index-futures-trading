"""戦略の型（strategies/）の動作確認。

pytest でも、`python3 tests/test_strategy_interface.py` でも実行できる。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))
from backtest import golden_cross  # noqa: E402
from strategies import GoldenCrossStrategy, Strategy  # noqa: E402


def _df(n=120):
    idx = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(
        np.random.default_rng(3).normal(0.001, 0.01, n)))
    return pd.DataFrame({"close": close}, index=idx)


def test_golden_cross_matches_backtest_prototype():
    df = _df()
    for allow_short in (True, False):
        strategy = GoldenCrossStrategy(fast=5, slow=25,
                                       allow_short=allow_short)
        got = strategy.checked_target_positions(df)
        want = golden_cross(df, fast=5, slow=25, allow_short=allow_short)
        pd.testing.assert_series_equal(got, want.astype(float))
        assert strategy.params() == {"fast": 5, "slow": 25,
                                     "allow_short": allow_short}


def test_warmup_flat_and_values():
    df = _df()
    target = GoldenCrossStrategy().checked_target_positions(df)
    assert set(target.unique()) <= {-1.0, 0.0, 1.0}
    assert (target.iloc[:24] == 0).all()


def test_latest_target_for_live_use():
    df = _df()
    strategy = GoldenCrossStrategy()
    assert strategy.latest_target(df) == \
        strategy.checked_target_positions(df).iloc[-1]
    # バーを1本ずつ増やしても、最後の判断は系列計算と一致する
    for end in (30, 60, 120):
        assert strategy.latest_target(df.iloc[:end]) == \
            strategy.checked_target_positions(df).iloc[end - 1]


def test_invalid_params_rejected():
    for kwargs in ({"fast": 25, "slow": 25}, {"fast": 0}, {"slow": -1}):
        try:
            GoldenCrossStrategy(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"should reject {kwargs}")


def test_contract_violations_detected():
    df = _df()

    class BadValues(Strategy):
        name = "bad_values"

        def target_positions(self, bars):
            return pd.Series(2.0, index=bars.index)

    class BadIndex(Strategy):
        name = "bad_index"

        def target_positions(self, bars):
            return pd.Series(0.0, index=range(len(bars)))

    for strategy in (BadValues(), BadIndex()):
        try:
            strategy.checked_target_positions(df)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"should reject {strategy.name}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok: {name}")
    print("all tests passed")
