"""超簡易モデルの例: 移動平均のゴールデンクロス。

短期移動平均が長期移動平均より上なら買い（+1）、下なら売り（-1）。
allow_short=False のときは下のとき 0（ポジションなし）。
移動平均が計算できない序盤は 0。

backtest/backtest.py の golden_cross() と同じ判断をする。
型（Strategy）に沿った実装例として置いてあるもので、
これ自体が実弾候補という意味ではない（検証では買い持ちに勝てていない）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy


class GoldenCrossStrategy(Strategy):
    name = "golden_cross"
    description = "短期移動平均 > 長期移動平均で買い、逆で売り（またはなし）"

    def __init__(self, fast: int = 5, slow: int = 25,
                 allow_short: bool = True) -> None:
        if fast <= 0 or slow <= 0:
            raise ValueError("fast / slow は正の整数")
        if fast >= slow:
            raise ValueError("fast は slow より小さいこと")
        self.fast = fast
        self.slow = slow
        self.allow_short = allow_short

    def params(self) -> dict:
        return {"fast": self.fast, "slow": self.slow,
                "allow_short": self.allow_short}

    def target_positions(self, bars: pd.DataFrame) -> pd.Series:
        close = bars["close"].astype(float)
        fast_ma = close.rolling(self.fast).mean()
        slow_ma = close.rolling(self.slow).mean()
        target = pd.Series(
            np.where(fast_ma > slow_ma, 1.0,
                     -1.0 if self.allow_short else 0.0),
            index=bars.index)
        target[fast_ma.isna() | slow_ma.isna()] = 0.0
        return target
