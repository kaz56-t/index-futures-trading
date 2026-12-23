import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))
from backtest import (
    golden_cross_trend_filter,
    ma_trend_long,
    ma_trend_vol_filter,
    rsi_dip_buy_trend,
)


def _df():
    idx = pd.bdate_range("2020-01-01", periods=600)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.0005, 0.01, 600)))
    return pd.DataFrame({"close": close}, index=idx)


def test_long_only_and_warmup_flat():
    df = _df()
    for sig in (
        ma_trend_long(df),
        golden_cross_trend_filter(df),
        rsi_dip_buy_trend(df),
        ma_trend_vol_filter(df),
    ):
        assert set(sig.unique()) <= {0.0, 1.0}
        assert (sig.iloc[:100] == 0).all()
