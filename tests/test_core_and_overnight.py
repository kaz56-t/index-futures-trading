"""Core + trend/volatility sizing, and holding only overnight."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))

from experiment import day_night_bars  # noqa: E402

from backtest import (  # noqa: E402
    Config,
    Contract,
    core_plus_trend_vol,
    overnight_only,
    run_backtest,
)

FREE = Contract("free", 1, 1, 0, 0)


def _daily(drift, n=600, seed=0):
    rng = np.random.default_rng(seed)
    close = 20000 * np.exp(np.cumsum(rng.normal(drift, 0.005, n)))
    return pd.DataFrame({"close": close}, index=pd.bdate_range("2020-01-01", periods=n))


def test_core_stays_in_downtrend_and_grows_in_uptrend():
    down = core_plus_trend_vol(_daily(-0.004))
    up = core_plus_trend_vol(_daily(0.004))
    assert (down.iloc[:252] == 0).all()
    assert (down.iloc[300:] == 0.5).all()
    # 0.5% daily is about 8% a year, so size is near 15 / 8.
    assert (up.iloc[300:] >= 1.25).all()
    assert (up.iloc[300:] <= 1.5).all()


@pytest.mark.parametrize("base", [2, 4])
def test_core_target_is_whole_contracts(base):
    contracts = core_plus_trend_vol(_daily(0.0003), base_contracts=base) * base
    assert (contracts == contracts.round()).all()


def test_core_uses_no_future_data():
    df = _daily(0.0003)
    full = core_plus_trend_vol(df)
    for cut in range(500, 545):
        assert core_plus_trend_vol(df.iloc[:cut]).iloc[-1] == full.iloc[cut - 1]


def _two_days():
    stamps = [
        "2026-01-05 08:45",
        "2026-01-05 15:30",
        "2026-01-05 15:45",
        "2026-01-05 17:00",
        "2026-01-06 08:45",
        "2026-01-06 15:45",
    ]
    return pd.DataFrame(
        {
            "open": [100.0, 104, 105, 108, 110, 113],
            "close": [101.0, 104, 105, 109, 111, 113],
        },
        index=pd.DatetimeIndex(stamps).tz_localize("Asia/Tokyo"),
    )


def test_day_night_bars_use_session_open_and_closing_auction():
    bars = day_night_bars(_two_days())
    assert bars["open"].tolist() == [100, 100, 105, 110]
    assert bars["close"].tolist() == [100, 105, 110, 113]


def test_overnight_only_earns_the_night_and_skips_the_day():
    bars = day_night_bars(_two_days())
    res = run_backtest(bars, overnight_only(bars), FREE, Config())
    assert res["position"].tolist() == [0, 0, 1, 0]
    assert res["pnl_yen"].tolist() == [0, 0, 5, 0]
