"""Intraday strategies and session handling for the experiment loop."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))

from experiment import apply_flat_last_bars, daytime_only  # noqa: E402

from backtest import (  # noqa: E402
    load_csv,
    opening_range_breakout,
    vwap_deviation,
)


def _intraday_df(closes, start="2026-01-05 09:00", freq="5min", volumes=None):
    idx = pd.date_range(start, periods=len(closes), freq=freq, tz="Asia/Tokyo")
    close = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 5,
            "low": close - 5,
            "close": close,
            "volume": volumes if volumes is not None else [100.0] * len(closes),
        },
        index=idx,
    )


def test_vwap_deviation_enters_below_band_and_exits_at_vwap():
    # Flat at 10000, dip to 9900 (1% below VWAP), recover through VWAP.
    df = _intraday_df([10000] * 10 + [9900, 9950, 10050])
    sig = vwap_deviation(df, band_pct=0.15)
    assert sig.iloc[10] == 1.0  # dip bar: long
    assert sig.iloc[-1] == 0.0  # back above VWAP: flat


def test_vwap_deviation_shorts_above_band():
    df = _intraday_df([10000] * 10 + [10100, 10050, 9950])
    sig = vwap_deviation(df, band_pct=0.15)
    assert sig.iloc[10] == -1.0
    assert sig.iloc[-1] == 0.0


def test_vwap_deviation_resets_next_day():
    day1 = _intraday_df([10000] * 10 + [9900])
    day2 = _intraday_df([9900, 9900], start="2026-01-06 09:00")
    df = pd.concat([day1, day2])
    sig = vwap_deviation(df, band_pct=0.15)
    assert sig.iloc[10] == 1.0
    assert sig.iloc[11] == 0.0  # new session: no carry-over


def test_opening_range_breakout_waits_for_range_then_breaks():
    # First 6 bars range 9995-10005 (high/low are close +/- 5).
    df = _intraday_df([10000] * 6 + [10020, 10030, 9980])
    sig = opening_range_breakout(df, range_bars=6)
    assert (sig.iloc[:6] == 0.0).all()
    assert sig.iloc[6] == 1.0  # close above range high
    assert sig.iloc[8] == -1.0  # close below range low: flip


def test_daytime_only_drops_night_bars():
    idx = pd.date_range("2026-01-05 08:30", periods=200, freq="5min", tz="Asia/Tokyo")
    df = pd.DataFrame({"close": 10000.0}, index=idx)
    day = daytime_only(df)
    times = day.index.strftime("%H:%M")
    assert times.min() == "08:45"
    assert times.max() == "15:40"


def test_apply_flat_last_bars_zeroes_session_end_each_date():
    # Session end differs by era; flattening must follow each date's
    # last bars, not a fixed clock time.
    day1 = pd.date_range("2005-01-04 14:50", periods=5, freq="5min", tz="Asia/Tokyo")
    day2 = pd.date_range("2026-01-05 15:20", periods=5, freq="5min", tz="Asia/Tokyo")
    target = pd.Series(1.0, index=day1.append(day2))
    flat = apply_flat_last_bars(target, 2)
    assert flat.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]


def test_load_csv_accepts_timestamp_column(tmp_path):
    path = tmp_path / "bars.csv"
    path.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2026-01-05T09:00:00+09:00,100,110,90,105,10\n"
        "2026-01-05T09:05:00+09:00,105,115,95,110,20\n"
    )
    df = load_csv(path)
    assert len(df) == 2
    assert df["close"].iloc[-1] == 110
