"""Volatility-adjusted sizing: engine multiples and strategy behaviour."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))

from backtest import (  # noqa: E402
    CONTRACTS,
    Config,
    run_backtest,
    volatility_adjusted_long,
)


def _df(closes):
    idx = pd.bdate_range("2020-01-01", periods=len(closes))
    return pd.DataFrame({"close": closes}, index=idx)


def test_engine_scales_pnl_and_costs_with_contract_count():
    df = _df([100.0, 110.0, 110.0, 100.0])
    contract = CONTRACTS["nikkei225_micro"]  # 10 yen/pt, 61 yen/side
    cfg = Config(contracts=2, max_target_abs=2.0)
    # Hold 2x base (=4 contracts) from bar 1, then flat from bar 3.
    target = pd.Series([2.0, 2.0, 0.0, 0.0], index=df.index)
    res = run_backtest(df, target, contract, cfg)
    assert res["position"].tolist() == [0.0, 2.0, 2.0, 0.0]
    # Bar1: +10pt * 10yen * 4 contracts - entry cost 4*61.
    assert res["pnl_yen"].iloc[1] == 400 - 244
    # Bar3: exit cost 4*61, no price move while held.
    assert res["pnl_yen"].iloc[3] == -244
    assert res["cost_yen"].sum() == 488


def test_engine_default_cap_keeps_unit_positions():
    df = _df([100.0, 101.0, 102.0])
    target = pd.Series([5.0, 5.0, 5.0], index=df.index)
    res = run_backtest(df, target, CONTRACTS["nikkei225_micro"], Config())
    assert res["position"].max() == 1.0


def _regime_df():
    rng = np.random.default_rng(3)
    calm = rng.normal(0, 0.003, 400)
    wild = rng.normal(0, 0.03, 200)
    calm2 = rng.normal(0, 0.003, 200)
    rets = np.concatenate([calm, wild, calm2])
    close = 50000 * np.exp(np.cumsum(rets))
    return _df(close)


def test_sizing_cuts_contracts_in_wild_period():
    df = _regime_df()
    target = volatility_adjusted_long(
        df, vol_window=20, exponent=1.0, base_contracts=2, rebalance="daily"
    )
    contracts = target * 2
    # Integer contract counts within [0, 4].
    assert set(contracts.dropna().unique()) <= {0.0, 1.0, 2.0, 3.0, 4.0}
    calm_avg = contracts.iloc[300:400].mean()
    # Early in the wild regime, before the trailing-median reference
    # adapts upward to the new volatility level.
    wild_avg = contracts.iloc[430:500].mean()
    assert wild_avg < calm_avg
    assert wild_avg <= 1.0


def test_sizing_uses_no_future_data():
    df = _regime_df()
    full = volatility_adjusted_long(df, rebalance="daily")
    cut = 550
    partial = volatility_adjusted_long(df.iloc[:cut], rebalance="daily")
    pd.testing.assert_series_equal(full.iloc[:cut], partial)


def test_monthly_rebalance_only_changes_at_month_ends():
    df = _regime_df()
    target = volatility_adjusted_long(df, rebalance="monthly")
    changed = target[target != target.shift(1)].index
    # A change decided at a month-end close shows up in the target
    # series on that month-end bar itself (engine shifts it to t+1).
    month = pd.Series(df.index.to_period("M"), index=df.index)
    month_ends = set(df.index[month != month.shift(-1)])
    assert all(d in month_ends or d == df.index[0] for d in changed)


def test_next_open_execution_gap_belongs_to_old_position():
    idx = pd.bdate_range("2020-01-01", periods=4)
    df = pd.DataFrame(
        {
            "open": [100.0, 105.0, 120.0, 110.0],
            "close": [100.0, 110.0, 110.0, 110.0],
        },
        index=idx,
    )
    contract = CONTRACTS["nikkei225_micro"]  # 10 yen/pt, 61 yen/side
    cfg = Config(contracts=1, execution="next_open")
    # Long decided at close 0, flat decided at close 2.
    target = pd.Series([1.0, 1.0, 0.0, 0.0], index=idx)
    res = run_backtest(df, target, contract, cfg)
    # Bar1: filled at open 105, earns open->close +5pt, entry cost 61.
    assert res["pnl_yen"].iloc[1] == 50 - 61
    # Bar2: gap 110->120 and open->close -10 cancel out, no cost.
    assert res["pnl_yen"].iloc[2] == 0
    # Bar3: exit filled at open 110; gap 110->110 is zero, exit cost 61.
    assert res["pnl_yen"].iloc[3] == -61


def test_next_open_requires_open_column():
    df = _df([100.0, 101.0])
    target = pd.Series([1.0, 1.0], index=df.index)
    try:
        run_backtest(
            df,
            target,
            CONTRACTS["nikkei225_micro"],
            Config(execution="next_open"),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError without open column")
