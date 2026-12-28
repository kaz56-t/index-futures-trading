"""Trade attribution, constant-notional returns and the experiment gates."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))

import experiment  # noqa: E402
from estimate_rolls import estimate_rolls, quarterly_sq_dates  # noqa: E402
from fetch_data import apply_adjustment  # noqa: E402
from trades import extract_trades  # noqa: E402

from backtest import (  # noqa: E402
    CONTRACTS,
    Config,
    Contract,
    metrics,
    rsi_mean_reversion,
    run_backtest,
    volatility_adjusted_long,
)

FREE = Contract("free", 1, 1, 0, 0)
MICRO = CONTRACTS["nikkei225_micro"]


def _random_df(n=300, seed=1, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 20000 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    open_ = np.r_[20000, close[:-1]] * np.exp(rng.normal(0, 0.005, n))
    return pd.DataFrame(
        {"open": open_, "close": close}, index=pd.bdate_range("2020-01-01", periods=n)
    )


def test_exit_gap_belongs_to_the_closed_trade():
    idx = pd.bdate_range("2024-01-01", periods=5)
    prices = [100.0, 100.0, 100.0, 200.0, 200.0]
    df = pd.DataFrame({"open": prices, "close": prices}, index=idx)
    target = pd.Series([1.0, 1.0, 0.0, 0.0, 0.0], index=idx)
    cfg = Config(execution="next_open")
    res = run_backtest(df, target, FREE, cfg)
    trades = extract_trades(res)
    assert trades["pnl_yen"].tolist() == [100]
    assert trades["win"].tolist() == [True]
    assert metrics(res, cfg)["segment_win_rate_pct"] == 100.0


@pytest.mark.parametrize("execution", ["close", "next_open"])
def test_trades_sum_to_engine_total_with_flips_and_resizing(execution):
    df = _random_df()
    rng = np.random.default_rng(2)
    target = pd.Series(rng.integers(-2, 3, len(df)).astype(float), index=df.index)
    cfg = Config(max_target_abs=2.0, execution=execution)
    res = run_backtest(df, target, MICRO, cfg)
    trades = extract_trades(res)
    # Trades are rounded to a yen each.
    assert trades["pnl_yen"].sum() == pytest.approx(
        res["pnl_yen"].sum(), abs=len(trades)
    )


def test_extract_trades_without_positions():
    df = _random_df(5)
    res = run_backtest(df, pd.Series(0.0, index=df.index), MICRO, Config())
    assert extract_trades(res).empty


def test_constant_notional_return_ignores_price_level():
    df = _random_df()
    target = pd.Series(np.tile([1.0, 1.0, -1.0], 100), index=df.index)
    cfg = Config(execution="next_open")
    low = run_backtest(df, target, FREE, cfg)
    high = run_backtest(df * 3, target, FREE, cfg)
    pd.testing.assert_series_equal(low["ret"], high["ret"])
    assert high["pnl_yen"].sum() == pytest.approx(3 * low["pnl_yen"].sum())


def test_constant_notional_charges_cost_relative_to_price():
    df = pd.DataFrame({"close": [10000.0] * 3}, index=pd.bdate_range("2024", periods=3))
    res = run_backtest(df, pd.Series(1.0, index=df.index), MICRO, Config())
    # 61 yen per side at 10 yen/point = 6.1 points.
    assert res["ret"].tolist() == pytest.approx([0.0, -6.1 / 10000, 0.0])


def test_rsi_is_100_when_the_window_has_no_losses():
    df = pd.DataFrame(
        {"close": np.arange(100.0, 130.0)}, index=pd.bdate_range("2024", periods=30)
    )
    assert rsi_mean_reversion(df).iloc[-1] == -1.0
    flat = df.assign(close=100.0)
    assert (rsi_mean_reversion(flat) == 0.0).all()


def test_monthly_sizing_does_not_treat_latest_bar_as_month_end():
    df = _random_df(600, seed=4)
    full = volatility_adjusted_long(df)
    for cut in range(560, 600):
        live = volatility_adjusted_long(df.iloc[:cut])
        assert live.iloc[-1] == full.iloc[cut - 1]


def test_adjustment_scales_all_prices():
    quote = {
        "open": [90.0, None],
        "high": [110.0, 60.0],
        "low": [80.0, 40.0],
        "close": [100.0, 50.0],
        "volume": [1, 2],
    }
    out = apply_adjustment(quote, [50.0, 50.0])
    assert out["open"] == [45.0, None]
    assert out["high"] == [55.0, 60.0]
    assert out["low"] == [40.0, 40.0]
    assert out["close"] == [50.0, 50.0]
    assert out["volume"] == [1, 2]


def test_sharpe_gain_interval():
    days = pd.bdate_range("2015-01-01", periods=2000)
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0.0003, 0.01, 2000), index=days)
    same = experiment.sharpe_gain(base, base)
    assert (same["gain"], same["ci90_low"], same["ci90_high"]) == (0, 0, 0)
    better = experiment.sharpe_gain(base + 0.002, base)
    assert better["ci90_low"] > 0
    noise = pd.Series(rng.normal(0.0003, 0.01, 2000), index=days)
    unclear = experiment.sharpe_gain(noise, base)
    assert unclear["ci90_low"] < 0 < unclear["ci90_high"]


def test_uncorrelated_strategy_can_pass_by_improving_buy_and_hold():
    # Lower Sharpe than buy-and-hold on its own, but independent of it.
    n = 4000
    days = pd.bdate_range("2010-01-01", periods=n)
    rng = np.random.default_rng(5)

    def noise(mean):
        x = rng.normal(0, 0.01, n)
        return pd.DataFrame({"ret": x - x.mean() + mean}, index=days)

    bh, strat = noise(0.0010), noise(0.0008)
    out = experiment.compare_with_bh(strat, bh, slice(0, 1600), [slice(1600, n)])
    assert out["alone"]["ci90_low"] < 0
    assert out["added_to_bh"]["ci90_low"] > 0


def test_walk_forward_selection_uses_only_earlier_bars():
    days = pd.bdate_range("2020-01-01", periods=100)
    targets = [pd.Series(1.0, index=days), pd.Series(-1.0, index=days)]
    wiggle = np.tile([0.001, -0.001], 50)
    # Set 0 wins until bar 70, set 1 afterwards.
    first = np.where(np.arange(100) < 70, 0.01, -0.05) + wiggle
    results = [
        pd.DataFrame({"ret": first}, index=days),
        pd.DataFrame({"ret": -first}, index=days),
    ]
    blocks = [slice(40, 70), slice(70, 90), slice(90, 100)]
    target, chosen = experiment.select_walk_forward(targets, results, blocks)
    assert chosen == [0, 0, 1]
    assert (target.iloc[:89] == 1.0).all()
    # Decided at the close of bar 89, held from bar 90.
    assert target.iloc[89] == -1.0


def _run_spec(tmp_path, **extra):
    idx = pd.DatetimeIndex(
        [
            d + pd.Timedelta(hours=9, minutes=15 * i)
            for d in pd.bdate_range("2024-01-01", periods=60)
            for i in range(8)
        ]
    ).tz_localize("Asia/Tokyo")
    df = _random_df(len(idx))
    df.index = idx
    df["high"] = df[["open", "close"]].max(axis=1)
    df["low"] = df[["open", "close"]].min(axis=1)
    csv = tmp_path / "bars.csv"
    df.rename_axis("timestamp").to_csv(csv)
    spec = {
        "name": "t",
        "data": {"csv": str(csv)},
        "execution": "next_open",
        "split": {"type": "walk_forward", "folds": 3},
        "strategies": [{"name": "donchian", "params_grid": {"lookback": [3, 5]}}],
        **extra,
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    return experiment.run_spec(path, tmp_path / "registry.jsonl")


def test_run_spec_adds_selected_record_and_session_benchmark(tmp_path):
    records = _run_spec(tmp_path, flat_last_bars=2)
    assert len(records) == 3
    assert len(records[-1]["params"]["walk_forward_selected"]) == 3
    for rec in records:
        assert rec["vs_bh"]["added_to_bh"] is not None
        assert set(rec["gates"]) == {
            "oos_pnl_positive",
            "improves_bh",
            "survives_slippage_x2",
        }
        assert rec["session_bh_oos"]["entries"] > 1
        assert rec["bh_oos"]["total_cost_yen"] == 0
    assert "総試行数" in experiment.summary(registry=tmp_path / "registry.jsonl")


def test_run_spec_without_session_flattening_has_no_session_benchmark(tmp_path):
    assert all("session_bh_oos" not in r for r in _run_spec(tmp_path))


@pytest.mark.parametrize("execution", ["close", "next_open"])
def test_roll_gap_is_not_profit_and_costs_a_round_trip(execution):
    # The new contract is 1% lower on bar 2; the market itself does not move.
    idx = pd.bdate_range("2024-01-01", periods=5)
    prices = [10000.0, 10000.0, 9900.0, 9900.0, 9900.0]
    df = pd.DataFrame({"open": prices, "close": prices}, index=idx)
    rolls = pd.Series([-0.01], index=[idx[2]])
    cfg = Config(execution=execution)
    hold = pd.Series(1.0, index=idx)
    res = run_backtest(df, hold, MICRO, cfg, rolls)
    assert res["pnl_yen"].tolist() == pytest.approx([0, -61, -122, 0, 0])
    assert extract_trades(res)["pnl_yen"].tolist() == [-183]
    # Flat over the roll: neither gap nor cost.
    flat = run_backtest(df, hold * 0, MICRO, cfg, rolls)
    assert flat["pnl_yen"].abs().sum() == 0


def test_exit_on_the_roll_bar_pays_no_roll_cost():
    idx = pd.bdate_range("2024-01-01", periods=4)
    prices = [10000.0, 10000.0, 9900.0, 9900.0]
    df = pd.DataFrame({"open": prices, "close": prices}, index=idx)
    target = pd.Series([1.0, 0.0, 0.0, 0.0], index=idx)
    rolls = pd.Series([-0.01], index=[idx[2]])
    res = run_backtest(df, target, MICRO, Config(execution="next_open"), rolls)
    assert res["cost_yen"].tolist() == [0, 61, 61, 0]
    assert extract_trades(res)["pnl_yen"].tolist() == [-122]


def test_roll_gap_lands_on_first_intraday_bar_of_the_day():
    idx = pd.DatetimeIndex(
        ["2024-03-07 09:00", "2024-03-07 15:00", "2024-03-08 09:00", "2024-03-08 15:00"]
    ).tz_localize("Asia/Tokyo")
    prices = [10000.0, 10000.0, 9900.0, 9900.0]
    df = pd.DataFrame({"open": prices, "close": prices}, index=idx)
    rolls = pd.Series([-0.01], index=[pd.Timestamp("2024-03-08")])
    res = run_backtest(df, pd.Series(1.0, index=idx), FREE, Config(), rolls)
    assert res["pnl_yen"].abs().max() == pytest.approx(0)


def test_estimate_rolls_recovers_known_gap():
    days = pd.bdate_range("2024-01-01", "2024-07-31")
    index = pd.Series(np.linspace(30000, 40000, len(days)), index=days)
    march, june = quarterly_sq_dates(days[0], days[-1])
    assert (march, june) == (pd.Timestamp("2024-03-08"), pd.Timestamp("2024-06-14"))
    futures = index.where(index.index < march, index * 0.993)
    rolls = estimate_rolls(futures, index)
    assert rolls[march] == pytest.approx(-0.007)
    assert rolls[june] == pytest.approx(0)
