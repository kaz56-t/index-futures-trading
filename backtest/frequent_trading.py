#!/usr/bin/env python3
"""Rules that trade more often: daily ETF switching and intraday futures.

Rules and pass criteria are fixed before looking at results; one parameter
set each, no search.

Daily (seven asset-class ETFs, see etf_portfolio): decided at a close,
traded at the next day's close, 0.10% one way. Judged like etf_portfolio.

Intraday (Nikkei 225 futures, 15-minute bars, day session only, flat at the
close, long or short): returns are in basis points of the price. Cost today
is 61 yen one way on a 10 x price contract, about 1 bp; in the past it was
several times that. A rule passes when, at today's cost, all hold:

1. the 90% interval of the mean net return per day is above zero
2. the net mean is positive in both halves of the period
3. the net mean is positive at twice the cost

Usage:
    python3 backtest/frequent_trading.py daily
    python3 backtest/frequent_trading.py intraday
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from etf_portfolio import (  # noqa: E402
    COST,
    COST_STRESS,
    DAYS,
    WARMUP_DAYS,
    load_prices,
    simulate,
    sizing,
    stats,
)
from experiment import (  # noqa: E402
    apply_flat_last_bars,
    daytime_only,
    load_rolls,
    sharpe_gain,
)

from backtest import (  # noqa: E402
    _rsi,
    annual_sharpe,
    load_csv,
    opening_range_breakout,
)

INTRADAY_CSV = "data/225labo/n225_15m.csv"
ROLLS_CSV = "data/225labo/n225_rolls.csv"
COST_YEN = 61.0
MULTIPLIER = 10.0
BLOCK_DAYS = 20
SAMPLES = 2000


# --- daily ETF rules --------------------------------------------------


def daily_weights(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Target weights by decision day; NaN rows mean no trade."""
    n = prices.shape[1]
    average = prices.rolling(200).mean()
    above = prices > average

    trend = above / n

    rsi = prices.apply(lambda p: _rsi(p, 2))
    state = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    state[(rsi > 50) | ~above] = 0.0
    state[(rsi < 10) & above] = 1.0
    dip = state.ffill().fillna(0.0)
    dip = dip.div(dip.sum(axis=1).clip(lower=3), axis=0)

    week = pd.Series(prices.index.to_period("W"), index=prices.index)
    last_of_week = (week != week.shift(-1)).to_numpy(copy=True)
    last_of_week[-1] = False

    def weekly(target: pd.DataFrame) -> pd.DataFrame:
        return target.where(pd.Series(last_of_week, index=target.index), np.nan)

    past_week = prices / prices.shift(5) - 1
    past_month = prices / prices.shift(20) - 1
    losers = (past_week.rank(axis=1, method="first") <= 2) * 0.5
    ranks = past_month.rank(axis=1, method="first", ascending=False)
    winners = ((ranks <= 2) & (past_month > 0)) * 0.5

    def on_change(target: pd.DataFrame) -> pd.DataFrame:
        changed = (target != target.shift(1)).any(axis=1)
        return target.where(changed, np.nan)

    return {
        "daily_trend200": on_change(trend),
        "daily_dip_rsi2": on_change(dip),
        "weekly_losers": weekly(losers),
        "weekly_winners": weekly(winners),
    }


def trades_per_year(weights: pd.DataFrame) -> float:
    target = weights.ffill().fillna(0.0).iloc[WARMUP_DAYS + 25 :]
    return float((target.diff().abs() > 1e-9).to_numpy().sum() / len(target) * DAYS)


def evaluate_daily(prices: pd.DataFrame) -> pd.DataFrame:
    start = WARMUP_DAYS + 25
    base = prices["nikkei"].pct_change().iloc[start:]
    half = len(base) // 2
    rows = {"hold_nikkei": {**stats(base), **sizing(base)}}
    for name, weights in daily_weights(prices).items():
        ret, stressed, free = (
            simulate(prices, weights, c).iloc[start:] for c in (COST, COST_STRESS, 0.0)
        )
        gain = sharpe_gain(ret, base)
        halves = [
            annual_sharpe(ret.iloc[s], DAYS) - annual_sharpe(base.iloc[s], DAYS)
            for s in (slice(None, half), slice(half, None))
        ]
        stress = annual_sharpe(stressed, DAYS) - annual_sharpe(base, DAYS)
        rows[name] = {
            **stats(ret),
            **sizing(ret),
            "trades_per_year": trades_per_year(weights),
            "sharpe_no_cost": annual_sharpe(free, DAYS),
            "gain": gain["gain"],
            "ci_low": gain["ci90_low"],
            "ci_high": gain["ci90_high"],
            "gain_h1": halves[0],
            "gain_h2": halves[1],
            "gain_stress": stress,
            "pass": gain["ci90_low"] > 0 and min(halves) > 0 and stress > 0,
        }
    return pd.DataFrame(rows).T


# --- intraday futures rules -------------------------------------------


def session_table(bars: pd.DataFrame) -> pd.DataFrame:
    """Prices each rule needs, one row per day with a full session."""
    rows = {}
    previous_close = np.nan
    for day, b in bars.groupby(bars.index.date):
        minutes = b.index.hour * 60 + b.index.minute
        noon = b[minutes >= 12 * 60 + 30]
        if len(b) >= 16 and len(noon) >= 4:
            rows[day] = {
                "previous_close": previous_close,
                "open": b.open.iloc[0],
                "after_15m": b.open.iloc[1],
                "after_30m": b.open.iloc[2],
                "noon": noon.open.iloc[0],
                # last two bars: about the final 30 minutes
                "before_30m": b.open.iloc[-2],
                "close": b.close.iloc[-1],
            }
        previous_close = b.close.iloc[-1]
    return pd.DataFrame(rows).T.dropna()


def one_trade_a_day(t: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Gross return (bp) and one-way trades per day.

    A price known at a bar's open is used to trade at a later bar's open,
    except ``morning_follow`` and ``gap_fade``, which decide and trade at
    the same quote (12:30 and 15 minutes after the open).
    """

    def trade(signal: pd.Series, entry: pd.Series) -> pd.DataFrame:
        side = np.sign(signal)
        gross = side * (t["close"] / entry - 1) * 1e4
        return pd.DataFrame({"gross": gross, "sides": 2.0 * side.abs()})

    return {
        # first half hour, with the overnight gap, predicts the last one
        "last_30m": trade(t.after_30m - t.previous_close, t.before_30m),
        "gap_fade": trade(t.previous_close - t.open, t.after_15m),
        "morning_follow": trade(t.noon - t.open, t.noon),
    }


def opening_range(bars: pd.DataFrame) -> pd.DataFrame:
    """The existing 30-minute opening range breakout, in bp per day."""
    target = apply_flat_last_bars(opening_range_breakout(bars, 2), 2)
    held = target.shift(1).fillna(0.0)  # filled at this bar's open
    move = (bars.open.shift(-1) / bars.open - 1) * 1e4
    day = bars.index.date
    frame = pd.DataFrame(
        {"gross": held * move, "sides": held.diff().abs().fillna(0.0)}
    ).fillna(0.0)
    return frame.groupby(day).sum()


def mean_interval(x: pd.Series, seed: int = 0) -> tuple[float, float]:
    values = x.to_numpy()
    n = len(values)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (SAMPLES, -(-n // BLOCK_DAYS)))
    index = (starts[:, :, None] + np.arange(BLOCK_DAYS)) % n
    means = values[index.reshape(SAMPLES, -1)[:, :n]].mean(axis=1)
    low, high = np.percentile(means, [5, 95])
    return float(low), float(high)


def evaluate_intraday(bars: pd.DataFrame, skip_days: set) -> pd.DataFrame:
    bars = daytime_only(bars)
    table = session_table(bars)
    rules = {**one_trade_a_day(table), "opening_range": opening_range(bars)}
    price = table["open"]
    today_cost = COST_YEN / (MULTIPLIER * price.iloc[-1]) * 1e4
    rows = {}
    for name, r in rules.items():
        r = r[r.index.isin(table.index) & ~r.index.isin(list(skip_days))]
        then = r.gross - r.sides * COST_YEN / (MULTIPLIER * price[r.index]) * 1e4
        net = r.gross - r.sides * today_cost
        double = r.gross - 2 * r.sides * today_cost
        low, high = mean_interval(net)
        half = len(net) // 2
        halves = [net.iloc[:half].mean(), net.iloc[half:].mean()]
        recent = net.iloc[-5 * DAYS :]
        rows[name] = {
            "days": len(r),
            "trades_per_day": r.sides.mean() / 2,
            "gross_bp": r.gross.mean(),
            "net_then_bp": then.mean(),
            "net_today_bp": net.mean(),
            "ci_low": low,
            "ci_high": high,
            "net_h1": halves[0],
            "net_h2": halves[1],
            "net_last5y": recent.mean(),
            "net_double_cost": double.mean(),
            "sharpe": annual_sharpe(net, DAYS),
            "sharpe_last5y": annual_sharpe(recent, DAYS),
            "yen_per_year": net.mean() / 1e4 * price.iloc[-1] * MULTIPLIER * DAYS,
            "pass": low > 0 and min(halves) > 0 and double.mean() > 0,
        }
    return pd.DataFrame(rows).T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=["daily", "intraday"])
    args = ap.parse_args()
    if args.kind == "daily":
        table = evaluate_daily(load_prices("broad7"))
    else:
        rolls = {d.date() for d in load_rolls(ROLLS_CSV).index}
        table = evaluate_intraday(load_csv(INTRADAY_CSV), rolls)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.T.map(lambda v: round(v, 3) if isinstance(v, float) else v))


if __name__ == "__main__":
    main()
