#!/usr/bin/env python3
"""Technical rules on intraday bars, positions carried until the signal changes.

Settings are the textbook ones counted in bars, one per rule, fixed before
seeing results. Decided at a bar's close, filled at the next bar's open,
night sessions, weekends and contract rolls included. The benchmark is
holding the same thing all the time.

- futures: Nikkei 225, 15-minute (main test) and 60-minute bars since 2001,
  long/cash and long/short, at today's cost (61 yen on 10 x price, about
  1 bp one way, also charged on rolls). ``cost_then`` uses 61 yen at the
  price of the time.
- etf: eleven Tokyo ETFs, 60-minute bars for three years, long/cash,
  0.05% one way. Too short and one-sided to decide alone.

A rule passes when the Sharpe gain over holding has a 90% interval above
zero, is positive in both halves, and stays positive at twice the cost.

Usage:
    python3 backtest/intraday_carry.py 15m|60m|etf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import load_rolls, sharpe_gain  # noqa: E402
from frequent_trading import COST_YEN, MULTIPLIER, ROLLS_CSV  # noqa: E402
from technical_etf import (  # noqa: E402
    DAYS,
    INTRADAY,
    INTRADAY_COST,
    average_gain,
    intraday_bars,
    pooled_interval,
    rsi_long,
)

from backtest import (  # noqa: E402
    Config,
    Contract,
    annual_sharpe,
    donchian,
    golden_cross,
    load_csv,
    run_backtest,
)

LONG_CASH = {
    "golden_cross_25_75": lambda d: golden_cross(d, 25, 75, allow_short=False),
    "donchian_20": lambda d: donchian(d, 20, allow_short=False),
    "rsi14_30_70": rsi_long,
}
LONG_SHORT = {
    "golden_cross_25_75": lambda d: golden_cross(d, 25, 75),
    "donchian_20": lambda d: donchian(d, 20),
    "rsi14_30_70": lambda d: 2 * rsi_long(d) - 1,
}
FREE = Contract("free", 1.0, 1.0, commission_yen=0.0, slippage_ticks=0.0)
ONE_POINT = Contract("unit", 1.0, 1.0, commission_yen=1.0, slippage_ticks=0.0)


def trading_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Night bars belong to the next day that has a day session."""
    local = index.tz_localize(None)
    days = local.normalize()
    is_day = (local.hour >= 9) & (local.hour < 15)
    sessions = days[is_day].unique()
    wanted = days + pd.to_timedelta((local.hour >= 16).astype(int), unit="D")
    position = sessions.searchsorted(wanted).clip(max=len(sessions) - 1)
    return sessions[position]


def daily(
    bars: pd.DataFrame, target: pd.Series, rolls: pd.Series | None = None
) -> pd.DataFrame:
    """Per trading day: return before cost, sides traded, sides / price."""
    cfg = Config(execution="next_open")
    free = run_backtest(bars, target, FREE, cfg, rolls)
    unit = run_backtest(bars, target, ONE_POINT, cfg, rolls)
    out = pd.DataFrame({"ret": free["ret"], "sides_per_price": free.ret - unit.ret})
    out["sides"] = out.sides_per_price * bars["close"].shift(1).bfill()
    out["invested"] = free["position"].abs() / len(bars)
    return out.groupby(trading_dates(bars.index)).sum()


def evaluate_futures(bars: pd.DataFrame, rolls: pd.Series) -> pd.DataFrame:
    cost = COST_YEN / (MULTIPLIER * bars.close.iloc[-1])
    hold = daily(bars, pd.Series(1.0, index=bars.index), rolls)
    base = hold.ret - hold.sides * cost
    base_then = hold.ret - hold.sides_per_price * COST_YEN / MULTIPLIER
    half = len(base) // 2
    recent = slice(-5 * DAYS, None)

    def describe(r: pd.DataFrame, net: pd.Series) -> dict:
        curve = net.cumsum()
        return {
            "ret_per_year": net.mean() * DAYS,
            "sharpe": annual_sharpe(net, DAYS),
            "sharpe_no_cost": annual_sharpe(r.ret, DAYS),
            "sharpe_last5y": annual_sharpe(net.iloc[recent], DAYS),
            # at constant notional, so a plain sum rather than compounding
            "max_dd": (curve - curve.cummax().clip(lower=0)).min(),
            "round_trips_per_year": r.sides.mean() * DAYS / 2,
            "invested": r.invested.sum(),
        }

    rows = {"hold": describe(hold, base)}
    for side, rules in (("long", LONG_CASH), ("both", LONG_SHORT)):
        for name, rule in rules.items():
            r = daily(bars, rule(bars), rolls)
            net = r.ret - r.sides * cost
            then = r.ret - r.sides_per_price * COST_YEN / MULTIPLIER
            double = r.ret - 2 * r.sides * cost
            gain = sharpe_gain(net, base)
            halves = [
                annual_sharpe(net.iloc[s], DAYS) - annual_sharpe(base.iloc[s], DAYS)
                for s in (slice(None, half), slice(half, None))
            ]
            stress = annual_sharpe(double, DAYS) - annual_sharpe(base, DAYS)
            rows[f"{side}:{name}"] = {
                **describe(r, net),
                "gain": gain["gain"],
                "ci_low": gain["ci90_low"],
                "ci_high": gain["ci90_high"],
                "gain_h1": halves[0],
                "gain_h2": halves[1],
                "gain_double_cost": stress,
                "gain_cost_then": annual_sharpe(then, DAYS)
                - annual_sharpe(base_then, DAYS),
                "pass": min(gain["ci90_low"], *halves, stress) > 0,
            }
    return pd.DataFrame(rows).T


def evaluate_etfs(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    def table(parts: dict[str, pd.DataFrame], cost: float) -> pd.DataFrame:
        return pd.DataFrame({a: p.ret - p.sides * cost for a, p in parts.items()})

    ones = {a: daily(b, pd.Series(1.0, index=b.index)) for a, b in data.items()}
    hold = table(ones, INTRADAY_COST)
    half = len(hold) // 2
    rows = {}
    for name, rule in LONG_CASH.items():
        parts = {a: daily(b, rule(b)) for a, b in data.items()}
        net = table(parts, INTRADAY_COST)
        r, h = net.to_numpy(), hold.to_numpy()
        double = table(parts, 2 * INTRADAY_COST).to_numpy()
        low, high = pooled_interval(r, h)
        gains = {
            a: annual_sharpe(net[a].dropna(), DAYS)
            - annual_sharpe(hold[a].dropna(), DAYS)
            for a in data
        }
        halves = [average_gain(r[:half], h[:half]), average_gain(r[half:], h[half:])]
        rows[name] = {
            "days": len(net),
            "sharpe": np.mean([annual_sharpe(net[a].dropna(), DAYS) for a in data]),
            "hold_sharpe": np.mean(
                [annual_sharpe(hold[a].dropna(), DAYS) for a in data]
            ),
            "round_trips_per_year": np.mean([p.sides.mean() for p in parts.values()])
            * DAYS
            / 2,
            "gain": average_gain(r, h),
            "ci_low": low,
            "ci_high": high,
            "gain_h1": halves[0],
            "gain_h2": halves[1],
            "gain_no_cost": average_gain(table(parts, 0.0).to_numpy(), h),
            "gain_double_cost": average_gain(double, h),
            "assets_better": ", ".join(a for a, g in gains.items() if g > 0),
            "pass": min(low, *halves, average_gain(double, h)) > 0,
        }
    return pd.DataFrame(rows).T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=["15m", "60m", "etf"])
    kind = ap.parse_args().kind
    if kind == "etf":
        table = evaluate_etfs({a: intraday_bars(t, "60m") for a, t in INTRADAY.items()})
    else:
        bars = load_csv(f"data/225labo/n225_{kind}.csv")
        table = evaluate_futures(bars, load_rolls(ROLLS_CSV))
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(table.T.map(lambda v: round(v, 3) if isinstance(v, float) else v))


if __name__ == "__main__":
    main()
