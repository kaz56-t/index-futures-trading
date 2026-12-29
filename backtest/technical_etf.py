#!/usr/bin/env python3
"""Textbook technical rules applied to each ETF on its own. Long or cash.

Settings are the common ones, one per rule, fixed before seeing results.
With many assets some will look good by luck, so a rule is judged on all
assets together, not on its best one.

Daily: decided at a close, traded at the next close, 0.10% one way,
compared with holding the same asset. A rule passes when all hold:
1. 90% interval of the average Sharpe gain (same days drawn for every
   asset) is above zero
2. the average gain is positive in both halves
3. the gain is positive in at least two thirds of the assets
4. the average gain is positive at three times the cost
``proxy`` uses US ETFs in yen since 2007, ``tokyo`` the Tokyo ETFs that
have data since 2010.

Intraday: Tokyo ETFs from Yahoo (60-minute bars for three years, 15-minute
bars for about three months), decided at a bar's close, filled at the next
open, flat before the close, 0.05% one way (an assumption). Passes when the
average net return per day over all ETFs has a 90% interval above zero, is
positive in both halves and at twice the cost. 15-minute results cover too
few days to judge.

Usage:
    python3 backtest/technical_etf.py proxy|tokyo|60m|15m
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
    DATA_DIR,
    DAYS,
    drop_bad_ticks,
    load_prices,
    simulate,
    stats,
)
from experiment import apply_flat_last_bars  # noqa: E402
from fetch_data import fix_split_jumps  # noqa: E402
from frequent_trading import mean_interval  # noqa: E402

from backtest import (  # noqa: E402
    _rsi,
    annual_sharpe,
    donchian,
    golden_cross,
    ma_trend_long,
    opening_range_breakout,
    vwap_deviation,
)

TOKYO = {
    "nikkei": "1330.T",
    "topix": "1308.T",
    "us_stock": "1557.T",
    "emerging": "1681.T",
    "gold": "1540.T",
    "oil": "1671.T",
}
INTRADAY = {
    **TOKYO,
    "nikkei_1321": "1321.T",
    "topix_1306": "1306.T",
    "us_reit": "1659.T",
    "us_bond": "1656.T",
    "semi": "2243.T",
}
WARMUP = 200
BLOCK = 60
SAMPLES = 2000
INTRADAY_COST = 0.0005


def rsi_long(df: pd.DataFrame, low: float = 30, high: float = 70) -> pd.Series:
    """Buy when RSI(14) falls below ``low``, sell when it rises above ``high``."""
    rsi = _rsi(df["close"].astype(float), 14)
    state = pd.Series(np.nan, index=df.index)
    state[rsi < low] = 1.0
    state[rsi > high] = 0.0
    return state.ffill().fillna(0.0)


DAILY_RULES = {
    "ma200": lambda d: ma_trend_long(d, 200),
    "golden_cross_25_75": lambda d: golden_cross(d, 25, 75, allow_short=False),
    "donchian_20": lambda d: donchian(d, 20, allow_short=False),
    "rsi14_30_70": rsi_long,
}
# parameters count bars: about 7 hourly or 22 quarter-hour bars a day
INTRADAY_RULES = {
    "60m": {
        "opening_range": lambda d: opening_range_breakout(d, 1, allow_short=False),
        "donchian": lambda d: donchian(d, 7, allow_short=False),
        "golden_cross": lambda d: golden_cross(d, 3, 14, allow_short=False),
        "rsi14_30_70": rsi_long,
        "vwap": lambda d: vwap_deviation(d, 0.3, allow_short=False),
    },
    "15m": {
        "opening_range": lambda d: opening_range_breakout(d, 2, allow_short=False),
        "donchian": lambda d: donchian(d, 16, allow_short=False),
        "golden_cross": lambda d: golden_cross(d, 4, 16, allow_short=False),
        "rsi14_30_70": rsi_long,
        "vwap": lambda d: vwap_deviation(d, 0.2, allow_short=False),
    },
}


def tokyo_close(ticker: str) -> pd.Series:
    path = DATA_DIR / f"{ticker}.csv"
    close = pd.read_csv(path, parse_dates=["date"], index_col="date").close.dropna()
    # one-day quotes off by 100x first, then real splits
    return fix_split_jumps(drop_bad_ticks(close, 0.6))


def daily_prices(kind: str) -> pd.DataFrame:
    if kind == "tokyo":
        prices = {a: tokyo_close(t) for a, t in TOKYO.items()}
        return pd.DataFrame(prices).ffill(limit=5).dropna()
    broad = load_prices("broad7")
    return broad.join(load_prices("named4")["semi"]).join(
        tokyo_close(TOKYO["topix"]).rename("topix"), how="left"
    )


def rule_returns(price: pd.Series, rule, cost: float) -> pd.Series:
    frame = price.to_frame("close")
    target = rule(frame)
    trades = target.where(target != target.shift(1)).to_frame("close")
    return simulate(frame, trades, cost)


def average_gain(rule: np.ndarray, hold: np.ndarray) -> float:
    """Mean over assets of the Sharpe gain, each on the days it has data."""

    def sharpe(x: np.ndarray) -> np.ndarray:
        sd = np.nanstd(x, axis=0, ddof=1)
        # never invested: zero, as in annual_sharpe
        return np.nanmean(x, axis=0) / np.where(sd > 0, sd, np.inf) * DAYS**0.5

    return float(np.mean(sharpe(rule) - sharpe(hold)))


def pooled_interval(
    rule: np.ndarray, hold: np.ndarray, seed: int = 0
) -> tuple[float, float]:
    n = len(rule)
    rng = np.random.default_rng(seed)
    draws = []
    for starts in rng.integers(0, n, (SAMPLES, -(-n // BLOCK))):
        i = ((starts[:, None] + np.arange(BLOCK)) % n).ravel()[:n]
        draws.append(average_gain(rule[i], hold[i]))
    low, high = np.percentile(draws, [5, 95])
    return float(low), float(high)


def evaluate_daily(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summary per rule, and the detail per asset."""

    def table(rule, cost: float) -> pd.DataFrame:
        # rows before an asset has its warm-up are left out of its statistics
        out = {}
        for asset in prices:
            price = prices[asset].dropna()
            out[asset] = rule_returns(price, rule, cost).iloc[WARMUP:]
        return pd.DataFrame(out).reindex(prices.index[WARMUP:])

    hold = pd.DataFrame(
        {a: prices[a].dropna().pct_change().iloc[WARMUP:] for a in prices}
    ).reindex(prices.index[WARMUP:])
    half = len(hold) // 2
    summary, detail = {}, {}
    for asset in prices:
        s = stats(hold[asset].dropna())
        detail["hold", asset] = {k: s[k] for k in ("cagr", "sharpe", "max_dd")}
    for name, rule in DAILY_RULES.items():
        ret = table(rule, COST)
        stressed = table(rule, COST_STRESS)
        gains = {}
        for asset in prices:
            s = stats(ret[asset].dropna())
            gains[asset] = s["sharpe"] - detail["hold", asset]["sharpe"]
            detail[name, asset] = {
                **{k: s[k] for k in ("cagr", "sharpe", "max_dd")},
                "gain": gains[asset],
            }
        r, h = ret.to_numpy(), hold.to_numpy()
        low, high = pooled_interval(r, h)
        row = {
            "gain": average_gain(r, h),
            "ci_low": low,
            "ci_high": high,
            "gain_h1": average_gain(r[:half], h[:half]),
            "gain_h2": average_gain(r[half:], h[half:]),
            "gain_stress": average_gain(stressed.to_numpy(), h),
            "assets_better": sum(g > 0 for g in gains.values()),
            "assets": len(gains),
        }
        row["pass"] = (
            min(low, row["gain_h1"], row["gain_h2"], row["gain_stress"]) > 0
            and row["assets_better"] >= len(gains) * 2 / 3
        )
        summary[name] = row
    return pd.DataFrame(summary).T, pd.DataFrame(detail).T


def intraday_bars(ticker: str, interval: str) -> pd.DataFrame:
    """Cleaned bars without the closing auction (stamped 15:30)."""
    path = DATA_DIR / "intraday" / f"{ticker}_{interval}.csv"
    bars = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    ratio = fix_split_jumps(bars.close) / bars.close
    for column in ("open", "high", "low", "close"):
        bars[column] = bars[column] * ratio
    good = drop_bad_ticks(bars.close, 0.1).index.intersection(
        drop_bad_ticks(bars.open, 0.1).index
    )
    bars = bars.loc[good]
    minutes = bars.index.hour * 60 + bars.index.minute
    return bars[minutes < 15 * 60 + 30]


def intraday_daily(bars: pd.DataFrame, rule) -> pd.DataFrame:
    """Gross return (bp) and one-way trades per day."""
    held = apply_flat_last_bars(rule(bars), 2).shift(1).fillna(0.0)
    move = (bars.open.shift(-1) / bars.open - 1) * 1e4
    frame = pd.DataFrame({"gross": held * move, "sides": held.diff().abs()}).fillna(0.0)
    return frame.groupby(bars.index.date).sum()


def evaluate_intraday(data: dict[str, pd.DataFrame], interval: str) -> pd.DataFrame:
    rows = {}
    for name, rule in INTRADAY_RULES[interval].items():
        parts = {a: intraday_daily(b, rule) for a, b in data.items()}
        gross = pd.DataFrame({a: p.gross for a, p in parts.items()})
        sides = pd.DataFrame({a: p.sides for a, p in parts.items()})
        cost = INTRADAY_COST * 1e4
        net = (gross - sides * cost).mean(axis=1)
        double = (gross - 2 * sides * cost).mean(axis=1)
        low, high = mean_interval(net)
        half = len(net) // 2
        halves = [net.iloc[:half].mean(), net.iloc[half:].mean()]
        per_asset = (gross - sides * cost).mean()
        rows[name] = {
            "days": len(net),
            "trades_per_day": sides.mean().mean() / 2,
            "gross_bp": gross.mean(axis=1).mean(),
            "net_bp": net.mean(),
            "ci_low": low,
            "ci_high": high,
            "net_h1": halves[0],
            "net_h2": halves[1],
            "net_double_cost": double.mean(),
            "sharpe": annual_sharpe(net, DAYS),
            "assets_positive": int((per_asset > 0).sum()),
            "assets": len(per_asset),
            "best": f"{per_asset.idxmax()} {per_asset.max():+.1f}",
            "pass": min(low, *halves, double.mean()) > 0,
        }
    return pd.DataFrame(rows).T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=["proxy", "tokyo", *INTRADAY_RULES])
    kind = ap.parse_args().kind
    if kind in INTRADAY_RULES:
        data = {a: intraday_bars(t, kind) for a, t in INTRADAY.items()}
        tables = [evaluate_intraday(data, kind)]
    else:
        prices = daily_prices(kind)
        summary, detail = evaluate_daily(prices)
        print(f"{prices.index[WARMUP].date()}..{prices.index[-1].date()}")
        tables = [summary, *(detail[c].unstack() for c in detail)]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        for t in tables:
            print(t.name if hasattr(t, "name") else "")
            print(t.map(lambda v: round(v, 2) if isinstance(v, float) else v))


if __name__ == "__main__":
    main()
