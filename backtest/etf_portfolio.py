#!/usr/bin/env python3
"""Long-only cash ETF portfolios across asset classes.

Rules and pass criteria are fixed here before looking at results; there is
no parameter search. Decisions use the last close of each month and trade at
the next day's close. Returns are in yen, dividends included, before tax.

Tokyo-listed commodity and semiconductor ETFs are young, so the test uses
US-listed ETFs converted to yen. ``tracking`` compares them with the Tokyo
ETFs one would actually buy. Nikkei is 1330.T, joined to the
index before the ETF data starts; Yahoo has no dividends for it before 2013,
so a constant yield is added there. US closes are known in Tokyo only the
next morning, so US series are moved to the next Tokyo trading day.

Usage:
    python3 backtest/fetch_data.py            # Nikkei index
    python3 backtest/etf_portfolio.py --fetch # ETFs and USDJPY
    python3 backtest/etf_portfolio.py --universe broad7
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import sharpe_gain  # noqa: E402
from fetch_data import fetch_yahoo, fix_split_jumps  # noqa: E402

from backtest import annual_sharpe  # noqa: E402

DATA_DIR = Path("data/etf")
DAYS = 245
INDEX_CSV = Path("data/nikkei225_daily.csv")
NIKKEI_ETF = "1330.T"
UNIVERSES = {
    # first test: the assets the user named
    "named4": {"gold": "GLD", "oil": "USO", "semi": "SOXX"},
    # one fund per major asset class, no themes picked with hindsight
    "broad7": {
        "us_stock": "SPY",
        "emerging": "EEM",
        "us_reit": "VNQ",
        "us_bond": "IEF",
        "gold": "GLD",
        "oil": "USO",
    },
}
TOKYO_ETFS = {  # asset it is compared with
    "1540.T": "gold",
    "1671.T": "oil",
    "2243.T": "semi",
    "2644.T": "semi",
    "200A.T": "semi",
    "1557.T": "us_stock",
    "1681.T": "emerging",
    "1656.T": "us_bond",
    "1659.T": "us_reit",
}
# Splits Yahoo leaves out that are too small for fix_split_jumps
KNOWN_SPLITS = {"2644.T": (pd.Timestamp("2024-10-09"), 2)}
FX = "JPY=X"
DIVIDENDS_FROM = pd.Timestamp("2013-07-01")
ASSUMED_YIELD = 0.015  # Nikkei 225 before DIVIDENDS_FROM

COST = 0.0010  # one way, share of traded amount (spread; commission is zero)
COST_STRESS = 0.0030

TREND_MONTHS = 10
MOMENTUM_MONTHS = 12
VOL_DAYS = 60
WARMUP_DAYS = 252

CAPITAL_YEN = 500_000
LOSS_LIMIT_YEN = 100_000
HORIZON_DAYS = 5 * DAYS


def read_close(path: Path) -> pd.Series:
    close = pd.read_csv(path, parse_dates=["date"], index_col="date").close
    if path.stem in KNOWN_SPLITS:
        day, ratio = KNOWN_SPLITS[path.stem]
        close[close.index < day] /= ratio
    return fix_split_jumps(close.dropna())


def drop_bad_ticks(price: pd.Series, limit: float = 0.06) -> pd.Series:
    """Remove isolated quotes far from the surrounding five-day median."""
    median = price.rolling(5, center=True, min_periods=1).median()
    return price[(price / median - 1).abs() <= limit]


def nikkei_total_return(index: pd.Series, etf: pd.Series) -> pd.Series:
    first = etf.index[0]
    before = index[index.index < first]
    joined = pd.concat([before * etf.iloc[0] / index.asof(first), etf])
    years = (joined.index - DIVIDENDS_FROM).days.to_numpy().clip(max=0) / 365.25
    return joined * (1 + ASSUMED_YIELD) ** years


def to_tokyo(usd: pd.Series, fx: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    yen = usd * fx.reindex(usd.index, method="ffill")
    yen.index = yen.index + pd.Timedelta(days=1)
    return yen.reindex(days, method="ffill", limit=10)


def load_prices(universe: str = "named4", data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Yen prices on Tokyo trading days."""
    nikkei = nikkei_total_return(
        read_close(INDEX_CSV), read_close(data_dir / f"{NIKKEI_ETF}.csv")
    )
    fx = drop_bad_ticks(read_close(data_dir / f"{FX}.csv"))
    out = {"nikkei": nikkei}
    for asset, ticker in UNIVERSES[universe].items():
        out[asset] = to_tokyo(read_close(data_dir / f"{ticker}.csv"), fx, nikkei.index)
    return pd.DataFrame(out).dropna()


def tracking(prices: pd.DataFrame, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Tokyo ETFs against the proxies over their common months."""
    rows = {}
    for ticker, asset in TOKYO_ETFS.items():
        if asset not in prices:
            continue
        pair = pd.DataFrame(
            {"etf": read_close(data_dir / f"{ticker}.csv"), "proxy": prices[asset]}
        ).dropna()
        monthly = pair.resample("ME").last().pct_change().dropna()
        growth = (1 + monthly).prod() ** (12 / len(monthly)) - 1
        rows[ticker] = {
            "asset": asset,
            "from": str(pair.index[0].date()),
            "etf_cagr": growth["etf"],
            "proxy_cagr": growth["proxy"],
            "monthly_corr": monthly.corr().iloc[0, 1],
        }
    return pd.DataFrame(rows).T


def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    month = pd.Series(index.to_period("M"), index=index)
    # the last bar is not a confirmed month end
    return index[(month != month.shift(-1)).to_numpy()][:-1]


def decide_weights(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Month-end target weights of every rule. Unused weight is cash (0%)."""
    ends = month_ends(prices.index)
    monthly = prices.loc[ends]
    n = prices.shape[1]
    equal = pd.DataFrame(1 / n, index=ends, columns=prices.columns)
    vol = prices.pct_change().rolling(VOL_DAYS).std().loc[ends]
    inverse = (1 / vol).div((1 / vol).sum(axis=1), axis=0)
    trend = monthly > monthly.rolling(TREND_MONTHS).mean()
    momentum = monthly / monthly.shift(MOMENTUM_MONTHS) - 1
    slots = n // 2
    top = (momentum.rank(axis=1, ascending=False, method="first") <= slots) & (
        momentum > 0
    )
    pair = equal * 0.0
    pair[["nikkei", "gold"]] = 0.5
    solo = equal * 0.0
    solo["nikkei"] = 1.0
    return {
        "nikkei_gold": pair,
        "equal": equal,
        "inverse_vol": inverse,
        "equal_trend": equal * trend,
        "momentum_top": top / slots,
        "nikkei_trend": solo * trend,
    }


def simulate(
    prices: pd.DataFrame, weights: pd.DataFrame, cost: float = COST
) -> pd.Series:
    """Daily returns of a portfolio rebalanced the day after each decision."""
    returns = prices.pct_change().fillna(0.0).to_numpy()
    trades = weights.reindex(prices.index).shift(1).to_numpy()
    held = np.zeros(prices.shape[1])
    out = np.zeros(len(prices))
    for i in range(len(prices)):
        gross = float(held @ returns[i])
        held = held * (1 + returns[i]) / (1 + gross)
        fee = 0.0
        if not np.isnan(trades[i]).any():
            fee = cost * float(np.abs(trades[i] - held).sum())
            held = trades[i].copy()
        out[i] = (1 + gross) * (1 - fee) - 1
    return pd.Series(out, index=prices.index)


def all_returns(prices: pd.DataFrame, cost: float = COST) -> pd.DataFrame:
    """Every rule and each single asset held, after the common warm-up."""
    rules = {k: simulate(prices, w, cost) for k, w in decide_weights(prices).items()}
    hold = {f"hold_{a}": prices[a].pct_change() for a in prices.columns}
    return pd.DataFrame({**hold, **rules}).iloc[WARMUP_DAYS + 25 :]


def horizon_paths(ret: pd.Series, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Worst and final gain (share of the amount invested) by start month."""
    equity = np.concatenate([[1.0], (1 + ret).cumprod().to_numpy()])
    starts = np.arange(0, len(ret) - horizon + 1, 21)
    paths = np.array([equity[s : s + horizon + 1] / equity[s] - 1 for s in starts])
    return paths.min(axis=1), paths[:, -1]


def sizing(ret: pd.Series, horizon: int = HORIZON_DAYS) -> dict:
    """Amount to buy once so that 95% of past starts lost < the limit."""
    if len(ret) < horizon + 21 * 12:
        return {}
    worst, final = horizon_paths(ret, horizon)
    loss = max(-float(np.percentile(worst, 5)), 1e-9)
    amount = min(CAPITAL_YEN, LOSS_LIMIT_YEN / loss)
    return {
        "amount_yen": round(amount),
        "median_gain_yen": round(amount * float(np.median(final))),
        "bad_gain_yen": round(amount * float(np.percentile(final, 10))),
        "worst_loss_yen": round(amount * float(worst.min())),
        "starts": len(worst),
    }


def stats(ret: pd.Series) -> dict:
    equity = (1 + ret).cumprod()
    peak = equity.cummax().clip(lower=1.0)
    return {
        "cagr": float(equity.iloc[-1] ** (DAYS / len(ret)) - 1),
        "vol": float(ret.std() * DAYS**0.5),
        "sharpe": annual_sharpe(ret, DAYS),
        "max_dd": float((equity / peak - 1).min()),
    }


def evaluate(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per portfolio. Pass = all three, against holding Nikkei:

    1. the 90% interval of the Sharpe gain is above zero
    2. the Sharpe gain is positive in both halves of the period
    3. the Sharpe gain stays positive at three times the cost

    ``vs_equal`` shows whether timing adds anything beyond diversifying.
    """
    ret = all_returns(prices)
    stressed = all_returns(prices, COST_STRESS)
    base = ret["hold_nikkei"]
    half = len(ret) // 2
    rows = {}
    for name in ret:
        r = ret[name]
        row = {**stats(r), **sizing(r)}
        if name != "hold_nikkei":
            gain = sharpe_gain(r, base)
            halves = [
                annual_sharpe(r.iloc[s], DAYS) - annual_sharpe(base.iloc[s], DAYS)
                for s in (slice(None, half), slice(half, None))
            ]
            stress = annual_sharpe(stressed[name], DAYS) - annual_sharpe(base, DAYS)
            row |= {
                "gain": gain["gain"],
                "ci_low": gain["ci90_low"],
                "ci_high": gain["ci90_high"],
                "gain_h1": halves[0],
                "gain_h2": halves[1],
                "gain_stress": stress,
                "pass": gain["ci90_low"] > 0 and min(halves) > 0 and stress > 0,
            }
        if name in ("equal_trend", "momentum_top", "inverse_vol"):
            versus = sharpe_gain(r, ret["equal"])
            row["vs_equal"] = (
                f"{versus['gain']:+.2f} [{versus['ci90_low']:+.2f}, "
                f"{versus['ci90_high']:+.2f}]"
            )
        rows[name] = row
    return pd.DataFrame(rows).T


def fetch(data_dir: Path = DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    proxies = {t for u in UNIVERSES.values() for t in u.values()}
    for ticker in sorted(proxies | {*TOKYO_ETFS, NIKKEI_ETF, FX}):
        path = data_dir / f"{ticker}.csv"
        if path.exists():
            continue
        fetch_yahoo(ticker).dropna(subset=["close"]).drop_duplicates(
            "date", keep="last"
        ).to_csv(path, index=False)
        print(f"saved {path}")
        time.sleep(5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--universe", choices=[*UNIVERSES], default="named4")
    args = ap.parse_args()
    if args.fetch:
        fetch()
        return
    prices = load_prices(args.universe)
    table = evaluate(prices)
    span = all_returns(prices).index
    print(f"{span[0].date()}..{span[-1].date()} ({len(span)} days)")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        for t in (table, tracking(prices)):
            print(t.map(lambda v: round(v, 3) if isinstance(v, float) else v))


if __name__ == "__main__":
    main()
