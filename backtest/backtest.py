#!/usr/bin/env python3
"""
Index-futures backtest prototype (daily bars first).

Design rules that matter more than any strategy:
- A signal computed from bar t is executed for bar t+1 onward (no look-ahead).
- Every run charges commission + slippage; try slippage x2 before believing it.
- Parameter selection is judged on out-of-sample / walk-forward results,
  never on the in-sample best cell.
- LLM output enters only as an offline signal CSV (date,signal). The engine
  cannot tell whether the LLM saw the future; that discipline is on the
  signal producer (see README: historical LLM backtests leak).

Only pandas/numpy are required. ML is a small numpy logistic regression so
the prototype runs anywhere; swap in sklearn/LightGBM behind the same
walk-forward interface later.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trades import segment_pnl  # noqa: E402


# ---------------------------------------------------------------- contracts
@dataclass
class Contract:
    name: str = "nikkei225_micro"
    multiplier: float = 10.0  # yen per index point, per contract
    tick_size: float = 5.0  # index points
    commission_yen: float = 11.0  # per contract, per side (check broker)
    slippage_ticks: float = 1.0  # assumed, per side

    @property
    def cost_per_contract_side(self) -> float:
        return (
            self.commission_yen + self.slippage_ticks * self.tick_size * self.multiplier
        )


CONTRACTS = {
    "nikkei225_micro": Contract("nikkei225_micro", 10, 5, 11),
    "nikkei225_mini": Contract("nikkei225_mini", 100, 5, 38.5),
    "nikkei225_large": Contract("nikkei225_large", 1000, 10, 275),
    "topix_mini": Contract("topix_mini", 1000, 0.25, 41.8),
    # Hypothetical cross-index validation contracts (2026-12-23).
    # Sized so notional and per-side cost are roughly comparable to one
    # Nikkei 225 micro contract; NOT a real tradable contract spec.
    # TOPIX itself is unavailable on Yahoo, so 1308.T (TOPIX ETF)
    # adjusted close is the proxy; multiplier maps price to ~600k yen.
    # (1306.T/1475.T adjclose has a broken 10x jump at the 2026 split.)
    "topix_proxy_hypothetical": Contract("topix_proxy_hypothetical", 150, 0.1, 41.8),
    # S&P 500: e-Smart does not offer it; cost is a placeholder only.
    "sp500_hypothetical": Contract("sp500_hypothetical", 80, 0.25, 40),
}


# ------------------------------------------------------------------- engine
@dataclass
class Config:
    capital_yen: float = 500_000.0  # allocated risk capital, not margin
    contracts: int = 1
    bars_per_year: int = 245
    allow_short: bool = True
    # Target position is a multiple of `contracts`. The default keeps the
    # historical {-1, 0, +1} behaviour; sizing strategies (e.g. volatility
    # adjustment) opt in to a larger cap explicitly.
    max_target_abs: float = 1.0
    # "close": signal at close t is filled at that same close (optimistic;
    # the historical assumption). "next_open": filled at bar t+1's open,
    # so the overnight gap close t -> open t+1 accrues to the old position.
    execution: str = "close"


def roll_gaps_on_bars(index: pd.DatetimeIndex, rolls: pd.Series) -> pd.Series:
    """Put each roll gap on the first bar dated on or after the roll date."""
    out = pd.Series(0.0, index=index)
    dates = index.tz_localize(None).normalize()
    for day, gap in rolls.items():
        i = dates.searchsorted(pd.Timestamp(day))
        # i == 0: the roll happened before the data starts.
        if 0 < i < len(index):
            out.iloc[i] += gap
    return out


def run_backtest(
    df: pd.DataFrame,
    target: pd.Series,
    contract: Contract,
    cfg: Config,
    rolls: pd.Series | None = None,
) -> pd.DataFrame:
    """target: desired position multiple decided at each bar's close.

    Direction strategies use {-1, 0, +1}; sizing strategies may use
    fractional / larger multiples up to ``cfg.max_target_abs``. The held
    contract count is ``position * cfg.contracts`` and costs scale with
    the change in contract count.

    ``pnl_yen`` is the fixed-contract-count result in yen. ``ret`` is the
    same path at constant notional (position 1 = notional equal to
    capital at every bar), which does not let high price levels dominate
    and charges the cost as a fraction of the price at that time.
    ``carry_pnl_yen`` is the part of a bar's P&L earned by the position
    held before that bar's fill (the overnight gap with next_open).

    ``rolls`` (roll date -> new contract / old contract - 1, see
    estimate_rolls.py) corrects an unadjusted continuous series: a
    position carried into the roll does not earn the price gap between
    the two contracts, and pays to close the old one and open the new.
    """
    out = pd.DataFrame(index=df.index)
    out["close"] = df["close"].astype(float)
    tgt = (
        target.reindex(df.index)
        .fillna(0.0)
        .clip(-cfg.max_target_abs, cfg.max_target_abs)
    )
    if not cfg.allow_short:
        tgt = tgt.clip(lower=0)
    # Signal at close t -> held during t+1. This shift is the anti-lookahead.
    out["position"] = tgt.shift(1).fillna(0.0)
    if cfg.execution == "close":
        price_change = out["close"].diff().fillna(0.0)
        carry = pd.Series(0.0, index=df.index)
        gross = out["position"] * price_change
        carried = out["position"]
    elif cfg.execution == "next_open":
        if "open" not in df.columns:
            raise ValueError("execution='next_open' needs an open column")
        open_ = df["open"].astype(float)
        out["open"] = open_
        # Gap from previous close to this open belongs to the position
        # held before the fill; open->close belongs to the new position.
        prev_position = out["position"].shift(1).fillna(0.0)
        gap = (open_ - out["close"].shift(1)).fillna(0.0)
        intraday = out["close"] - open_
        carry = prev_position * gap
        gross = carry + out["position"] * intraday
        carried = prev_position
    else:
        raise ValueError(f"unknown execution: {cfg.execution}")
    turnover = out["position"].diff().abs().fillna(out["position"].abs())
    base_price = out["close"].shift(1).fillna(out["close"])
    if rolls is not None:
        gaps = roll_gaps_on_bars(df.index, rolls)
        correction = -carried * gaps * base_price
        gross = gross + correction
        if cfg.execution == "next_open":
            carry = carry + correction
        # Only what stays open is rolled; a close or a new entry on this bar
        # trades one contract month and is already in the turnover.
        before, after = out["position"].shift(1).fillna(0.0), out["position"]
        kept = np.minimum(before.abs(), after.abs()).where(before * after > 0, 0.0)
        turnover = turnover + 2 * kept * (gaps != 0)
    cost_points = turnover * contract.cost_per_contract_side / contract.multiplier
    out["ret"] = (gross - cost_points) / base_price
    gross = gross * contract.multiplier * cfg.contracts
    out["carry_pnl_yen"] = carry * contract.multiplier * cfg.contracts
    costs = turnover * cfg.contracts * contract.cost_per_contract_side
    out["pnl_yen"] = gross - costs
    out["cost_yen"] = costs
    out["equity_yen"] = cfg.capital_yen + out["pnl_yen"].cumsum()
    return out


def annual_sharpe(ret: pd.Series, periods_per_year: float) -> float:
    sd = float(ret.std()) if len(ret) > 1 else 0.0
    return float(ret.mean()) / sd * math.sqrt(periods_per_year) if sd > 0 else 0.0


def metrics(res: pd.DataFrame, cfg: Config) -> dict:
    pnl = res["pnl_yen"]
    equity = res["equity_yen"]
    years = max(len(res) / cfg.bars_per_year, 1e-9)
    total = float(pnl.sum())
    daily_ret = pnl / cfg.capital_yen
    sharpe = (
        float(daily_ret.mean() / daily_ret.std() * math.sqrt(cfg.bars_per_year))
        if daily_ret.std() > 0
        else 0.0
    )
    drawdown = equity - equity.cummax()
    # Entries = bars where a new non-zero position starts (incl. flips).
    pos = res["position"]
    entries = int(((pos != 0) & (pos != pos.shift(1).fillna(0))).sum())
    # Win rate on contiguous holding segments, exit gap and cost included.
    segments = segment_pnl(res)
    held = segments.loc[segments["position"] != 0, "pnl_yen"]
    ret = res["ret"]
    cum_ret = ret.cumsum()
    ret_drawdown = cum_ret - cum_ret.cummax().clip(lower=0.0)
    return {
        "bars": int(len(res)),
        "total_pnl_yen": round(total),
        "return_on_capital_pct": round(100 * total / cfg.capital_yen, 2),
        "annualised_pct_on_capital": round(100 * total / cfg.capital_yen / years, 2),
        "sharpe_on_capital": round(sharpe, 2),
        # Constant notional: comparable across price levels and eras. Returns
        # are added, not compounded, so a drawdown can exceed 100%.
        "sharpe_const_notional": round(annual_sharpe(ret, cfg.bars_per_year), 2),
        "annualised_pct_const_notional": round(100 * float(ret.sum()) / years, 2),
        "max_drawdown_pct_const_notional": round(100 * float(ret_drawdown.min()), 2)
        if len(ret)
        else 0,
        "max_drawdown_yen": round(float(drawdown.min())) if len(drawdown) else 0,
        "max_drawdown_pct_of_capital": round(
            100 * float(drawdown.min()) / cfg.capital_yen, 2
        )
        if len(drawdown)
        else 0,
        "entries": entries,
        "segment_win_rate_pct": round(100 * float((held > 0).mean()), 1)
        if len(held)
        else None,
        "exposure_pct": round(100 * float((pos != 0).mean()), 1),
        "total_cost_yen": round(float(res["cost_yen"].sum())),
        # Sizing diagnostics: position is a multiple of cfg.contracts.
        "avg_contracts": round(float(pos.abs().mean() * cfg.contracts), 2),
        "max_contracts": round(float(pos.abs().max() * cfg.contracts), 2)
        if len(pos)
        else 0,
        "turnover_contracts": round(
            float(pos.diff().abs().fillna(pos.abs()).sum() * cfg.contracts), 1
        ),
    }


# ---------------------------------------------------------------- strategies
def golden_cross(
    df: pd.DataFrame, fast: int = 5, slow: int = 25, allow_short: bool = True
) -> pd.Series:
    close = df["close"].astype(float)
    f, s = close.rolling(fast).mean(), close.rolling(slow).mean()
    sig = pd.Series(np.where(f > s, 1.0, -1.0 if allow_short else 0.0), index=df.index)
    sig[f.isna() | s.isna()] = 0.0
    return sig


def donchian(
    df: pd.DataFrame, lookback: int = 20, allow_short: bool = True
) -> pd.Series:
    close = df["close"].astype(float)
    hi = close.shift(1).rolling(lookback).max()
    lo = close.shift(1).rolling(lookback).min()
    # State machine: long breakout -> long, short breakout -> short
    # (or flat when allow_short=False). The previous ffill version never
    # exited a long when allow_short=False, degenerating to buy-and-hold.
    state = 0.0
    out = np.zeros(len(df))
    for i, (c, h, low_i) in enumerate(zip(close, hi, lo, strict=True)):
        if pd.notna(h) and c > h:
            state = 1.0
        elif pd.notna(low_i) and c < low_i:
            state = -1.0 if allow_short else 0.0
        out[i] = state
    return pd.Series(out, index=df.index)


def rsi_mean_reversion(
    df: pd.DataFrame, period: int = 14, low: float = 30, high: float = 70
) -> pd.Series:
    close = df["close"].astype(float)
    rsi = _rsi(close, period)
    sig = pd.Series(0.0, index=df.index)
    sig[rsi < low] = 1.0
    sig[rsi > high] = -1.0
    return sig


def _features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].astype(float)
    ret = close.pct_change()
    feats = pd.DataFrame(index=df.index)
    for lag in (1, 5, 20):
        feats[f"ret{lag}"] = close.pct_change(lag)
    feats["ma_gap"] = close.rolling(5).mean() / close.rolling(25).mean() - 1
    feats["vol20"] = ret.rolling(20).std()
    feats["dist_high20"] = close / close.rolling(20).max() - 1
    feats["dist_low20"] = close / close.rolling(20).min() - 1
    return feats


def _fit_logistic(
    X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 300, lr: float = 0.1
) -> np.ndarray:
    w = np.zeros(X.shape[1] + 1)
    Xb = np.hstack([X, np.ones((len(X), 1))])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        grad = Xb.T @ (p - y) / len(y) + l2 / len(y) * np.r_[w[:-1], 0]
        w -= lr * grad
    return w


def ml_walk_forward(
    df: pd.DataFrame,
    train_bars: int = 500,
    test_bars: int = 60,
    threshold: float = 0.55,
    allow_short: bool = True,
) -> pd.Series:
    """Expanding-window walk-forward. Features at t predict t->t+1 sign.

    Training rows whose label window touches the test block are dropped
    (embargo of 1 bar here; widen it for multi-bar labels).
    """
    feats = _features(df)
    label = (df["close"].shift(-1) > df["close"]).astype(float)
    sig = pd.Series(0.0, index=df.index)
    start = train_bars
    while start < len(df):
        end = min(start + test_bars, len(df))
        train_idx = feats.index[: start - 1]  # embargo last bar
        Xtr_df = feats.loc[train_idx].dropna()
        ytr = label.loc[Xtr_df.index].to_numpy()
        mu, sd = Xtr_df.mean(), Xtr_df.std().replace(0, 1)
        Xtr = ((Xtr_df - mu) / sd).to_numpy()
        w = _fit_logistic(Xtr, ytr)
        Xte_df = feats.iloc[start:end]
        ok = Xte_df.notna().all(axis=1)
        if ok.any():
            Xte = ((Xte_df[ok] - mu) / sd).to_numpy()
            p = 1 / (1 + np.exp(-(np.hstack([Xte, np.ones((len(Xte), 1))]) @ w)))
            block = pd.Series(0.0, index=Xte_df.index)
            block.loc[Xte_df.index[ok]] = np.where(
                p > threshold,
                1.0,
                np.where(p < 1 - threshold, -1.0 if allow_short else 0.0, 0.0),
            )
            sig.iloc[start:end] = block.to_numpy()
        start = end
    return sig


def llm_signal(
    df: pd.DataFrame, signal_csv: str | Path, threshold: float = 0.2
) -> pd.Series:
    """Signal CSV: date,signal[,confidence,model,prompt_version,...].

    signal in [-1, 1], decided AFTER that date's close, using only
    information available then. Extra columns are ignored by the engine
    but should be kept for audit.
    """
    raw = pd.read_csv(signal_csv, parse_dates=["date"])
    s = raw.set_index("date")["signal"].astype(float).clip(-1, 1)
    aligned = s.reindex(df.index).fillna(0.0)
    return pd.Series(
        np.where(aligned > threshold, 1.0, np.where(aligned < -threshold, -1.0, 0.0)),
        index=df.index,
    )


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    # gain / (gain + loss) is the same formula without dividing by a zero
    # loss: an all-up window is 100. A window with no moves stays undefined.
    return 100 * gain / (gain + loss).replace(0, np.nan)


def ma_trend_long(df: pd.DataFrame, trend: int = 200) -> pd.Series:
    """Long only while close is above its long moving average."""
    close = df["close"].astype(float)
    ma = close.rolling(trend).mean()
    sig = pd.Series(np.where(close > ma, 1.0, 0.0), index=df.index)
    sig[ma.isna()] = 0.0
    return sig


def golden_cross_trend_filter(
    df: pd.DataFrame, fast: int = 5, slow: int = 50, trend: int = 200
) -> pd.Series:
    """Golden-cross long, but only in a long-term uptrend."""
    close = df["close"].astype(float)
    f, s, ma = (
        close.rolling(fast).mean(),
        close.rolling(slow).mean(),
        close.rolling(trend).mean(),
    )
    sig = pd.Series(np.where((f > s) & (close > ma), 1.0, 0.0), index=df.index)
    sig[f.isna() | s.isna() | ma.isna()] = 0.0
    return sig


def rsi_dip_buy_trend(
    df: pd.DataFrame,
    period: int = 14,
    low: float = 35,
    exit_rsi: float = 55,
    trend: int = 200,
) -> pd.Series:
    """Buy RSI dips only above the long MA; exit on RSI recovery or
    loss of the trend. Long only, state machine."""
    close = df["close"].astype(float)
    ma = close.rolling(trend).mean()
    rsi = _rsi(close, period)
    state, out = 0.0, np.zeros(len(df))
    for i, (c, m, r) in enumerate(zip(close, ma, rsi, strict=True)):
        if pd.notna(m) and pd.notna(r):
            if state == 0.0 and r < low and c > m:
                state = 1.0
            elif state == 1.0 and (r > exit_rsi or c < m):
                state = 0.0
        out[i] = state
    return pd.Series(out, index=df.index)


def ma_trend_vol_filter(
    df: pd.DataFrame, trend: int = 200, vol_mult: float = 1.5
) -> pd.Series:
    """MA-trend long, flat when 20d realised vol exceeds vol_mult times
    its trailing 250d median (crisis-volatility avoidance)."""
    close = df["close"].astype(float)
    ma = close.rolling(trend).mean()
    vol = close.pct_change().rolling(20).std()
    vol_ref = vol.rolling(250).median()
    sig = pd.Series(
        np.where((close > ma) & (vol <= vol_mult * vol_ref), 1.0, 0.0), index=df.index
    )
    sig[ma.isna() | vol_ref.isna()] = 0.0
    return sig


def volatility_adjusted_long(
    df: pd.DataFrame,
    vol_window: int = 20,
    exponent: float = 1.0,
    base_contracts: int = 2,
    max_multiple: float = 2.0,
    ref_window: int = 250,
    rebalance: str = "monthly",
) -> pd.Series:
    """Buy-and-hold with volatility-based position sizing (long only).

    The desired contract count is
    ``round(base_contracts * clip((ref_vol / vol) ** exponent, 0, max_multiple))``
    where ``vol`` is the realised volatility of daily returns over
    ``vol_window`` bars and ``ref_vol`` its trailing ``ref_window``-bar
    median (both known at the bar close; no look-ahead). The returned
    target is a multiple of the base position, so with
    ``Config(contracts=base_contracts, max_target_abs=max_multiple)``
    the held count is an integer number of contracts and buy-and-hold
    (target 1) holds exactly ``base_contracts``.

    ``exponent=1`` is plain volatility targeting; ``0.5`` reacts half
    as strongly. ``rebalance="monthly"`` only revises the count at
    month-end closes (the Moreira-Muir style monthly adjustment),
    which keeps turnover and therefore costs low; ``"daily"`` revises
    every bar. The newest bar counts as a month end only when the next
    weekday falls in another month, so a live run does not revise the
    count every day. If a holiday follows the true last trading day, the
    revision is made one bar late, never early.
    """
    if rebalance not in ("monthly", "daily"):
        raise ValueError(f"unknown rebalance: {rebalance}")
    close = df["close"].astype(float)
    vol = close.pct_change().rolling(vol_window).std()
    ref_vol = vol.rolling(ref_window).median()
    ratio = (ref_vol / vol.replace(0, np.nan)) ** exponent
    contracts = (base_contracts * ratio.clip(lower=0, upper=max_multiple)).round()
    target = (contracts / base_contracts).where(ref_vol.notna() & vol.notna(), 0.0)
    if rebalance == "monthly":
        target = hold_month_end_decisions(target)
    return target.astype(float)


def hold_month_end_decisions(target: pd.Series) -> pd.Series:
    """Keep only month-end decisions, carry them through the next month."""
    month = pd.Series(target.index.to_period("M"), index=target.index)
    next_month = month.shift(-1)
    next_month.iloc[-1] = (target.index[-1] + pd.offsets.BDay(1)).to_period("M")
    return target.where(month != next_month).ffill().fillna(0.0)


def core_plus_trend_vol(
    df: pd.DataFrame,
    base_contracts: int = 4,
    core: float = 0.5,
    lookbacks: tuple[int, ...] = (63, 126, 252),
    vol_window: int = 20,
    vol_target: float = 0.15,
    max_multiple: float = 2.0,
) -> pd.Series:
    """Half buy-and-hold, half monthly trend x volatility targeting. Long only.

    trend = share of the 3/6/12-month lookbacks with a positive return;
    size = clip(vol_target / annualised realised vol, 0, max_multiple);
    target = core + (1 - core) * trend * size, revised at month ends and
    rounded so that ``base_contracts * target`` is a whole number of
    contracts. Flat until the longest lookback is available.
    """
    close = df["close"].astype(float)
    trend = sum((close > close.shift(n)).astype(float) for n in lookbacks)
    vol = close.pct_change().rolling(vol_window).std() * math.sqrt(245)
    size = (vol_target / vol.replace(0, np.nan)).clip(0, max_multiple)
    target = core + (1 - core) * trend / len(lookbacks) * size
    target = (target * base_contracts).round() / base_contracts
    ready = close.shift(max(lookbacks)).notna() & size.notna()
    return hold_month_end_decisions(target.where(ready, 0.0))


def overnight_only(df: pd.DataFrame) -> pd.Series:
    """Long from each day-session close to the next day-session open.

    Needs the two-bars-per-day frame of experiment.day_night_bars: the
    decision at a date's last bar (the close) is held over the night bar.
    The rule depends only on the clock, so both orders can be placed
    before the closing and opening auctions.
    """
    dates = pd.Series(df.index.date, index=df.index)
    return (~dates.duplicated(keep="last")).astype(float)


def vwap_deviation(
    df: pd.DataFrame, band_pct: float = 0.15, allow_short: bool = True
) -> pd.Series:
    """Intraday mean reversion against the session VWAP.

    Assumes a daytime-only frame (one session per calendar date, as
    produced by the experiment loop's ``daytime_only`` filter). VWAP is
    the cumulative volume-weighted typical price within each date.
    Enter long when the close is ``band_pct`` percent below VWAP and
    short when it is that far above; exit when the close crosses back
    through VWAP. State resets at each date change, so nothing is
    carried overnight by the strategy itself.
    """
    close = df["close"].astype(float)
    typical = (df["high"].astype(float) + df["low"].astype(float) + close) / 3.0
    volume = (
        df["volume"].astype(float).fillna(0.0)
        if "volume" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    dates = pd.Series(df.index.date, index=df.index)
    cum_pv = (typical * volume).groupby(dates).cumsum()
    cum_v = volume.groupby(dates).cumsum()
    vwap = (cum_pv / cum_v.replace(0, np.nan)).fillna(close)
    band = band_pct / 100.0
    state, out = 0.0, np.zeros(len(df))
    prev_date = None
    for i, (date, c, v) in enumerate(zip(dates, close, vwap, strict=True)):
        if date != prev_date:
            state, prev_date = 0.0, date
        if state == 0.0:
            if c < v * (1 - band):
                state = 1.0
            elif c > v * (1 + band):
                state = -1.0 if allow_short else 0.0
        elif state == 1.0 and c >= v:
            state = 0.0
        elif state == -1.0 and c <= v:
            state = 0.0
        out[i] = state
    return pd.Series(out, index=df.index)


def opening_range_breakout(
    df: pd.DataFrame, range_bars: int = 6, allow_short: bool = True
) -> pd.Series:
    """Breakout of the first ``range_bars`` bars of each session.

    Assumes a daytime-only frame (one session per calendar date).
    No position while the opening range forms; a close above the
    range high goes long, below the range low goes short (or flat
    when ``allow_short=False``), and the position flips only on an
    opposite breakout. State resets at each date change, so at most
    a handful of decisions happen per day.
    """
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    dates = df.index.date
    state, out = 0.0, np.zeros(len(df))
    prev_date, bar_in_day = None, 0
    range_high, range_low = -np.inf, np.inf
    for i, (date, c, h, low_i) in enumerate(zip(dates, close, high, low, strict=True)):
        if date != prev_date:
            state, prev_date, bar_in_day = 0.0, date, 0
            range_high, range_low = -np.inf, np.inf
        if bar_in_day < range_bars:
            range_high = max(range_high, h)
            range_low = min(range_low, low_i)
            state = 0.0
        elif c > range_high:
            state = 1.0
        elif c < range_low:
            state = -1.0 if allow_short else 0.0
        out[i] = state
        bar_in_day += 1
    return pd.Series(out, index=df.index)


STRATEGIES = {
    "golden_cross": golden_cross,
    "donchian": donchian,
    "rsi_mean_reversion": rsi_mean_reversion,
    "vwap_deviation": vwap_deviation,
    "opening_range_breakout": opening_range_breakout,
    "ml_walk_forward": ml_walk_forward,
    "ma_trend_long": ma_trend_long,
    "golden_cross_trend_filter": golden_cross_trend_filter,
    "rsi_dip_buy_trend": rsi_dip_buy_trend,
    "ma_trend_vol_filter": ma_trend_vol_filter,
    "volatility_adjusted_long": volatility_adjusted_long,
    "core_plus_trend_vol": core_plus_trend_vol,
    "overnight_only": overnight_only,
}


# ---------------------------------------------------------------------- data
def load_csv(path: str | Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    time_col = "timestamp" if "timestamp" in header else "date"
    df = pd.read_csv(path, parse_dates=[time_col])
    df = df.set_index(time_col).sort_index()
    df.columns = [c.lower() for c in df.columns]
    if "close" not in df.columns:
        raise ValueError(
            "CSV needs at least: date,close (open/high/low/volume optional)"
        )
    return df[~df.index.duplicated(keep="last")].dropna(subset=["close"])


def synthetic_demo(bars: int = 1500, seed: int = 7) -> pd.DataFrame:
    """Regime-switching random walk. For engine verification ONLY.

    Any 'profit' here says nothing about Nikkei futures.
    """
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.choice([-0.0006, 0.0, 0.0008], size=bars // 150 + 1), 150)[
        :bars
    ]
    rets = drift + rng.normal(0, 0.011, bars)
    close = 50000 * np.exp(np.cumsum(rets))
    idx = pd.bdate_range("2020-01-01", periods=bars)
    return pd.DataFrame({"close": close}, index=idx)


# --------------------------------------------------------------------- sweep
def sweep_golden_cross(
    df: pd.DataFrame,
    contract: Contract,
    cfg: Config,
    fasts=(3, 5, 10, 20),
    slows=(25, 50, 75, 100, 200),
    oos_frac: float = 0.3,
) -> pd.DataFrame:
    split = int(len(df) * (1 - oos_frac))
    rows = []
    for fast, slow in itertools.product(fasts, slows):
        if fast >= slow:
            continue
        res = run_backtest(
            df, golden_cross(df, fast, slow, cfg.allow_short), contract, cfg
        )
        is_m = metrics(res.iloc[:split], cfg)
        oos_m = metrics(res.iloc[split:], cfg)
        rows.append(
            {
                "fast": fast,
                "slow": slow,
                "is_pnl_yen": is_m["total_pnl_yen"],
                "oos_pnl_yen": oos_m["total_pnl_yen"],
                "oos_sharpe": oos_m["sharpe_on_capital"],
                "oos_max_dd_yen": oos_m["max_drawdown_yen"],
                "oos_entries": oos_m["entries"],
                "oos_cost_yen": oos_m["total_cost_yen"],
            }
        )
    # Rank by OOS on purpose: ranking by IS is how overfitting happens.
    return pd.DataFrame(rows).sort_values("oos_pnl_yen", ascending=False)


# ----------------------------------------------------------------------- CLI
def _contract_cfg(args) -> tuple[Contract, Config]:
    c = CONTRACTS[args.contract]
    c = Contract(
        c.name,
        c.multiplier,
        c.tick_size,
        args.commission if args.commission is not None else c.commission_yen,
        args.slippage_ticks,
    )
    cfg = Config(
        args.capital, args.contracts, args.bars_per_year, allow_short=not args.long_only
    )
    return c, cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "run", "sweep"):
        p = sub.add_parser(name)
        if name != "demo":
            p.add_argument(
                "--csv", required=True, help="date,close[,open,high,low,volume]"
            )
        p.add_argument("--contract", choices=CONTRACTS, default="nikkei225_micro")
        p.add_argument("--capital", type=float, default=500_000)
        p.add_argument("--contracts", type=int, default=1)
        p.add_argument(
            "--commission", type=float, default=None, help="yen/side/contract"
        )
        p.add_argument("--slippage-ticks", type=float, default=1.0)
        p.add_argument("--bars-per-year", type=int, default=245)
        p.add_argument("--long-only", action="store_true")
        p.add_argument("--out", default="results")
        if name == "run":
            p.add_argument(
                "--strategy",
                choices=[*STRATEGIES, "llm_signal"],
                default="golden_cross",
            )
            p.add_argument(
                "--params", default="{}", help='JSON, e.g. {"fast":5,"slow":25}'
            )
            p.add_argument("--signal-csv", default=None, help="for llm_signal")
    args = ap.parse_args()
    contract, cfg = _contract_cfg(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = synthetic_demo() if args.cmd == "demo" else load_csv(args.csv)
    label = "SYNTHETIC DEMO (not market data)" if args.cmd == "demo" else args.csv

    if args.cmd == "sweep":
        table = sweep_golden_cross(df, contract, cfg)
        table.to_csv(out_dir / "sweep_golden_cross.csv", index=False)
        print(label)
        print(table.to_string(index=False))
        return

    if args.cmd == "demo":
        runs = {name: fn(df) for name, fn in STRATEGIES.items()}
    else:
        params = json.loads(args.params)
        if args.strategy == "llm_signal":
            if not args.signal_csv:
                ap.error("--signal-csv is required for llm_signal")
            runs = {"llm_signal": llm_signal(df, args.signal_csv, **params)}
        else:
            fn = STRATEGIES[args.strategy]
            if "allow_short" in fn.__code__.co_varnames:
                params.setdefault("allow_short", cfg.allow_short)
            runs = {args.strategy: fn(df, **params)}

    if args.cmd == "demo":
        sweep_golden_cross(df, contract, cfg).to_csv(
            out_dir / "sweep_golden_cross.csv", index=False
        )
    report = {}
    for name, target in runs.items():
        res = run_backtest(df, target, contract, cfg)
        res.to_csv(out_dir / f"{name}_daily.csv")
        report[name] = metrics(res, cfg)
    (out_dir / "report.json").write_text(
        json.dumps(
            {
                "data": label,
                "contract": asdict(contract),
                "config": asdict(cfg),
                "results": report,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(label)
    for name, m in report.items():
        print(f"\n{name}: {json.dumps(m, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
