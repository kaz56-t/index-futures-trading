"""Extract individual trades from engine output.

A trade = one contiguous segment of constant non-zero position. Its P&L
covers everything the position earned and paid:

- the entry cost, on the first held bar;
- with next-open execution, the gap from the last held close to the exit
  open. The engine books it on the bar after the segment
  (``carry_pnl_yen``) and it is moved back to the closing trade here;
- the exit cost, which lands on that same bar. A cost is split between
  the two segments by how much each side traded: a flip (+1 -> -1)
  halves it, adding (1 -> 2) is charged to the new segment, reducing
  (2 -> 1) to the old one.

So the segments always sum to the engine's total P&L.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _exit_share(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Share of an old->new transition cost that belongs to closing old."""
    same_side = old * new > 0
    closed = np.where(same_side, np.maximum(np.abs(old) - np.abs(new), 0), np.abs(old))
    turnover = np.abs(new - old)
    return np.divide(closed, turnover, out=np.zeros_like(closed), where=turnover > 0)


def segment_pnl(res: pd.DataFrame) -> pd.DataFrame:
    """One row per constant-position segment: start, end, position, pnl_yen."""
    pos = res["position"].to_numpy(dtype=float)
    if len(pos) == 0:
        return pd.DataFrame(columns=["start", "end", "position", "pnl_yen"])
    starts = np.r_[0, np.flatnonzero(pos[1:] != pos[:-1]) + 1]
    pnl = np.add.reduceat(res["pnl_yen"].to_numpy(dtype=float), starts)
    later = starts[1:]
    to_previous = (
        res["carry_pnl_yen"].to_numpy(dtype=float)[later]
        - _exit_share(pos[later - 1], pos[later])
        * res["cost_yen"].to_numpy(dtype=float)[later]
    )
    pnl[1:] -= to_previous
    pnl[:-1] += to_previous
    return pd.DataFrame(
        {
            "start": starts,
            "end": np.r_[later - 1, len(pos) - 1],
            "position": pos[starts],
            "pnl_yen": pnl,
        }
    )


def extract_trades(res: pd.DataFrame) -> pd.DataFrame:
    segments = segment_pnl(res)
    held = segments[segments["position"] != 0]
    start, end = held["start"].to_numpy(int), held["end"].to_numpy(int)
    return pd.DataFrame(
        {
            "entry_date": res.index[start],
            "exit_date": res.index[end],
            "direction": np.where(held["position"] > 0, "long", "short"),
            "holding_bars": end - start + 1,
            "entry_close": res["close"].to_numpy(dtype=float)[start],
            "exit_close": res["close"].to_numpy(dtype=float)[end],
            "pnl_yen": held["pnl_yen"].round().astype(int).to_numpy(),
            "win": (held["pnl_yen"] > 0).to_numpy(),
        }
    )


def trade_stats(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0}
    wins = trades[trades["win"]]
    losses = trades[~trades["win"]]
    return {
        "trades": int(len(trades)),
        "win_rate_pct": round(100 * float(trades["win"].mean()), 1),
        "avg_win_yen": round(float(wins["pnl_yen"].mean())) if len(wins) else None,
        "avg_loss_yen": round(float(losses["pnl_yen"].mean())) if len(losses) else None,
        "best_yen": int(trades["pnl_yen"].max()),
        "worst_yen": int(trades["pnl_yen"].min()),
        "avg_holding_bars": round(float(trades["holding_bars"].mean()), 1),
        "long_trades": int((trades["direction"] == "long").sum()),
        "short_trades": int((trades["direction"] == "short").sum()),
        "long_pnl_yen": int(trades.loc[trades["direction"] == "long", "pnl_yen"].sum()),
        "short_pnl_yen": int(
            trades.loc[trades["direction"] == "short", "pnl_yen"].sum()
        ),
    }
