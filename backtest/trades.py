"""Extract individual trades from engine output.

A trade = one contiguous segment of constant non-zero position.
P&L includes costs: entry cost is charged by the engine on the first
held bar; exit cost is charged on the bar where the position leaves
(flat or flip), so we allocate the exit-side share of that bar's
turnover cost back to the closing trade. For a flip (+1 -> -1) the
turnover is 2 and half of it belongs to the closing trade.
"""

from __future__ import annotations

import pandas as pd


def extract_trades(
    res: pd.DataFrame, cost_per_side_yen: float, contracts: int = 1
) -> pd.DataFrame:
    pos = res["position"].to_numpy()
    pnl = res["pnl_yen"].to_numpy()
    dates = res.index
    trades = []
    i, n = 0, len(pos)
    while i < n:
        if pos[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and pos[j + 1] == pos[i]:
            j += 1
        trade_pnl = float(pnl[i : j + 1].sum())
        # Exit cost lands on bar j+1 (turnover there); allocate the
        # share attributable to closing this position.
        if j + 1 < n:
            trade_pnl -= abs(pos[i]) * contracts * cost_per_side_yen
        trades.append(
            {
                "entry_date": dates[i],
                "exit_date": dates[j],
                "direction": "long" if pos[i] > 0 else "short",
                "holding_bars": j - i + 1,
                "entry_close": float(res["close"].iloc[i]),
                "exit_close": float(res["close"].iloc[j]),
                "pnl_yen": round(trade_pnl),
                "win": trade_pnl > 0,
            }
        )
        i = j + 1
    cols = [
        "entry_date",
        "exit_date",
        "direction",
        "holding_bars",
        "entry_close",
        "exit_close",
        "pnl_yen",
        "win",
    ]
    return pd.DataFrame(trades, columns=cols)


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
