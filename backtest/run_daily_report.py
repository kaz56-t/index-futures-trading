"""Reproduce docs/research-log.md numbers.

Run from repo root after backtest/fetch_data.py:
    python3 backtest/run_daily_report.py
Prints strategy metrics, cost sensitivity, golden-cross IS/OOS sweep,
and era splits. Writes nothing except /tmp scratch files.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd

import backtest as bt

df_all = bt.load_csv(Path(__file__).parent.parent / "data" / "nikkei225_daily.csv")
df = df_all.loc["2000-01-01":].copy()
years = len(df) / 245
index_ret = (df.close.iloc[-1] / df.close.iloc[0] - 1) * 100
print(
    f"period {df.index[0].date()}..{df.index[-1].date()} "
    f"bars={len(df)} years={years:.1f} "
    f"first={df.close.iloc[0]:.0f} last={df.close.iloc[-1]:.0f} "
    f"index_ret={index_ret:.1f}%"
)


def enrich(m, res):
    eq_end = 500_000 + m["total_pnl_yen"]
    m["cagr_pct_on_500k"] = (
        round(100 * ((eq_end / 500_000) ** (1 / years) - 1), 2) if eq_end > 0 else None
    )
    m["entries_per_year"] = round(m["entries"] / years, 1)
    m["turnover_sides"] = (
        int(round(res["cost_yen"].sum() / 61)) if res["cost_yen"].sum() else 0
    )
    return m


def run(target, allow_short=True, slip=1.0):
    c = bt.Contract("nikkei225_micro", 10, 5, 11, slip)
    cfg = bt.Config(500_000, 1, 245, allow_short=allow_short)
    res = bt.run_backtest(df, target, c, cfg)
    return enrich(bt.metrics(res, cfg), res), res


targets = {
    "buy_hold": pd.Series(1.0, index=df.index),
    "golden_cross_5_25": bt.golden_cross(df, 5, 25, True),
    "donchian_20": bt.donchian(df, 20, True),
    "rsi_14_30_70": bt.rsi_mean_reversion(df, 14, 30, 70),
    "ml_walk_forward": bt.ml_walk_forward(df),
}
out = {}
for name, t in targets.items():
    for ls in [True] if name == "buy_hold" else [True, False]:
        key = name + ("" if ls else "_longonly")
        m, res = run(t, allow_short=ls)
        out[key] = m
        print(key, json.dumps(m))

# ML active period only (after 500-bar warmup)
m, res = run(targets["ml_walk_forward"])
cfg = bt.Config(500_000, 1, 245, True)
act = bt.metrics(res.iloc[500:], cfg)
act["from"] = str(res.index[500].date())
print("ml_active_only", json.dumps(act))
out["ml_active_only"] = act

# cost sensitivity headline LS
for name in ["golden_cross_5_25", "donchian_20", "rsi_14_30_70", "ml_walk_forward"]:
    for slip in (0.0, 2.0):
        m, _ = run(targets[name], True, slip)
        print(
            f"cost {name} slip={slip} pnl={m['total_pnl_yen']} "
            f"sharpe={m['sharpe_on_capital']} cost={m['total_cost_yen']}"
        )
        out[f"{name}_slip{slip}"] = m

# sweep IS60/OOS40
c = bt.Contract("nikkei225_micro", 10, 5, 11, 1.0)
cfg = bt.Config(500_000, 1, 245, True)
split = int(len(df) * 0.6)
print(
    "split date", df.index[split].date(), "IS bars", split, "OOS bars", len(df) - split
)
sw = bt.sweep_golden_cross(df, c, cfg, oos_frac=0.4)
print(sw.to_string(index=False))
is_best = sw.loc[sw.is_pnl_yen.idxmax()]
print(
    "IS best:",
    is_best.to_dict(),
    "OOS rank:",
    int((sw.oos_pnl_yen > is_best.oos_pnl_yen).sum() + 1),
    "/",
    len(sw),
)
print(
    "OOS positive combos:",
    int((sw.oos_pnl_yen > 0).sum()),
    "/",
    len(sw),
    "IS positive:",
    int((sw.is_pnl_yen > 0).sum()),
)
print("corr IS vs OOS pnl:", round(sw.is_pnl_yen.corr(sw.oos_pnl_yen), 3))
sw.to_csv("/tmp/sweep.csv", index=False)

# era split for all LS
eras = [
    ("2000-2019", "2000-01-01", "2019-12-31"),
    ("2020-2022", "2020-01-01", "2022-12-31"),
    ("2023-2026", "2023-01-01", "2026-12-31"),
]
for name, t in targets.items():
    _, res = run(t, True)
    parts = []
    for label, a, b in eras:
        seg = res.loc[a:b]
        mm = bt.metrics(seg, cfg)
        parts.append(
            f"{label}: pnl={mm['total_pnl_yen']} "
            f"sharpe={mm['sharpe_on_capital']} "
            f"maxDD={mm['max_drawdown_yen']} entries={mm['entries']}"
        )
    print("ERA", name, " | ".join(parts))
json.dump(out, open("/tmp/results.json", "w"), indent=1)
