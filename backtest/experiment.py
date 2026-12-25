#!/usr/bin/env python3
"""Experiment loop: declarative spec -> trials -> registry -> gate check.

The point is to replace one-off backtests with a repeatable loop and to
make multiple-testing visible: every trial ever run is appended to a
JSONL registry (results/experiment_registry.jsonl, gitignored), and the
summary ranks by OUT-OF-SAMPLE metrics while showing the total trial
count, so "best of N" can be discounted honestly.

Spec (JSON, see experiments/*.json):
{
  "name": "rsi-robustness",
  "hypothesis": "why this might work, written BEFORE running",
  "data": {"csv": "data/nikkei225_daily.csv", "source": "yahoo ^N225",
           "start": "2000-01-01", "end": null},
  "contract": "nikkei225_micro", "capital_yen": 500000, "contracts": 1,
  "slippage_ticks": 1.0, "execution": "close" | "next_open",
  "bars_per_year": 245,          // Sharpe annualisation (intraday: bars/yr)
  "daytime_only": false,         // keep 08:45-15:45 JST bars only
  "flat_last_bars": 2,           // force target 0 on the last N bars of
                                 // each date (session end moved over the
                                 // years, so a clock time would not work)
  "split": {"type": "is_oos", "oos_frac": 0.4}
           | {"type": "walk_forward", "folds": 5},
  "strategies": [
    {"name": "rsi_mean_reversion",
     "params_grid": {"period": [7, 14, 21], "low": [25, 30], "high": [70, 75]}}
  ]
}

Gates for a candidate (all must hold):
  - OOS P&L > 0
  - OOS Sharpe > buy-and-hold OOS Sharpe (same period)
  - OOS P&L > 0 with slippage x2

Usage:
    python3 backtest/experiment.py run experiments/rsi-robustness.json
    python3 backtest/experiment.py summary [--top 20]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trades import extract_trades, trade_stats  # noqa: E402

from backtest import (  # noqa: E402
    CONTRACTS,
    STRATEGIES,
    Config,
    Contract,
    load_csv,
    metrics,
    run_backtest,
)

REGISTRY = Path("results/experiment_registry.jsonl")


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def expand_grid(grid: dict) -> list[dict]:
    if not grid:
        return [{}]
    keys = sorted(grid)
    return [
        dict(zip(keys, combo, strict=True))
        for combo in itertools.product(*(grid[k] for k in keys))
    ]


def split_masks(n: int, split: dict) -> tuple[slice, list[slice]]:
    """Return (in-sample slice, list of OOS slices)."""
    if split.get("type") == "walk_forward":
        folds = int(split.get("folds", 5))
        # First 40% is initial in-sample; remaining 60% in `folds` OOS blocks.
        start = int(n * 0.4)
        edges = [start + int((n - start) * i / folds) for i in range(folds + 1)]
        return slice(0, start), [slice(edges[i], edges[i + 1]) for i in range(folds)]
    oos_frac = float(split.get("oos_frac", 0.4))
    cut = int(n * (1 - oos_frac))
    return slice(0, cut), [slice(cut, n)]


def _jst_times(index: pd.DatetimeIndex) -> pd.Series:
    """Bar start times as 'HH:MM' strings in Asia/Tokyo."""
    idx = index.tz_convert("Asia/Tokyo") if index.tz is not None else index
    return pd.Series(idx.strftime("%H:%M"), index=index)


def daytime_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keep daytime-session bars (08:45 <= start < 15:45 JST).

    Covers every historical daytime session (2001: 09:00-15:10 through
    the current 08:45-15:45) and drops the evening/night session.
    Overnight gaps remain visible to the engine as prev-close ->
    next-open jumps, so buy-and-hold still earns the night move while
    a strategy forced flat before the close does not.
    """
    times = _jst_times(df.index)
    return df[(times >= "08:45") & (times < "15:45")]


def apply_flat_last_bars(target: pd.Series, flat_last_bars: int) -> pd.Series:
    """Force the target to 0 on the last ``flat_last_bars`` bars per date.

    The daytime session end moved over the years (15:10 -> 15:15 ->
    15:45), so a fixed clock time would silently stop flattening in
    older data; counting bars from each date's end does not. The
    engine holds target[t] during bar t+1 (filled at its open with
    execution="next_open"), so with ``flat_last_bars=2`` the position
    is flat during the last bar and nothing is carried overnight.
    """
    dates = pd.Series(target.index.date, index=target.index)
    rank_from_end = dates.groupby(dates).cumcount(ascending=False)
    return target.where(rank_from_end >= flat_last_bars, 0.0)


def slice_metrics(res: pd.DataFrame, slices: list[slice], cfg: Config) -> dict:
    """Metrics over concatenated slices (walk-forward OOS blocks)."""
    pnl = pd.concat([res["pnl_yen"].iloc[s] for s in slices])
    sub = pd.DataFrame(
        {
            "close": pd.concat([res["close"].iloc[s] for s in slices]),
            "position": pd.concat([res["position"].iloc[s] for s in slices]),
            "pnl_yen": pnl,
            "cost_yen": pd.concat([res["cost_yen"].iloc[s] for s in slices]),
        }
    )
    sub["equity_yen"] = cfg.capital_yen + sub["pnl_yen"].cumsum()
    return metrics(sub, cfg)


def run_spec(spec_path: Path, registry: Path = REGISTRY) -> list[dict]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    data = spec["data"]
    df = load_csv(data["csv"])
    if data.get("start"):
        df = df[df.index >= data["start"]]
    if data.get("end"):
        df = df[df.index <= data["end"]]
    if spec.get("daytime_only"):
        df = daytime_only(df)
    base = CONTRACTS[spec.get("contract", "nikkei225_micro")]
    slip = float(spec.get("slippage_ticks", 1.0))
    contract = Contract(
        base.name, base.multiplier, base.tick_size, base.commission_yen, slip
    )
    contract_x2 = Contract(
        base.name, base.multiplier, base.tick_size, base.commission_yen, slip * 2
    )
    cfg = Config(
        float(spec.get("capital_yen", 500_000)),
        int(spec.get("contracts", 1)),
        bars_per_year=int(spec.get("bars_per_year", 245)),
        max_target_abs=float(spec.get("max_target_abs", 1.0)),
        execution=str(spec.get("execution", "close")),
    )
    is_slice, oos_slices = split_masks(len(df), spec.get("split", {}))

    bh = run_backtest(df, pd.Series(1.0, index=df.index), contract, cfg)
    bh_oos = slice_metrics(bh, oos_slices, cfg)

    records = []
    for entry in spec["strategies"]:
        name = entry["name"]
        fn = STRATEGIES[name]
        for params in expand_grid(entry.get("params_grid", {})):
            p = dict(params)
            if "allow_short" in fn.__code__.co_varnames:
                p.setdefault("allow_short", True)
            target = fn(df, **p)
            if spec.get("flat_last_bars"):
                target = apply_flat_last_bars(target, int(spec["flat_last_bars"]))
            res = run_backtest(df, target, contract, cfg)
            res_x2 = run_backtest(df, target, contract_x2, cfg)
            is_m = slice_metrics(res, [is_slice], cfg)
            oos_m = slice_metrics(res, oos_slices, cfg)
            oos_x2 = slice_metrics(res_x2, oos_slices, cfg)
            trades = extract_trades(res, contract.cost_per_contract_side, cfg.contracts)
            gates = {
                "oos_pnl_positive": oos_m["total_pnl_yen"] > 0,
                "oos_sharpe_beats_bh": oos_m["sharpe_on_capital"]
                > bh_oos["sharpe_on_capital"],
                "survives_slippage_x2": oos_x2["total_pnl_yen"] > 0,
            }
            oos_index = df.index[
                [i for s in oos_slices for i in range(s.start, s.stop)]
            ]
            oos_days = int(pd.Series(oos_index.date).nunique())
            trial_key = json.dumps(
                [
                    spec["name"],
                    name,
                    p,
                    data,
                    spec.get("split"),
                    cfg.execution,
                    spec.get("daytime_only"),
                    spec.get("flat_last_bars"),
                    cfg.bars_per_year,
                ],
                sort_keys=True,
                ensure_ascii=False,
            )
            rec = {
                "timestamp": datetime.now(UTC).isoformat(),
                "spec": spec["name"],
                "hypothesis": spec.get("hypothesis", ""),
                "trial_id": hashlib.sha256(trial_key.encode()).hexdigest()[:12],
                "git_commit": git_hash(),
                "data_source": data.get("source", data["csv"]),
                "data_start": str(df.index[0].date()),
                "data_end": str(df.index[-1].date()),
                "bars": len(df),
                "split": spec.get("split", {}),
                "strategy": name,
                "params": p,
                "slippage_ticks": slip,
                "execution": cfg.execution,
                "is": is_m,
                "oos": oos_m,
                "oos_days": oos_days,
                "oos_entries_per_day": round(oos_m["entries"] / oos_days, 2)
                if oos_days
                else None,
                "oos_cost_per_day_yen": round(oos_m["total_cost_yen"] / oos_days)
                if oos_days
                else None,
                "oos_pnl_per_day_yen": round(oos_m["total_pnl_yen"] / oos_days)
                if oos_days
                else None,
                "oos_slippage_x2_pnl_yen": oos_x2["total_pnl_yen"],
                "bh_oos": {
                    "total_pnl_yen": bh_oos["total_pnl_yen"],
                    "sharpe_on_capital": bh_oos["sharpe_on_capital"],
                    "max_drawdown_yen": bh_oos["max_drawdown_yen"],
                    "total_cost_yen": bh_oos["total_cost_yen"],
                },
                "trades": trade_stats(trades),
                "gates": gates,
                "passes_gates": all(gates.values()),
            }
            records.append(rec)

    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def load_registry(registry: Path = REGISTRY) -> list[dict]:
    if not registry.exists():
        return []
    return [
        json.loads(line)
        for line in registry.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summary(top: int = 20, registry: Path = REGISTRY) -> str:
    records = load_registry(registry)
    if not records:
        return "レジストリは空。まず experiment.py run で実験を回すこと。"
    # Latest record per trial_id (re-runs supersede, but trial count for
    # multiple-testing purposes counts unique trials ever tried).
    latest = {r["trial_id"]: r for r in records}
    uniq = list(latest.values())
    ranked = sorted(uniq, key=lambda r: r["oos"]["sharpe_on_capital"], reverse=True)
    lines = [
        f"総試行数（ユニーク）: {len(uniq)}  /  レジストリ総行数: {len(records)}",
        "※ 試行数が多いほど「一番良かったもの」は偶然で良く見える。"
        "OOS順位はその割引前提で読むこと。",
        "",
        f"{'OOS Sharpe':>10} {'OOS損益':>10} {'IS損益':>10} {'x2損益':>10} "
        f"{'gate':>5}  strategy params (spec)",
    ]
    for r in ranked[:top]:
        lines.append(
            f"{r['oos']['sharpe_on_capital']:>10.2f} "
            f"{r['oos']['total_pnl_yen']:>10,} "
            f"{r['is']['total_pnl_yen']:>10,} "
            f"{r['oos_slippage_x2_pnl_yen']:>10,} "
            f"{'PASS' if r['passes_gates'] else '-':>5}  "
            f"{r['strategy']} {json.dumps(r['params'], ensure_ascii=False)} "
            f"({r['spec']})"
        )
    passed = [r for r in uniq if r["passes_gates"]]
    lines += ["", f"ゲート通過: {len(passed)} / {len(uniq)} 試行"]
    for r in passed:
        lines.append(
            f"  PASS {r['strategy']} "
            f"{json.dumps(r['params'], ensure_ascii=False)} "
            f"OOS Sharpe {r['oos']['sharpe_on_capital']} "
            f"(BH {r['bh_oos']['sharpe_on_capital']})"
        )
    if not passed:
        lines.append("  通過なし。実弾候補はまだ無い、というのが現在の結論。")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("spec")
    p_run.add_argument("--registry", default=str(REGISTRY))
    p_sum = sub.add_parser("summary")
    p_sum.add_argument("--top", type=int, default=20)
    p_sum.add_argument("--registry", default=str(REGISTRY))
    args = ap.parse_args()

    if args.cmd == "run":
        records = run_spec(Path(args.spec), Path(args.registry))
        passed = sum(r["passes_gates"] for r in records)
        best = max(records, key=lambda r: r["oos"]["sharpe_on_capital"])
        print(f"{args.spec}: {len(records)} trials, gate pass {passed}")
        print(
            f"best OOS: {best['strategy']} "
            f"{json.dumps(best['params'], ensure_ascii=False)} "
            f"Sharpe {best['oos']['sharpe_on_capital']} "
            f"P&L {best['oos']['total_pnl_yen']:,} yen "
            f"(BH Sharpe {best['bh_oos']['sharpe_on_capital']})"
        )
    else:
        print(summary(args.top, Path(args.registry)))


if __name__ == "__main__":
    main()
