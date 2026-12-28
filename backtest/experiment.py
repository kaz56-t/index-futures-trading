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
           "start": "2000-01-01", "end": null,
           "rolls": "data/225labo/n225_rolls.csv"},   // optional: contract
                                 // roll correction, see estimate_rolls.py
  "contract": "nikkei225_micro", "capital_yen": 500000, "contracts": 1,
  "slippage_ticks": 1.0, "execution": "close" | "next_open",
  "bars_per_year": 245,          // Sharpe annualisation (intraday: bars/yr)
  "daytime_only": false,         // keep 08:45-15:45 JST bars only
  "day_night_bars": false,       // turn intraday bars into two per date:
                                 // night (prev close -> open) and day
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

"walk_forward" evaluates each fixed parameter set on consecutive OOS
blocks. When a grid has several sets it also adds one record named
"walk_forward_selected": for every block the set with the best Sharpe on
all data before that block is used, so no OOS result picks a parameter.

Gates for a candidate (all must hold):
  - OOS P&L > 0
  - OOS P&L > 0 with slippage x2
  - significant improvement on buy-and-hold: the lower end of the 90%
    paired block-bootstrap interval of the OOS Sharpe gain is above 0,
    either for the strategy on its own or for buy-and-hold plus the
    strategy at equal risk (weights from in-sample volatility).
Sharpe gains use daily constant-notional returns. The interval is not
corrected for the number of trials; read it with the trial count.

With "flat_last_bars" the record also has "session_bh": holding long
only while the strategy is allowed to hold. It shows whether the rule
adds anything within the session; it is not a gate.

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

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trades import extract_trades, trade_stats  # noqa: E402

from backtest import (  # noqa: E402
    CONTRACTS,
    STRATEGIES,
    Config,
    Contract,
    annual_sharpe,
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


def day_night_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Two bars per date from intraday data: the night, then the day session.

    Night bar: previous day-session close -> today's day-session open,
    stamped at the open. Day bar: open -> close, stamped at the close.
    The 15:45 closing-auction bar is included. With execution="close" a
    decision fills at exactly these auction prices.
    """
    times = _jst_times(df.index)
    day = df[(times >= "08:45") & (times <= "15:45")]
    stamp = pd.Series(day.index, index=day.index)
    by_date = day.index.date
    opens = day["open"].groupby(by_date).first().to_numpy()
    closes = day["close"].groupby(by_date).last().to_numpy()
    night = pd.DataFrame({"open": np.r_[opens[0], closes[:-1]], "close": opens})
    night.index = pd.DatetimeIndex(stamp.groupby(by_date).first())
    session = pd.DataFrame({"open": opens, "close": closes})
    session.index = pd.DatetimeIndex(stamp.groupby(by_date).last())
    return pd.concat([night, session]).sort_index()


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


def take_slices(obj, slices: list[slice]):
    return pd.concat([obj.iloc[s] for s in slices])


def slice_metrics(res: pd.DataFrame, slices: list[slice], cfg: Config) -> dict:
    """Metrics over concatenated slices (walk-forward OOS blocks)."""
    sub = take_slices(res, slices)
    sub["equity_yen"] = cfg.capital_yen + sub["pnl_yen"].cumsum()
    return metrics(sub, cfg)


TRADING_DAYS = 245
BOOTSTRAP_BLOCK_DAYS = 60
BOOTSTRAP_SAMPLES = 2000


def daily_returns(res: pd.DataFrame, slices: list[slice]) -> pd.Series:
    """Constant-notional returns summed per calendar date."""
    ret = take_slices(res["ret"], slices)
    return ret.groupby(ret.index.date).sum()


def sharpe_gain(a: pd.Series, b: pd.Series, seed: int = 0) -> dict:
    """OOS Sharpe of ``a`` minus ``b`` with a 90% interval.

    Paired circular block bootstrap: the same days are drawn for both
    series, in blocks long enough to keep volatility clusters together.
    """
    if not a.index.equals(b.index):
        raise ValueError("a and b must cover the same days")
    gain = annual_sharpe(a, TRADING_DAYS) - annual_sharpe(b, TRADING_DAYS)
    n = len(a)
    block = min(BOOTSTRAP_BLOCK_DAYS, n)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (BOOTSTRAP_SAMPLES, -(-n // block)))
    offsets = np.arange(block)

    def sharpe(x: np.ndarray) -> float:
        sd = x.std(ddof=1) if n > 1 else 0.0
        return x.mean() / sd * TRADING_DAYS**0.5 if sd > 0 else 0.0

    av, bv = a.to_numpy(), b.to_numpy()
    draws = []
    for row in starts:
        idx = ((row[:, None] + offsets) % n).ravel()[:n]
        draws.append(sharpe(av[idx]) - sharpe(bv[idx]))
    low, high = np.percentile(draws, [5, 95])
    return {
        "gain": round(gain, 2),
        "ci90_low": round(float(low), 3),
        "ci90_high": round(float(high), 3),
    }


def compare_with_bh(
    res: pd.DataFrame, bh: pd.DataFrame, is_slice: slice, oos_slices: list[slice]
) -> dict:
    """Sharpe gain of the strategy alone, and of adding it to buy-and-hold."""
    strat, hold = daily_returns(res, oos_slices), daily_returns(bh, oos_slices)
    strat_sd = daily_returns(res, [is_slice]).std()
    hold_sd = daily_returns(bh, [is_slice]).std()
    added = None
    if strat_sd > 0 and hold_sd > 0:
        added = sharpe_gain(hold / hold_sd + strat / strat_sd, hold)
    return {"alone": sharpe_gain(strat, hold), "added_to_bh": added}


def select_walk_forward(
    targets: list[pd.Series], results: list[pd.DataFrame], oos_slices: list[slice]
) -> tuple[pd.Series, list[int]]:
    """Stitch a target that re-selects the parameter set for every block.

    The choice for a block uses only bars before it. target[t] is held
    during t+1, so the stitched target switches one bar before the block.
    Before the first block it follows the first choice; those in-sample
    bars only set the risk weight and are not evidence.
    """
    stitched, chosen = None, []
    for s in oos_slices:
        scores = [annual_sharpe(r["ret"].iloc[: s.start], 1) for r in results]
        best = int(np.argmax(scores))
        chosen.append(best)
        if stitched is None:
            stitched = targets[best].copy()
        stitched.iloc[s.start - 1 : s.stop] = (
            targets[best].iloc[s.start - 1 : s.stop].to_numpy()
        )
    return stitched, chosen


def load_rolls(path: str | Path) -> pd.Series:
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")["gap_ratio"]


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
    if spec.get("day_night_bars"):
        df = day_night_bars(df)
    rolls = load_rolls(data["rolls"]) if data.get("rolls") else None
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

    bh = run_backtest(df, pd.Series(1.0, index=df.index), contract, cfg, rolls)
    bh_oos = slice_metrics(bh, oos_slices, cfg)
    session_bh = None
    if spec.get("flat_last_bars"):
        session_target = apply_flat_last_bars(
            pd.Series(1.0, index=df.index), int(spec["flat_last_bars"])
        )
        session_bh = run_backtest(df, session_target, contract, cfg, rolls)

    records = []
    for entry in spec["strategies"]:
        name = entry["name"]
        fn = STRATEGIES[name]
        trials = []
        for params in expand_grid(entry.get("params_grid", {})):
            p = dict(params)
            if "allow_short" in fn.__code__.co_varnames:
                p.setdefault("allow_short", True)
            target = fn(df, **p)
            if spec.get("flat_last_bars"):
                target = apply_flat_last_bars(target, int(spec["flat_last_bars"]))
            trials.append((p, target, run_backtest(df, target, contract, cfg, rolls)))
        if spec.get("split", {}).get("type") == "walk_forward" and len(trials) > 1:
            grid = [t[0] for t in trials]
            target, chosen = select_walk_forward(
                [t[1] for t in trials], [t[2] for t in trials], oos_slices
            )
            p = {"walk_forward_selected": [grid[i] for i in chosen]}
            trials.append((p, target, run_backtest(df, target, contract, cfg, rolls)))
        for p, target, res in trials:
            res_x2 = run_backtest(df, target, contract_x2, cfg, rolls)
            is_m = slice_metrics(res, [is_slice], cfg)
            oos_m = slice_metrics(res, oos_slices, cfg)
            oos_x2 = slice_metrics(res_x2, oos_slices, cfg)
            trades = extract_trades(res)
            vs_bh = compare_with_bh(res, bh, is_slice, oos_slices)
            gates = {
                "oos_pnl_positive": oos_m["total_pnl_yen"] > 0,
                "improves_bh": any(
                    g is not None and g["ci90_low"] > 0 for g in vs_bh.values()
                ),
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
                    spec.get("day_night_bars"),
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
                    "sharpe_const_notional": bh_oos["sharpe_const_notional"],
                    "max_drawdown_yen": bh_oos["max_drawdown_yen"],
                    "total_cost_yen": bh_oos["total_cost_yen"],
                },
                "vs_bh": vs_bh,
                "trades": trade_stats(trades),
                "gates": gates,
                "passes_gates": all(gates.values()),
            }
            if session_bh is not None:
                session_m = slice_metrics(session_bh, oos_slices, cfg)
                rec["session_bh_oos"] = {
                    **session_m,
                    "sharpe_gain": sharpe_gain(
                        daily_returns(res, oos_slices),
                        daily_returns(session_bh, oos_slices),
                    ),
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


def _oos_sharpe(rec: dict) -> float:
    """Constant-notional OOS Sharpe; old registry rows only have the yen one."""
    oos = rec["oos"]
    return oos.get("sharpe_const_notional", oos["sharpe_on_capital"])


def summary(top: int = 20, registry: Path = REGISTRY) -> str:
    records = load_registry(registry)
    if not records:
        return "レジストリは空。まず experiment.py run で実験を回すこと。"
    # Latest record per trial_id (re-runs supersede, but trial count for
    # multiple-testing purposes counts unique trials ever tried).
    latest = {r["trial_id"]: r for r in records}
    uniq = list(latest.values())
    ranked = sorted(uniq, key=_oos_sharpe, reverse=True)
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
            f"{_oos_sharpe(r):>10.2f} "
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
            f"OOS Sharpe {_oos_sharpe(r)} "
            f"(BH {_oos_sharpe({'oos': r['bh_oos']})})"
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
        best = max(records, key=_oos_sharpe)
        print(f"{args.spec}: {len(records)} trials, gate pass {passed}")
        print(
            f"best OOS: {best['strategy']} "
            f"{json.dumps(best['params'], ensure_ascii=False)} "
            f"Sharpe {_oos_sharpe(best)} "
            f"P&L {best['oos']['total_pnl_yen']:,} yen "
            f"(BH Sharpe {_oos_sharpe({'oos': best['bh_oos']})})"
        )
    else:
        print(summary(args.top, Path(args.registry)))


if __name__ == "__main__":
    main()
