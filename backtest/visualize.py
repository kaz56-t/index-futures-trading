#!/usr/bin/env python3
"""Self-contained HTML backtest report (charts embedded as base64 PNG).

No CDN / no network needed to view. Output goes to results/ (gitignored);
only this generator is committed.

Usage:
    python3 backtest/visualize.py --csv data/nikkei225_daily.csv \
        --start 2000-01-01 \
        --strategy golden_cross --strategy rsi_mean_reversion \
        --strategy 'golden_cross:{"fast":20,"slow":200,"allow_short":false}' \
        --out results/report.html
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _img(b64: str, alt: str) -> str:
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}">'


def strategy_section(
    name: str,
    label: str,
    res: pd.DataFrame,
    bh: pd.DataFrame,
    cfg: Config,
    cost_per_side: float,
) -> str:
    m = metrics(res, cfg)
    trades = extract_trades(res, cost_per_side, cfg.contracts)
    ts = trade_stats(trades)
    parts = [f"<h2>{html.escape(label)}</h2>"]
    rows = [
        ("損益 (円)", f"{m['total_pnl_yen']:,}"),
        ("Sharpe (資本比)", m["sharpe_on_capital"]),
        ("最大ドローダウン (円)", f"{m['max_drawdown_yen']:,}"),
        ("取引数", ts.get("trades", 0)),
        ("勝率 (%)", ts.get("win_rate_pct", "-")),
        ("平均利益 (円)", ts.get("avg_win_yen", "-")),
        ("平均損失 (円)", ts.get("avg_loss_yen", "-")),
        (
            "最良 / 最悪トレード (円)",
            f"{ts.get('best_yen', '-')} / {ts.get('worst_yen', '-')}",
        ),
        ("平均保有日数", ts.get("avg_holding_bars", "-")),
        (
            "ロング損益 / ショート損益 (円)",
            f"{ts.get('long_pnl_yen', 0):,} / {ts.get('short_pnl_yen', 0):,}",
        ),
        ("保有率 (%)", m["exposure_pct"]),
        ("総コスト (円)", f"{m['total_cost_yen']:,}"),
    ]
    parts.append(
        '<p class="guide">見方: まず「損益・Sharpe・最大ドローダウン」を'
        "冒頭の買い持ちと比べる。勝率が高くても平均損失が平均利益より"
        "大きければ全体では負けやすい。ロング/ショート別損益で、"
        "どちら側が足を引っ張っているかを見る。</p>"
    )
    parts.append(
        "<table>"
        + "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
        + "</table>"
    )

    # Equity vs buy-and-hold + drawdown
    fig, axes = plt.subplots(
        2, 1, figsize=(11, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    axes[0].plot(res.index, res["equity_yen"] - cfg.capital_yen, label=name, lw=1.2)
    axes[0].plot(
        bh.index,
        bh["equity_yen"] - cfg.capital_yen,
        label="buy-and-hold",
        lw=1.0,
        alpha=0.7,
    )
    axes[0].axhline(0, color="gray", lw=0.6)
    axes[0].set_ylabel("cumulative P&L (yen)")
    axes[0].legend(loc="upper left")
    axes[0].set_title(f"{label}: equity vs buy-and-hold")
    dd = res["equity_yen"] - res["equity_yen"].cummax()
    axes[1].fill_between(res.index, dd, 0, color="crimson", alpha=0.5)
    axes[1].set_ylabel("drawdown (yen)")
    parts.append(
        '<p class="guide">見方: 上段は累積損益。買い持ち（薄い線）より'
        "上にある期間が勝っている期間、下段の赤い谷がピークからの"
        "落ち込み（ドローダウン）。谷が深く長いほど、実運用で"
        "耐えるのがつらい戦略。</p>"
    )
    parts.append(_img(_png(fig), "equity and drawdown"))

    if not trades.empty:
        # Trade P&L over time, win green / loss red
        fig, ax = plt.subplots(figsize=(11, 3.2))
        colors = np.where(trades["win"], "seagreen", "crimson")
        ax.bar(trades["exit_date"], trades["pnl_yen"], width=18, color=colors)
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_ylabel("trade P&L (yen)")
        ax.set_title(f"{label}: per-trade P&L (green=win, red=loss)")
        parts.append(
            '<p class="guide">見方: 1本の棒が1トレード（緑=勝ち、赤=負け）。'
            "大きな赤が集中する時期、勝ちが一部の大きな緑に依存していないかを見る。</p>"
        )
        parts.append(_img(_png(fig), "per-trade pnl"))

        # Yearly P&L bars + monthly heatmap
        daily = res["pnl_yen"]
        yearly = daily.groupby(daily.index.year).sum()
        fig, ax = plt.subplots(figsize=(11, 3.0))
        ax.bar(
            yearly.index.astype(str),
            yearly.values,
            color=np.where(yearly.values >= 0, "seagreen", "crimson"),
        )
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_ylabel("P&L (yen)")
        ax.set_title(f"{label}: yearly P&L")
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=7)
        parts.append(
            '<p class="guide">見方: 年ごとの損益。特定の年だけ大きく勝って'
            "他は負け、という形は相場環境への依存が強いサイン。</p>"
        )
        parts.append(_img(_png(fig), "yearly pnl"))

        monthly = daily.groupby([daily.index.year, daily.index.month]).sum().unstack()
        monthly = monthly.reindex(columns=range(1, 13))
        fig, ax = plt.subplots(figsize=(11, max(2.4, 0.32 * len(monthly))))
        vmax = np.nanmax(np.abs(monthly.values)) or 1
        im = ax.imshow(
            monthly.values, aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax
        )
        ax.set_xticks(range(12), [str(i) for i in range(1, 13)])
        ax.set_yticks(range(len(monthly)), monthly.index.astype(str), fontsize=7)
        ax.set_xlabel("month")
        ax.set_title(f"{label}: monthly P&L heatmap (yen)")
        fig.colorbar(im, ax=ax, shrink=0.9)
        parts.append(
            '<p class="guide">見方: 縦が年、横が月、緑がプラス・赤がマイナス。'
            "赤の塊が続く期間が、この戦略が苦手な相場環境。</p>"
        )
        parts.append(_img(_png(fig), "monthly heatmap"))

        # Holding-period distribution
        fig, ax = plt.subplots(figsize=(5.5, 3.0))
        ax.hist(
            trades["holding_bars"],
            bins=min(30, max(5, trades["holding_bars"].nunique())),
            color="steelblue",
        )
        ax.set_xlabel("holding bars (days)")
        ax.set_ylabel("trades")
        ax.set_title(f"{label}: holding period")
        parts.append(
            '<p class="guide">見方: 1トレードを何日持つかの分布。'
            "右に長い尾があると、たまに長く捕まるトレードがある。</p>"
        )
        parts.append(_img(_png(fig), "holding period"))

        # Recent trades table (last 30)
        tail = trades.tail(30).copy()
        tail["entry_date"] = tail["entry_date"].dt.strftime("%Y-%m-%d")
        tail["exit_date"] = tail["exit_date"].dt.strftime("%Y-%m-%d")
        for col in ("entry_close", "exit_close"):
            tail[col] = tail[col].map(lambda v: f"{v:,.0f}")
        tail["pnl_yen"] = tail["pnl_yen"].map(lambda v: f"{v:+,}")
        parts.append(
            "<h3>直近30トレード</h3>"
            '<p class="guide">見方: direction は 1=ロング、-1=ショート。'
            "entry_close / exit_close は建てた日・手仕舞いした日の指数終値、"
            "pnl_yen はコスト込み損益（円）。</p>" + tail.to_html(index=False, border=0)
        )
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument(
        "--strategy",
        action="append",
        required=True,
        help="name or name:{json params}; repeatable",
    )
    ap.add_argument("--contract", choices=CONTRACTS, default="nikkei225_micro")
    ap.add_argument("--capital", type=float, default=500_000)
    ap.add_argument("--contracts", type=int, default=1)
    ap.add_argument("--slippage-ticks", type=float, default=1.0)
    ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--out", default="results/report.html")
    args = ap.parse_args()

    df = load_csv(args.csv)
    if args.start:
        df = df[df.index >= args.start]
    if args.end:
        df = df[df.index <= args.end]
    base = CONTRACTS[args.contract]
    contract = Contract(
        base.name,
        base.multiplier,
        base.tick_size,
        base.commission_yen,
        args.slippage_ticks,
    )
    cfg = Config(args.capital, args.contracts, allow_short=not args.long_only)

    bh = run_backtest(df, pd.Series(1.0, index=df.index), contract, cfg)
    bh_m = metrics(bh, cfg)

    sections = []
    for spec in args.strategy:
        name, _, raw = spec.partition(":")
        params = json.loads(raw) if raw else {}
        fn = STRATEGIES[name]
        if "allow_short" in fn.__code__.co_varnames:
            params.setdefault("allow_short", cfg.allow_short)
        res = run_backtest(df, fn(df, **params), contract, cfg)
        label = name + (f" {json.dumps(params, ensure_ascii=False)}" if params else "")
        sections.append(
            strategy_section(name, label, res, bh, cfg, contract.cost_per_contract_side)
        )
        print(label, json.dumps(metrics(res, cfg), ensure_ascii=False))

    period = f"{df.index[0].date()} 〜 {df.index[-1].date()}（{len(df):,}本）"
    doc = f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8">
<title>バックテスト可視化レポート</title>
<style>
:root{{color-scheme:light dark;--bg:#fff;--fg:#222;--border:#ccc;--note:#f4f4f4}}
@media (prefers-color-scheme:dark){{
:root{{--bg:#16181d;--fg:#e8e8e8;--border:#444;--note:#23262d}}}}
body{{font-family:sans-serif;max-width:1150px;margin:2em auto;padding:0 1em;
background:var(--bg);color:var(--fg)}}
img{{max-width:100%;background:#fff;border-radius:6px}}
table{{border-collapse:collapse;margin:1em 0}}
th,td{{border:1px solid var(--border);padding:4px 10px;text-align:left;font-size:14px}}
h2{{border-bottom:2px solid var(--border);padding-bottom:4px;margin-top:2em}}
.note{{background:var(--note);padding:1em;border-radius:6px}}
.guide{{font-size:14px;opacity:.85;margin:.6em 0 .3em}}
</style></head><body>
<h1>バックテスト可視化レポート</h1>
<div class="note">
期間: {period} / データ: {html.escape(args.csv)}<br>
契約: {contract.name} {args.contracts}枚、資本前提 {args.capital:,.0f}円、
コスト片道 {contract.cost_per_contract_side:,.0f}円
（手数料 {contract.commission_yen}円 + スリッページ {args.slippage_ticks}ティック）<br>
買い持ち: 損益 {bh_m["total_pnl_yen"]:,}円、Sharpe {bh_m["sharpe_on_capital"]}、
最大DD {bh_m["max_drawdown_yen"]:,}円<br>
注意: 指数終値ベース（夜間セッション・ベーシス・ロール未反映）、
close-to-close 約定前提。過去実績は将来を保証しない。
</div>
{"".join(sections)}
</body></html>"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
