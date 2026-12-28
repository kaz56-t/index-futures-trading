#!/usr/bin/env python3
"""つなぎ足の限月切り替え（ロール）の段差を、指数との差から推定する。

225Labo のつなぎ足は価格調整をしていない。四半期限月の SQ 日
（3・6・9・12月の第2金曜）の取引日から次の限月の価格に切り替わり、
配当と金利の分だけ価格が跳ぶ（3月・9月は配当落ちのため大きく下がる）。
実際にロールする人はこの段差では損益が出ないので、損益から除く必要がある。

限月別の価格は手元にないため、先物終値と指数終値の比（ベーシス）の
中央値を SQ 日の前後5営業日で比べ、その変化を段差とみなす。1回ごとの
値には推定誤差がある。

    uv run python backtest/estimate_rolls.py \\
        --futures data/225labo/n225_daily.csv \\
        --index data/nikkei225_daily.csv --out data/225labo/n225_rolls.csv

出力（date, gap_ratio）は実験 spec の data.rolls に指定する。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest import load_csv  # noqa: E402

WINDOW = 5


def quarterly_sq_dates(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """3・6・9・12月の第2金曜。"""
    fridays = pd.date_range(start, end, freq="WOM-2FRI")
    return [d for d in fridays if d.month % 3 == 0]


def estimate_rolls(futures: pd.Series, index: pd.Series) -> pd.Series:
    """SQ 日 -> 段差（新限月 / 旧限月 - 1）。"""
    basis = (futures / index).dropna()
    gaps = {}
    for sq in quarterly_sq_dates(basis.index[0], basis.index[-1]):
        i = basis.index.searchsorted(sq)
        before, after = basis.iloc[max(i - WINDOW, 0) : i], basis.iloc[i : i + WINDOW]
        if len(before) < WINDOW or len(after) < WINDOW:
            continue
        gaps[sq] = after.median() / before.median() - 1
    return pd.Series(gaps, name="gap_ratio", dtype=float).rename_axis("date")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--futures", default="data/225labo/n225_daily.csv")
    ap.add_argument("--index", default="data/nikkei225_daily.csv")
    ap.add_argument("--out", default="data/225labo/n225_rolls.csv")
    args = ap.parse_args()
    rolls = estimate_rolls(
        load_csv(args.futures)["close"], load_csv(args.index)["close"]
    )
    rolls.to_csv(args.out)
    by_month = (rolls * 1e4).groupby(rolls.index.month).median().round(1)
    print(f"{len(rolls)} rolls -> {args.out}")
    print(f"月別の中央値 (bp): {by_month.to_dict()}")


if __name__ == "__main__":
    main()
