#!/usr/bin/env python3
"""Fetch daily Nikkei 225 index history from a free source.

Primary: Stooq daily CSV (symbol ^NKX).
Fallback: Yahoo Finance chart API (symbol ^N225).

Output: data/nikkei225_daily.csv with columns date,open,high,low,close,volume.
The data/ directory is gitignored: index data is the index provider's /
distributor's property, so we keep raw bars out of the repo and only commit
this fetch script plus summary statistics.

Usage:
    python3 backtest/fetch_data.py [--source stooq|yahoo] [--out PATH]
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (index-futures-trading backtest fetch)"}


def fetch_stooq() -> pd.DataFrame:
    url = "https://stooq.com/q/d/l/?s=%5Enkx&i=d"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        text = r.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.lower() for c in df.columns]
    return df


def apply_adjustment(quote: dict, adj: list) -> dict:
    """Scale open/high/low by adjclose/close so all prices share one basis.

    Replacing only the close would leave a fake open->close move of the
    size of the adjustment, which execution="next_open" books as P&L.
    """
    factor = [
        a / c if a is not None and c else None
        for a, c in zip(adj, quote["close"], strict=True)
    ]
    scaled = {
        col: [
            v * f if v is not None and f is not None else None
            for v, f in zip(quote[col], factor, strict=True)
        ]
        for col in ("open", "high", "low")
    }
    return {**quote, **scaled, "close": adj}


def fetch_yahoo(ticker: str = "^N225") -> pd.DataFrame:
    period1 = int(datetime(1985, 1, 1, tzinfo=UTC).timestamp())
    period2 = int(datetime.now(UTC).timestamp())
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{urllib.parse.quote(ticker)}"
        f"?period1={period1}&period2={period2}&interval=1d&events=div,split"
    )
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        payload = json.loads(r.read().decode("utf-8"))
    result = payload["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    # Adjusted close fixes ETF splits/dividends (e.g. 1306.T TOPIX proxy);
    # for price indices it equals close.
    adj = result["indicators"].get("adjclose", [{}])[0].get("adjclose")
    if adj:
        quote = apply_adjustment(quote, adj)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(result["timestamp"], unit="s", utc=True)
            .tz_convert("Asia/Tokyo")
            .tz_localize(None)
            .normalize(),
            "open": quote["open"],
            "high": quote["high"],
            "low": quote["low"],
            "close": quote["close"],
            "volume": quote.get("volume"),
        }
    )
    return df


def fix_split_jumps(price: pd.Series, threshold: float = 5.0) -> pd.Series:
    """Rescale history before a missing or misplaced split adjustment.

    Yahoo applies some splits on the wrong day (1306.T is 1/10 for two days
    in 2026-03) or not at all. A one-day move beyond ``threshold``-fold is
    treated as a split; its ratio is rounded to a whole number. Smaller
    splits (2:1 to 5:1) are not repaired and still fail ``clean``.
    """
    price = price.astype(float)
    step = price / price.shift(1)
    factor = pd.Series(1.0, index=price.index)
    up, down = step >= threshold, step <= 1 / threshold
    factor[up] = step[up].round()
    factor[down] = 1 / (1 / step[down]).round()
    # each bar is scaled by every split that comes after it
    later = factor[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)
    return price * later


SOURCES = {"stooq": fetch_stooq, "yahoo": fetch_yahoo}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for col in ("open", "high", "low", "close", "volume"):
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = (
        df.dropna(subset=["close"])
        .drop_duplicates(subset="date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    if df.empty:
        raise ValueError("no rows after cleaning")
    if (df["close"] <= 0).any():
        raise ValueError("non-positive closes")
    # Catch broken split adjustments (1306.T adjclose jumps 10x in 2026).
    jump = df["close"].pct_change().abs().max()
    if jump > 0.5:
        raise ValueError(
            f"implausible daily jump {jump:.1%} - split adjustment may be broken"
        )
    return df[["date", "open", "high", "low", "close", "volume"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=[*SOURCES, "auto"], default="auto")
    ap.add_argument(
        "--ticker",
        default="^N225",
        help="Yahoo ticker, e.g. ^N225, ^GSPC, 1306.T (TOPIX proxy)",
    )
    ap.add_argument("--out", default="data/nikkei225_daily.csv")
    args = ap.parse_args()

    order = (
        ["stooq", "yahoo"]
        if args.source == "auto" and args.ticker == "^N225"
        else ["yahoo"]
        if args.source == "auto"
        else [args.source]
    )
    last_err: Exception | None = None
    for name in order:
        try:
            df = clean(fetch_yahoo(args.ticker) if name == "yahoo" else SOURCES[name]())
            break
        except Exception as e:  # noqa: BLE001 - report and try fallback
            print(f"{name}: FAILED ({e})")
            last_err = e
    else:
        raise SystemExit(f"all sources failed: {last_err}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, date_format="%Y-%m-%d")
    print(
        f"source={name} rows={len(df)} "
        f"range={df['date'].iloc[0].date()}..{df['date'].iloc[-1].date()} "
        f"first_close={df['close'].iloc[0]:.2f} "
        f"last_close={df['close'].iloc[-1]:.2f} -> {out}"
    )


if __name__ == "__main__":
    main()
