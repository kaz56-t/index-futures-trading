#!/usr/bin/env python3
"""Accumulate intraday bars for CME Nikkei futures (Yahoo ``NIY=F``).

Why this exists (see docs/data-sources.md):
Yahoo only keeps 60 days of 5m/15m bars and 730 days of 60m bars, so
anything we want to use later has to be fetched now and appended to a
local store. Re-running is idempotent: bars are deduplicated by
timestamp (newest fetch wins), so a daily run just extends the tail
and refreshes the still-forming last bar of the previous run.

Caveats, do not forget them when reading results:
- ``NIY=F`` is the CME (Globex) yen-denominated Nikkei futures
  contract, NOT the OSE contract we would actually trade. Sessions,
  liquidity, holidays and roll timing differ. This is for hourly /
  minute pipeline prototyping, not final strategy validation.
- The Yahoo chart endpoint is an unofficial API. Keep requests to a
  low frequency (once a day is plenty), personal research use only,
  no redistribution. Raw bars stay under data/ which is gitignored;
  never commit them.
- Timestamps are bar *start* times, stored as JST ISO 8601 with
  offset (e.g. 2026-12-23T09:00:00+09:00). The final aligned bar of
  a fetch may still be forming; the next run overwrites it via
  keep-last dedupe. Consumers that need only completed bars should
  drop the last bar themselves. Yahoo also appends a pseudo-bar at
  the current time (unaligned timestamp, O=H=L=C, volume 0); rows
  not aligned to the interval boundary are dropped so they do not
  accumulate as junk timestamps.

Output: data/intraday/niy_{5m,15m,60m}.csv with columns
timestamp,open,high,low,close,volume.

Usage:
    python3 backtest/fetch_intraday.py [--intervals 5m,15m,60m]
                                       [--out-dir data/intraday]
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (index-futures-trading backtest fetch)"}
SYMBOL = "NIY=F"
# Yahoo retention limits (measured 2026-12-23): 5m/15m = 60 days,
# 60m = 730 days. Fetch the full window every time; dedupe makes the
# overlap harmless and self-healing if a few daily runs are missed.
LOOKBACK_DAYS = {"5m": 60, "15m": 60, "60m": 730}
COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def build_url(
    symbol: str, interval: str, lookback_days: int, now: datetime | None = None
) -> str:
    now = now or datetime.now(UTC)
    period2 = int(now.timestamp())
    # Yahoo rejects a start exactly at the retention limit (HTTP 422,
    # "must be within the last N days") because by the time the server
    # processes the request it is already past it. Stay 1h inside.
    period1 = int((now - timedelta(days=lookback_days, hours=-1)).timestamp())
    query = urllib.parse.urlencode(
        {
            "period1": period1,
            "period2": period2,
            "interval": interval,
        }
    )
    return (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{urllib.parse.quote(symbol, safe='')}?{query}"
    )


def parse_chart_payload(payload: dict) -> pd.DataFrame:
    """Yahoo chart JSON -> tidy bars (JST timestamps, null closes dropped).

    Rows with seconds != 0 are dropped: Yahoo appends a current-price
    pseudo-bar stamped at fetch time (O=H=L=C, volume 0), while real
    bars always start on a whole minute (60m bars may start at :30 on
    US-holiday shortened sessions, so hour-alignment is not a filter).
    """
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"yahoo chart error: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise ValueError("yahoo chart response has no result")
    result = results[0]
    timestamps = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(
                "Asia/Tokyo"
            ),
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
        }
    )
    for col in COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["timestamp"].dt.second == 0]
    df = (
        df.dropna(subset=["close"])
        .drop_duplicates(subset="timestamp", keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    if df.empty:
        raise ValueError("no bars after parsing (all closes null?)")
    return df[COLUMNS]


def fetch_interval(
    interval: str, symbol: str = SYMBOL, now: datetime | None = None
) -> pd.DataFrame:
    """Network fetch for one interval. Kept thin; parsing is separate."""
    url = build_url(symbol, interval, LOOKBACK_DAYS[interval], now=now)
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            payload = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # Yahoo puts the useful reason in the JSON body, e.g. the
        # retention-limit message on HTTP 422. Surface it.
        body = e.read().decode("utf-8", "replace")
        try:
            detail = json.loads(body)["chart"]["error"]["description"]
        except (ValueError, KeyError, TypeError):
            detail = body[:200]
        raise RuntimeError(f"HTTP {e.code} for {interval}: {detail}") from e
    return parse_chart_payload(payload)


def merge_bars(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Append new bars onto existing, dedupe by timestamp (new wins).

    Idempotent: merging the same frame twice changes nothing.
    """
    if existing is None or len(existing) == 0:
        merged = new.copy()
    else:
        merged = pd.concat([existing, new], ignore_index=True)
    merged = (
        merged.dropna(subset=["close"])
        .drop_duplicates(subset="timestamp", keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return merged[COLUMNS]


def read_bars(path: Path) -> pd.DataFrame:
    """Read a previously accumulated CSV; empty frame if none exists yet."""
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("Asia/Tokyo")
    for col in COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[COLUMNS]


def write_bars(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    # %z gives +0900; insert the colon for strict ISO 8601 (+09:00).
    out["timestamp"] = out["timestamp"].str.replace(
        r"([+-]\d{2})(\d{2})$", r"\1:\2", regex=True
    )
    out.to_csv(path, index=False)


def accumulate(interval: str, out_dir: Path, fetcher=fetch_interval) -> dict:
    """Fetch one interval and merge-append it into out_dir. Returns summary."""
    path = out_dir / f"niy_{interval}.csv"
    existing = read_bars(path)
    fetched = fetcher(interval)
    merged = merge_bars(existing, fetched)
    write_bars(merged, path)
    return {
        "interval": interval,
        "path": str(path),
        "fetched": len(fetched),
        "added": len(merged) - len(existing),
        "total": len(merged),
        "first": merged["timestamp"].iloc[0],
        "last": merged["timestamp"].iloc[-1],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--intervals",
        default=",".join(LOOKBACK_DAYS),
        help="comma-separated subset of 5m,15m,60m",
    )
    ap.add_argument("--out-dir", default="data/intraday")
    args = ap.parse_args()

    intervals = [s.strip() for s in args.intervals.split(",") if s.strip()]
    unknown = [s for s in intervals if s not in LOOKBACK_DAYS]
    if unknown:
        ap.error(f"unknown intervals: {unknown} (choose from {list(LOOKBACK_DAYS)})")

    failures = 0
    for interval in intervals:
        try:
            s = accumulate(interval, Path(args.out_dir))
        except Exception as e:  # noqa: BLE001 - report, keep other intervals going
            failures += 1
            print(f"{interval}: FAILED ({type(e).__name__}: {e})")
            continue
        print(
            f"{interval}: fetched={s['fetched']} added={s['added']} "
            f"total={s['total']} "
            f"range={s['first'].isoformat()}..{s['last'].isoformat()} "
            f"-> {s['path']}"
        )
    if failures:
        raise SystemExit(f"{failures}/{len(intervals)} intervals failed")


if __name__ == "__main__":
    main()
