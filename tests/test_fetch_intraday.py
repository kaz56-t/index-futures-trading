#!/usr/bin/env python3
"""Offline unit tests for backtest/fetch_intraday.py (no network).

Run: python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))
import fetch_intraday as fi  # noqa: E402


def payload(timestamps, closes, volumes=None):
    n = len(timestamps)
    return {
        "chart": {
            "error": None,
            "result": [
                {
                    "timestamp": timestamps,
                    "indicators": {
                        "quote": [
                            {
                                "open": closes,
                                "high": closes,
                                "low": closes,
                                "close": closes,
                                "volume": volumes if volumes is not None else [10] * n,
                            }
                        ]
                    },
                }
            ],
        }
    }


# 2026-12-23T00:00:00Z == 2026-12-23T09:00:00+09:00
T0 = int(datetime(2026, 12, 23, 0, 0, tzinfo=UTC).timestamp())


class TestParse(unittest.TestCase):
    def test_timestamps_converted_to_jst(self):
        df = fi.parse_chart_payload(payload([T0, T0 + 3600], [50000.0, 50100.0]))
        self.assertEqual(
            df["timestamp"].iloc[0].isoformat(), "2026-12-23T09:00:00+09:00"
        )
        self.assertEqual(
            df["timestamp"].iloc[1].isoformat(), "2026-12-23T10:00:00+09:00"
        )
        self.assertEqual(list(df.columns), fi.COLUMNS)

    def test_null_close_rows_dropped(self):
        df = fi.parse_chart_payload(
            payload([T0, T0 + 300, T0 + 600], [50000.0, None, 50200.0])
        )
        self.assertEqual(len(df), 2)
        self.assertEqual(df["close"].tolist(), [50000.0, 50200.0])

    def test_duplicate_timestamps_keep_last_and_sorted(self):
        df = fi.parse_chart_payload(payload([T0 + 300, T0, T0 + 300], [1.0, 2.0, 3.0]))
        self.assertEqual(df["close"].tolist(), [2.0, 3.0])

    def test_current_price_pseudo_bar_dropped_but_half_hour_bar_kept(self):
        # Yahoo appends a pseudo-bar stamped at fetch time (seconds
        # != 0, vol 0). Real 60m bars may start at :30 (US-holiday
        # shortened sessions) and must survive.
        df = fi.parse_chart_payload(
            payload(
                [T0, T0 + 1800, T0 + 3652], [100.0, 101.0, 101.0], volumes=[10, 10, 0]
            )
        )
        self.assertEqual(df["close"].tolist(), [100.0, 101.0])

    def test_error_payload_raises(self):
        with self.assertRaises(ValueError):
            fi.parse_chart_payload(
                {"chart": {"error": {"code": "Not Found"}, "result": None}}
            )

    def test_all_null_raises(self):
        with self.assertRaises(ValueError):
            fi.parse_chart_payload(payload([T0], [None]))


class TestMerge(unittest.TestCase):
    def setUp(self):
        self.a = fi.parse_chart_payload(
            payload([T0, T0 + 300, T0 + 600], [100.0, 101.0, 102.0])
        )

    def test_merge_appends_new_bars(self):
        b = fi.parse_chart_payload(payload([T0 + 900], [103.0]))
        merged = fi.merge_bars(self.a, b)
        self.assertEqual(len(merged), 4)
        self.assertEqual(merged["close"].iloc[-1], 103.0)

    def test_merge_overlap_new_wins(self):
        # Re-fetch revises the still-forming last bar: keep the new value.
        b = fi.parse_chart_payload(payload([T0 + 600, T0 + 900], [999.0, 103.0]))
        merged = fi.merge_bars(self.a, b)
        self.assertEqual(len(merged), 4)
        self.assertEqual(merged["close"].tolist(), [100.0, 101.0, 999.0, 103.0])

    def test_merge_idempotent(self):
        once = fi.merge_bars(self.a, self.a)
        twice = fi.merge_bars(once, self.a)
        pd.testing.assert_frame_equal(once, self.a)
        pd.testing.assert_frame_equal(twice, once)

    def test_merge_onto_empty(self):
        empty = pd.DataFrame(columns=fi.COLUMNS)
        pd.testing.assert_frame_equal(fi.merge_bars(empty, self.a), self.a)


class TestAccumulateRoundTrip(unittest.TestCase):
    def test_write_read_round_trip_and_idempotent_rerun(self):
        bars = fi.parse_chart_payload(
            payload([T0, T0 + 300], [50000.0, 50100.0], volumes=[5, None])
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            first = fi.accumulate("5m", out_dir, fetcher=lambda _i: bars)
            self.assertEqual((first["added"], first["total"]), (2, 2))

            # Second run with identical data adds nothing.
            second = fi.accumulate("5m", out_dir, fetcher=lambda _i: bars)
            self.assertEqual((second["added"], second["total"]), (0, 2))

            raw = (out_dir / "niy_5m.csv").read_text()
            self.assertIn("2026-12-23T09:00:00+09:00", raw)
            back = fi.read_bars(out_dir / "niy_5m.csv")
            self.assertEqual(back["close"].tolist(), [50000.0, 50100.0])
            self.assertEqual(
                back["timestamp"].iloc[0].isoformat(), "2026-12-23T09:00:00+09:00"
            )

    def test_read_missing_file_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            df = fi.read_bars(Path(tmp) / "niy_5m.csv")
            self.assertEqual(len(df), 0)
            self.assertEqual(list(df.columns), fi.COLUMNS)


class TestBuildUrl(unittest.TestCase):
    def test_url_encodes_symbol_and_window(self):
        now = datetime(2026, 12, 23, tzinfo=UTC)
        url = fi.build_url("NIY=F", "60m", 730, now=now)
        self.assertIn("NIY%3DF", url)
        self.assertIn("interval=60m", url)
        self.assertIn(f"period2={int(now.timestamp())}", url)
        # Start sits 1h inside the 730-day retention limit (Yahoo 422s
        # on a start exactly at the boundary).
        self.assertIn(f"period1={int(now.timestamp()) - 730 * 86400 + 3600}", url)


if __name__ == "__main__":
    unittest.main()
