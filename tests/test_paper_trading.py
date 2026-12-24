"""live/paper.py ペーパートレードのテスト。

pytest でも、`python3 tests/test_paper_trading.py` でも実行できる。
実発注はしない（モックのみ）。価格データはテスト内で作る。
"""

import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live.paper import (  # noqa: E402
    PaperConfig,
    StaleDataError,
    check_bar_freshness,
    format_summary,
    load_records,
    record_actual_fill,
    run_paper_day,
    summarize,
)


def _bars(closes, start="2026-12-01"):
    dates = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame({"date": dates, "close": closes})


def _rising(n=40):
    return _bars([60_000 + i * 100 for i in range(n)])


def _run(bars, path):
    """最新バーの日付を実行日として回す（データ鮮度チェックを決定的に通す）。"""
    last = pd.to_datetime(bars["date"]).max().date()
    return run_paper_day(bars, path, today=last)


def test_run_records_signal_position_and_cost():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "paper.jsonl"
        record = _run(_rising(), path)
        # 上昇トレンドなのでゴールデンクロスは買い、1枚建てる
        assert record["signal"] == 1
        assert record["position_before"] == 0
        assert record["position_after"] == 1
        assert record["order"]["side"] == "buy"
        # 想定約定価格 = 終値 + 1ティック（5円）、コスト = 11 + 5*10 = 61円
        assert record["order"]["assumed_fill_price"] == record["close"] + 5
        assert record["cost_yen"] == 61
        assert record["cumulative_pnl_yen"] == -61
        assert load_records(path)[0]["bar_date"] == record["bar_date"]


def test_same_day_rerun_is_idempotent():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "paper.jsonl"
        _run(_rising(), path)
        again = _run(_rising(), path)
        assert again["skipped_duplicate"] is True
        assert len(load_records(path)) == 1


def test_next_day_marks_pnl_and_holds():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "paper.jsonl"
        bars = _rising(40)
        _run(bars, path)
        # 翌営業日、終値が200円上がった状態で再実行
        bars2 = _rising(41)
        bars2.loc[bars2.index[-1], "close"] = bars["close"].iloc[-1] + 200
        record = _run(bars2, path)
        assert record["position_before"] == 1
        assert record["position_after"] == 1
        assert record["order"] is None  # 目標が同じなら取引しない
        # 含み益 200円 * 10円/ポイント = 2,000円
        assert record["mark_pnl_yen"] == 2_000
        assert record["cumulative_pnl_yen"] == 2_000 - 61


def test_daily_loss_limit_flattens():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "paper.jsonl"
        bars = _rising(40)
        _run(bars, path)
        # 翌日に2,000円下げると含み損 20,000円で損失上限1万円に到達
        bars2 = _rising(41)
        bars2.loc[bars2.index[-1], "close"] = bars["close"].iloc[-1] - 2_000
        record = _run(bars2, path)
        assert record["halted"] is True
        assert record["position_after"] == 0
        assert record["order"]["side"] == "sell"


def test_record_actual_fill_and_deviation():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "paper.jsonl"
        record = _run(_rising(), path)
        assumed = record["order"]["assumed_fill_price"]
        updated = record_actual_fill(path, record["bar_date"], assumed + 10)
        assert updated["deviation_points"] == 10
        assert updated["deviation_yen_per_contract"] == 100
        summary = summarize(load_records(path))
        assert summary["deviation_count"] == 1
        assert summary["deviation_mean_abs_points"] == 10


def test_record_actual_fill_rejects_no_order_day():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "paper.jsonl"
        bars = _rising(40)
        _run(bars, path)
        record = _run(_rising(41), path)  # 注文なしの日
        with pytest.raises(ValueError):
            record_actual_fill(path, record["bar_date"], 60_000)


def test_summary_counts_trades_and_position():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "paper.jsonl"
        _run(_rising(40), path)
        _run(_rising(41), path)
        summary = summarize(load_records(path))
        assert summary["days"] == 2
        assert summary["trade_count"] == 1
        assert summary["position"] == 1
        assert "候補戦略ではない" in format_summary(summary)


def test_summary_empty():
    assert summarize([]) == {"days": 0}
    assert "記録がまだない" in format_summary(summarize([]))


def test_config_from_json_rejects_unknown_key():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "config.json"
        path.write_text('{"fast": 3, "unknown": 1}', encoding="utf-8")
        with pytest.raises(ValueError):
            PaperConfig.from_json_file(path)
        path.write_text('{"fast": 3, "slow": 10}', encoding="utf-8")
        config = PaperConfig.from_json_file(path)
        assert config.fast == 3 and config.slow == 10


def test_stale_data_is_rejected_and_not_recorded():
    # 2026-12-21(月)バーで12-24(木)実行: 平日換算3日遅れ → 止まる
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "paper.jsonl"
        bars = _bars([60_000 + i * 100 for i in range(40)], start="2026-10-27")
        assert pd.to_datetime(bars["date"]).max().date() == date(2026, 12, 21)
        with pytest.raises(StaleDataError, match="期待する最新バーは 2026-12-22 以降"):
            run_paper_day(bars, path, today=date(2026, 12, 24))
        assert load_records(path) == []


def test_fresh_data_passes_and_allow_stale_overrides():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "paper.jsonl"
        bars = _bars([60_000 + i * 100 for i in range(40)], start="2026-10-27")
        # 前日バー（12-22実行で最新12-21）は許容範囲
        record = run_paper_day(bars, path, today=date(2026, 12, 22))
        assert record["bar_date"] == "2026-12-21"
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "paper.jsonl"
        bars = _bars([60_000 + i * 100 for i in range(40)], start="2026-10-27")
        record = run_paper_day(bars, path, today=date(2026, 12, 24), allow_stale=True)
        assert record["bar_date"] == "2026-12-21"


def test_weekend_and_holiday_lag():
    # 金曜バー→月曜実行は遅れ1日で通る（週末は数えない）
    assert check_bar_freshness(date(2026, 12, 18), date(2026, 12, 21)) == 1
    # 金曜バー→火曜実行（月曜祝日明け想定）は遅れ2日で通る
    assert check_bar_freshness(date(2026, 12, 18), date(2026, 12, 22)) == 2
    # 金曜バー→水曜実行は遅れ3日で止まる
    with pytest.raises(StaleDataError):
        check_bar_freshness(date(2026, 12, 18), date(2026, 12, 23))
    # 当日バーは遅れ0
    assert check_bar_freshness(date(2026, 12, 24), date(2026, 12, 24)) == 0
    # 未来のバーはエラー
    with pytest.raises(StaleDataError):
        check_bar_freshness(date(2026, 12, 25), date(2026, 12, 24))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
