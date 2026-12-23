"""live/ 発注・リスク管理のモック実装のテスト。

pytest でも、`python3 tests/test_live_risk_layer.py` でも実行できる。
実発注はしない（MockBroker のみ）。
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live import Executor, MockBroker, OrderRequest, OrderSide, RiskConfig  # noqa: E402
from strategies import GoldenCrossStrategy  # noqa: E402


def _executor(broker=None, **config_kwargs):
    broker = broker or MockBroker()
    return Executor(broker, RiskConfig(**config_kwargs)), broker


def test_diff_order_buy_then_flat_then_short():
    ex, broker = _executor()
    r = ex.run_once(1, "d1")
    assert r.order is not None and r.position_after == 1
    r = ex.run_once(1, "d2")  # 目標が同じなら差分なし・発注なし
    assert r.order is None and r.position_after == 1
    r = ex.run_once(0, "d3")
    assert r.order is not None and r.position_after == 0
    r = ex.run_once(-1, "d4")
    assert r.position_after == -1
    r = ex.run_once(1, "d5")  # -1 → +1 は買い2枚
    assert r.order.request.quantity == 2 and r.position_after == 1


def test_idempotent_same_decision_id():
    ex, broker = _executor()
    ex.run_once(1, "same")
    r = ex.run_once(1, "same")
    assert r.skipped_duplicate and len(broker.orders) == 1
    assert broker.get_position(ex.config.symbol) == 1


def test_broker_idempotent_client_order_id():
    broker = MockBroker()
    req = OrderRequest("s", OrderSide.BUY, 1, "oid-1")
    broker.place_order(req)
    broker.place_order(req)
    assert broker.get_position("s") == 1 and len(broker.orders) == 1


def test_max_contracts_clamp():
    ex, broker = _executor(contracts_per_signal=3, max_contracts=2)
    r = ex.run_once(1, "d1")
    assert r.target_contracts == 2 and r.position_after == 2
    assert "最大枚数" in r.reason


def test_daily_loss_limit_flattens_and_halts():
    broker = MockBroker()
    ex, broker = _executor(broker, daily_loss_limit_yen=10_000)
    ex.run_once(1, "d1")
    broker.daily_pnl_yen = -10_000
    r = ex.run_once(1, "d2")  # 上限到達: 解消して停止
    assert r.halted and r.position_after == 0
    r = ex.run_once(1, "d3")  # 停止中は新規建てしない
    assert r.halted and r.order is None and r.position_after == 0


def test_kill_switch_flattens_and_halts():
    ex, broker = _executor()
    ex.run_once(-1, "d1")
    ex.set_kill_switch(True)
    r = ex.run_once(-1, "d2")
    assert r.halted and r.position_after == 0
    r = ex.run_once(1, "d3")
    assert r.halted and r.position_after == 0


def test_position_mismatch_halts_without_order():
    broker = MockBroker()
    broker.set_position("nikkei225_micro", 2)  # 想定外の建玉
    ex = Executor(broker, RiskConfig(), expected_position=0)
    assert ex.reconcile_on_startup() is not None
    r = ex.run_once(1, "d1")
    assert r.halted and r.order is None
    assert broker.get_position("nikkei225_micro") == 2  # 勝手に触らない


def test_mismatch_detected_mid_run():
    ex, broker = _executor()
    ex.run_once(1, "d1")
    broker.set_position(ex.config.symbol, -1)  # 外部要因で建玉が変わった
    r = ex.run_once(1, "d2")
    assert r.halted and "建玉不一致" in r.reason and r.order is None


def test_open_order_blocks_new_order_and_cancel():
    broker = MockBroker(fill_immediately=False)
    ex, broker = _executor(broker)
    r = ex.run_once(1, "d1")
    assert r.order is not None and r.position_after == 0  # 未約定
    r = ex.run_once(0, "d2")  # 未約定注文がある間は発注しない
    assert r.order is None and "未約定" in r.reason
    assert broker.cancel_order("d1")
    assert not broker.cancel_order("d1")  # 二重取消は False
    r = ex.run_once(1, "d3")
    assert r.order is not None
    broker.fill_open_orders()
    assert broker.get_position(ex.config.symbol) == 1


def test_run_strategy_and_record(tmp_path):
    idx = pd.bdate_range("2026-01-01", periods=40)
    bars = pd.DataFrame({"close": [100.0 + i for i in range(40)]}, index=idx)
    record = tmp_path / "signals.jsonl"
    ex = Executor(MockBroker(), RiskConfig(), record_path=record)
    r = ex.run_strategy(GoldenCrossStrategy(fast=5, slow=25, allow_short=False), bars)
    assert r.signal == 1.0 and r.position_after == 1
    lines = record.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["signal"] == 1.0 and rec["order"]["side"] == "buy"


def test_config_from_json(tmp_path):
    path = tmp_path / "risk.json"
    path.write_text(
        json.dumps({"max_contracts": 3, "daily_loss_limit_yen": 5000}),
        encoding="utf-8",
    )
    cfg = RiskConfig.from_json_file(path)
    assert cfg.max_contracts == 3 and cfg.daily_loss_limit_yen == 5000
    path.write_text(json.dumps({"unknown_key": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        RiskConfig.from_json_file(path)


def test_invalid_signal_rejected():
    ex, _ = _executor()
    with pytest.raises(ValueError):
        ex.run_once(2, "d1")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
