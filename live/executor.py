"""実行部: 戦略の判断を、リスク管理層を通して注文に変える。

流れ（run_once 1回分）:
1. ブローカーの現在建玉・口座状態を取得
2. 想定建玉と照合（不一致なら止まる）
3. リスク管理層が目標建玉を決める（最大枚数・損失上限・キルスイッチ）
4. 目標と現在建玉の差分だけ発注する
5. 判断と結果を記録する（JSONL、任意）

冪等性:
- decision_id（判断の識別子）が同じ run_once は二度発注しない。
  既定では戦略名＋最新バーの時刻＋シグナルから作る。
- 注文自体も client_order_id=decision_id でブローカー側でも冪等。
- 未約定注文が残っている間は新規発注しない（二重発注防止）。

実発注はしない。ブローカーはモック（将来 kabuステーションAPI
クライアントに差し替わる）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from strategies.base import Strategy

from .broker import Broker, OrderRequest, OrderResult, OrderSide
from .risk import RiskConfig, RiskManager


@dataclass
class RunResult:
    decision_id: str
    signal: float
    position_before: int
    target_contracts: int
    position_after: int
    halted: bool
    reason: str
    order: OrderResult | None = None
    skipped_duplicate: bool = False


class Executor:
    def __init__(
        self,
        broker: Broker,
        config: RiskConfig | None = None,
        expected_position: int | None = None,
        record_path: str | Path | None = None,
    ) -> None:
        self.broker = broker
        self.risk = RiskManager(config)
        self.config = self.risk.config
        # 想定建玉。None なら初回実行時に実際の建玉を採用する。
        # 再起動時は前回の想定建玉を渡すと、照合で不一致を検出できる。
        self.expected_position = expected_position
        self.record_path = Path(record_path) if record_path else None
        self._processed: dict[str, RunResult] = {}
        self._halted = False
        self._halt_reason = ""
        # 停止時に建玉を解消してよいか。損失上限・キルスイッチでは解消するが、
        # 建玉不一致では想定外の建玉を勝手に触らない。
        self._halt_flatten = False

    @property
    def halted(self) -> bool:
        return self._halted

    def set_kill_switch(self, on: bool) -> None:
        self.risk.set_kill_switch(on)

    def reconcile_on_startup(self) -> str | None:
        """再起動時の建玉照合。不一致なら停止状態にして理由を返す。"""
        if self.expected_position is None:
            return None
        actual = self.broker.get_position(self.config.symbol)
        problem = self.risk.reconcile(self.expected_position, actual)
        if problem:
            self._halt(problem)
        return problem

    def _halt(self, reason: str, flatten: bool = False) -> None:
        self._halted = True
        self._halt_reason = reason
        self._halt_flatten = flatten

    def run_strategy(
        self, strategy: Strategy, bars: pd.DataFrame, decision_id: str | None = None
    ) -> RunResult:
        """戦略の最新判断で1回実行する。"""
        signal = strategy.latest_target(bars)
        if decision_id is None:
            decision_id = f"{strategy.name}:{bars.index[-1]}:{signal:+.0f}"
        return self.run_once(signal, decision_id)

    def run_once(self, signal: float, decision_id: str) -> RunResult:
        """シグナル（-1/0/+1）で1回実行する。同じ decision_id は冪等。"""
        if decision_id in self._processed:
            prev = self._processed[decision_id]
            return RunResult(
                decision_id=decision_id,
                signal=prev.signal,
                position_before=prev.position_before,
                target_contracts=prev.target_contracts,
                position_after=self.broker.get_position(self.config.symbol),
                halted=prev.halted,
                reason="同じ判断の再実行のため発注しない",
                order=prev.order,
                skipped_duplicate=True,
            )

        symbol = self.config.symbol
        before = self.broker.get_position(symbol)
        if self.expected_position is None:
            self.expected_position = before

        # 停止中は、建玉が残っていれば解消だけ試みる
        if self._halted:
            result = self._flatten_or_stay(signal, decision_id, before)
            return self._finish(result)

        # 建玉照合（想定と違う建玉のまま差分発注しない）
        problem = self.risk.reconcile(self.expected_position, before)
        if problem:
            self._halt(problem)
            result = RunResult(
                decision_id, signal, before, before, before, True, problem
            )
            return self._finish(result)

        # 未約定注文が残っている間は新規発注しない
        if self.broker.open_orders(symbol):
            result = RunResult(
                decision_id,
                signal,
                before,
                before,
                before,
                False,
                "未約定注文があるため発注しない",
            )
            return self._finish(result)

        account = self.broker.get_account()
        decision = self.risk.decide(signal, before, account.daily_pnl_yen)
        order = self._order_diff(decision.target_contracts, before, decision_id)
        after = self.broker.get_position(symbol)
        self.expected_position = after
        if decision.halted:
            self._halt(decision.reason, flatten=True)
        result = RunResult(
            decision_id=decision_id,
            signal=signal,
            position_before=before,
            target_contracts=decision.target_contracts,
            position_after=after,
            halted=decision.halted,
            reason=decision.reason,
            order=order,
        )
        return self._finish(result)

    def _flatten_or_stay(
        self, signal: float, decision_id: str, before: int
    ) -> RunResult:
        order = (
            self._order_diff(0, before, decision_id)
            if before != 0 and self._halt_flatten
            else None
        )
        after = self.broker.get_position(self.config.symbol)
        self.expected_position = after
        return RunResult(
            decision_id=decision_id,
            signal=signal,
            position_before=before,
            target_contracts=0 if self._halt_flatten else before,
            position_after=after,
            halted=True,
            reason=f"停止中: {self._halt_reason}",
            order=order,
        )

    def _order_diff(
        self, target: int, current: int, decision_id: str
    ) -> OrderResult | None:
        diff = target - current
        if diff == 0:
            return None
        return self.broker.place_order(
            OrderRequest(
                symbol=self.config.symbol,
                side=OrderSide.BUY if diff > 0 else OrderSide.SELL,
                quantity=abs(diff),
                client_order_id=decision_id,
            )
        )

    def _finish(self, result: RunResult) -> RunResult:
        self._processed[result.decision_id] = result
        self._record(result)
        return result

    def _record(self, result: RunResult) -> None:
        if self.record_path is None:
            return
        record = {
            "time": datetime.now(UTC).isoformat(),
            "decision_id": result.decision_id,
            "signal": result.signal,
            "position_before": result.position_before,
            "target_contracts": result.target_contracts,
            "position_after": result.position_after,
            "halted": result.halted,
            "reason": result.reason,
            "order": None
            if result.order is None
            else {
                "side": result.order.request.side.value,
                "quantity": result.order.request.quantity,
                "status": result.order.status.value,
                "fill_price": result.order.fill_price,
            },
        }
        self.record_path.parent.mkdir(parents=True, exist_ok=True)
        with self.record_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
