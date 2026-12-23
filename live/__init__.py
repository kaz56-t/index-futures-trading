"""実発注まわり（現在はモックのみ、実発注はしない）。

- broker: ブローカー抽象インターフェースとモック実装
- risk: リスク管理層（最大枚数、日次損失上限、キルスイッチ、建玉照合）
- executor: 戦略の判断をリスク管理層を通して注文に変える実行部
"""

from .broker import (
    AccountSnapshot,
    Broker,
    MockBroker,
    OrderRequest,
    OrderResult,
    OrderSide,
    OrderStatus,
)
from .executor import Executor, RunResult
from .risk import RiskConfig, RiskDecision, RiskManager

__all__ = [
    "AccountSnapshot",
    "Broker",
    "Executor",
    "MockBroker",
    "OrderRequest",
    "OrderResult",
    "OrderSide",
    "OrderStatus",
    "RiskConfig",
    "RiskDecision",
    "RiskManager",
    "RunResult",
]
