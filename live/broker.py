"""ブローカー抽象インターフェースとモック実装。

将来 kabuステーションAPI クライアントがこの Broker を実装して
差し替わる想定。今は実発注しないので、テスト・ペーパートレード用の
MockBroker だけがある。

約束ごと:
- 建玉は符号付き枚数で表す（買い +、売り -、なし 0）。
- 注文は client_order_id で冪等にする。同じ ID の再送は
  二重発注にならず、既存の注文結果を返す。
- 秘密情報（APIパスワード等）はここでは扱わない。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    OPEN = "open"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass(frozen=True)
class OrderRequest:
    """発注依頼。成行のみ（指値は実機接続時に拡張する）。"""

    symbol: str
    side: OrderSide
    quantity: int  # 枚数（正の整数）
    client_order_id: str  # 冪等キー

    def __post_init__(self) -> None:
        if self.quantity <= 0:
            raise ValueError("quantity は正の整数")
        if not self.client_order_id:
            raise ValueError("client_order_id が必要（冪等キー）")

    @property
    def signed_quantity(self) -> int:
        return self.quantity if self.side is OrderSide.BUY else -self.quantity


@dataclass
class OrderResult:
    request: OrderRequest
    status: OrderStatus
    filled_quantity: int = 0
    fill_price: float | None = None
    message: str = ""


@dataclass(frozen=True)
class AccountSnapshot:
    """口座の状態。金額は円。"""

    cash_yen: float
    daily_pnl_yen: float  # 当日の損益（実現＋含み。損失上限判定に使う）


class Broker(ABC):
    """発注先の抽象。実機クライアントはこれを実装する。"""

    @abstractmethod
    def get_position(self, symbol: str) -> int:
        """現在の建玉を符号付き枚数で返す。"""
        raise NotImplementedError

    @abstractmethod
    def get_account(self) -> AccountSnapshot:
        raise NotImplementedError

    @abstractmethod
    def place_order(self, request: OrderRequest) -> OrderResult:
        """注文を出す。同じ client_order_id の再送は二重発注しない。"""
        raise NotImplementedError

    @abstractmethod
    def cancel_order(self, client_order_id: str) -> bool:
        """未約定注文を取り消す。取り消せたら True。"""
        raise NotImplementedError

    @abstractmethod
    def open_orders(self, symbol: str) -> list[OrderResult]:
        """未約定注文の一覧。"""
        raise NotImplementedError


@dataclass
class MockBroker(Broker):
    """テスト・ペーパートレード用のモック。

    fill_immediately=True なら注文は即時に全量約定し建玉に反映される。
    False なら未約定のまま残り、cancel_order で取り消せる
    （fill_open_orders() で後から約定させることもできる）。
    損益は自動計算しない。daily_pnl_yen を外から設定して
    リスク管理層の判定をテストする。
    """

    price: float = 60_000.0
    cash_yen: float = 500_000.0
    daily_pnl_yen: float = 0.0
    fill_immediately: bool = True
    _positions: dict[str, int] = field(default_factory=dict)
    _orders: dict[str, OrderResult] = field(default_factory=dict)

    def set_position(self, symbol: str, quantity: int) -> None:
        """テスト用に建玉を直接設定する。"""
        self._positions[symbol] = quantity

    def get_position(self, symbol: str) -> int:
        return self._positions.get(symbol, 0)

    def get_account(self) -> AccountSnapshot:
        return AccountSnapshot(cash_yen=self.cash_yen, daily_pnl_yen=self.daily_pnl_yen)

    def place_order(self, request: OrderRequest) -> OrderResult:
        existing = self._orders.get(request.client_order_id)
        if existing is not None:
            return existing  # 冪等: 二重発注しない
        result = OrderResult(request=request, status=OrderStatus.OPEN)
        self._orders[request.client_order_id] = result
        if self.fill_immediately:
            self._fill(result)
        return result

    def _fill(self, result: OrderResult) -> None:
        req = result.request
        result.status = OrderStatus.FILLED
        result.filled_quantity = req.quantity
        result.fill_price = self.price
        self._positions[req.symbol] = self.get_position(req.symbol) + (
            req.signed_quantity
        )

    def fill_open_orders(self) -> None:
        for result in self._orders.values():
            if result.status is OrderStatus.OPEN:
                self._fill(result)

    def cancel_order(self, client_order_id: str) -> bool:
        result = self._orders.get(client_order_id)
        if result is None or result.status is not OrderStatus.OPEN:
            return False
        result.status = OrderStatus.CANCELLED
        return True

    def open_orders(self, symbol: str) -> list[OrderResult]:
        return [
            r
            for r in self._orders.values()
            if r.request.symbol == symbol and r.status is OrderStatus.OPEN
        ]

    @property
    def orders(self) -> list[OrderResult]:
        """全注文（テスト・記録確認用）。"""
        return list(self._orders.values())
