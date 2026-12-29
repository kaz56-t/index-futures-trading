"""kabuステーションAPIで指数ETFの現物を売買するクライアント。

接続・認証・環境の切り替えは live/kabu.py と共通（既定は検証環境）。
発注は POST /sendorder（現物・信用）を使い、現物の成行だけを出す。

発注前に必ず確かめること（1つでも外れたら発注しない）:
- 銘柄が許可リスト（INDEX_ETFS）にある。会社の制約で個別株は禁止、
  指数のみ可なので、リスト外は設定でも許可できない
- 東証の取引時間内（前場 9:00-11:30、後場 12:30-15:25）。時間外の注文は
  次の営業日に持ち越されるため出さない。有効期限も当日を明示する
- 数量が売買単位の倍数
- 同じ銘柄の未約定注文がない
- 買い: 買った後の保有額が上限以内で、買付可能額が足りる
- 売り: 保有数量の範囲内（信用の売り建てはしない）

金額の判定は現在値での概算。成行なので実際の約定額は多少ずれる。

応答が途切れて受付の可否が分からない注文は、同じ client_order_id では
再送しない（二重発注防止）。別のIDで出し直す前にアプリで確認すること。
"""

from __future__ import annotations

import argparse
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, time
from typing import Any

from live.broker import (
    AccountSnapshot,
    OrderRequest,
    OrderResult,
    OrderSide,
    OrderStatus,
)
from live.kabu import JST, KabuApiError, KabuBroker, KabuConfig, Transport

# 日経平均・TOPIXにそのまま連動するETF（レバレッジ・インバース・業種別・
# 高配当などは入れない）。出典: JPX ETF銘柄一覧（2026-12-29確認）
# https://www.jpx.co.jp/equities/products/etfs/issues/01-01.html
INDEX_ETFS = {
    "1320": "iFreeETF 日経225（年1回決算型）",
    "1321": "NEXT FUNDS 日経225連動型",
    "1329": "iシェアーズ・コア 日経225",
    "1330": "上場インデックスファンド225",
    "1346": "MAXIS 日経225",
    "1397": "SMDAM 日経225",
    "1578": "上場インデックスファンド日経225（ミニ）",
    "2525": "NZAM ETF 日経225",
    "2624": "iFreeETF 日経225（年4回決算型）",
    "632A": "グローバルX 日経225",
    "1305": "iFreeETF TOPIX（年1回決算型）",
    "1306": "NEXT FUNDS TOPIX連動型",
    "1308": "上場インデックスファンドTOPIX",
    "1348": "MAXIS トピックス",
    "1473": "One ETF トピックス",
    "1475": "iシェアーズ・コア TOPIX",
    "2524": "NZAM ETF TOPIX",
    "2557": "SMDAM トピックス",
    "2625": "iFreeETF TOPIX（年4回決算型）",
    "630A": "ニッセイETF TOPIX（年4回決算型）",
}

EXCHANGE_TSE = 1  # 銘柄情報・時価の照会用（照会はSORを受け付けない）
EXCHANGE_SOR = 9  # 発注用。SOR注文なら手数料無料


@dataclass
class EtfConfig:
    """現物ETFの発注設定。"""

    max_position_yen: float = 500_000  # 1銘柄の保有額の上限（買いのみ判定）
    account_type: int = 4  # 口座種別: 4=特定、2=一般
    fund_type: str = "02"  # 買付時の預り区分: 02=保護、AA=信用代用


@dataclass(frozen=True)
class EtfOrderPlan:
    """確認を通った注文の内容（まだ発注していない）。"""

    symbol: str
    name: str
    side: OrderSide
    quantity: int
    price: float  # 判定に使った現在値
    position_before: int

    @property
    def estimated_yen(self) -> float:
        return self.price * self.quantity


def check_tse_session(now: datetime) -> None:
    """東証のザラ場でなければエラー。祝日は判定しない（当日期限の指定で拒否される想定、実機未確認）。"""
    local = now.astimezone(JST)
    t = local.time()
    morning = time(9, 0) <= t < time(11, 30)
    afternoon = time(12, 30) <= t < time(15, 25)
    if local.weekday() >= 5 or not (morning or afternoon):
        raise KabuApiError(f"東証の取引時間外です（JST {local:%m/%d %H:%M}）")


class KabuEtfBroker(KabuBroker):
    """指数ETFの現物だけを扱う Broker 実装。数量の単位は口。"""

    PRODUCT = "1"  # 現物

    def __init__(
        self,
        config: KabuConfig | None = None,
        etf_config: EtfConfig | None = None,
        transport: Transport | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        super().__init__(config=config, transport=transport, now=now)
        self.etf_config = etf_config or EtfConfig()
        # 送信したが受付の可否が分からない注文の client_order_id
        self._uncertain: set[str] = set()

    # --- 照会 ---------------------------------------------------------
    def resolve_symbol(self, symbol: str) -> str:
        if symbol not in INDEX_ETFS:
            raise KabuApiError(
                f"許可リストにない銘柄です: {symbol}（指数ETFのみ取引できます）"
            )
        return symbol

    def _positions(self, symbol: str) -> list[dict[str, Any]]:
        """対象銘柄のうち、設定した口座種別の保有分だけを返す。"""
        return [
            p
            for p in super()._positions(symbol)
            if str(p.get("Symbol")) == symbol
            and int(p.get("AccountType") or 0) == self.etf_config.account_type
        ]

    def get_position(self, symbol: str) -> int:
        # 現物は必ず買い持ちなので売買区分（Side）は見ない
        return sum(int(float(p.get("LeavesQty") or 0)) for p in self._positions(symbol))

    def _board(self, symbol: str) -> dict[str, Any]:
        code = self.resolve_symbol(symbol)
        board = self._request("GET", f"/board/{code}@{EXCHANGE_TSE}") or {}
        if not float(board.get("CurrentPrice") or 0) > 0:
            raise KabuApiError(f"現在値を取得できません: {symbol}")
        return board

    def trading_unit(self, symbol: str) -> int:
        code = self.resolve_symbol(symbol)
        info = self._request("GET", f"/symbol/{code}@{EXCHANGE_TSE}") or {}
        unit = int(float(info.get("TradingUnit") or 0))
        if unit <= 0:
            raise KabuApiError(f"売買単位を取得できません: {symbol}")
        return unit

    def buying_power(self) -> float:
        """証券口座の現金で買える額（auじぶん銀行の残高は含めない）。"""
        wallet = self._request("GET", "/wallet/cash") or {}
        value = wallet.get("AuKCStockAccountWallet")
        if value is None:
            value = wallet.get("StockAccountWallet")
        if value is None:
            raise KabuApiError("現物買付可能額を取得できません")
        return float(value)

    def get_account(self) -> AccountSnapshot:
        """買付可能額と当日損益を返す。

        当日損益は「保有口数×前日比」の概算。残高照会の評価損益は買値からの
        累計なので使わない。当日に売買した分は正確に反映されない。
        """
        pnl = 0.0
        for symbol in INDEX_ETFS:
            qty = self.get_position(symbol)
            if qty:
                board = self._board(symbol)
                previous = float(board.get("PreviousClose") or 0)
                if previous <= 0:
                    raise KabuApiError(f"前日終値を取得できません: {symbol}")
                pnl += qty * (float(board["CurrentPrice"]) - previous)
        return AccountSnapshot(cash_yen=self.buying_power(), daily_pnl_yen=pnl)

    # --- 発注 ---------------------------------------------------------
    def plan_order(self, request: OrderRequest) -> EtfOrderPlan:
        """発注前の確認をすべて行い、注文内容を返す（発注はしない）。"""
        symbol = self.resolve_symbol(request.symbol)
        check_tse_session(self._now())
        unit = self.trading_unit(symbol)
        if request.quantity % unit:
            raise KabuApiError(f"数量は売買単位（{unit}口）の倍数にしてください")
        if self.open_orders(symbol):
            raise KabuApiError(f"未約定注文が残っています: {symbol}")
        positions = self._positions(symbol)
        held = sum(int(float(p.get("LeavesQty") or 0)) for p in positions)
        price = float(self._board(symbol)["CurrentPrice"])
        plan = EtfOrderPlan(
            symbol=symbol,
            name=INDEX_ETFS[symbol],
            side=request.side,
            quantity=request.quantity,
            price=price,
            position_before=held,
        )
        if request.side is OrderSide.SELL:
            locked = sum(int(float(p.get("HoldQty") or 0)) for p in positions)
            if request.quantity > held - locked:
                raise KabuApiError(
                    f"売れる数量は{held - locked}口です（売り建てはしません）"
                )
            return plan
        after_yen = (held + request.quantity) * price
        limit = self.etf_config.max_position_yen
        if after_yen > limit:
            raise KabuApiError(
                f"買付後の保有額 約{after_yen:,.0f}円 が上限 {limit:,.0f}円 を超えます"
            )
        if plan.estimated_yen > self.buying_power():
            raise KabuApiError(
                f"買付可能額が足りません（必要額 約{plan.estimated_yen:,.0f}円）"
            )
        return plan

    def place_order(self, request: OrderRequest) -> OrderResult:
        cid = request.client_order_id
        existing = self._orders.get(cid)
        if existing is not None:
            return existing  # 冪等: 二重発注しない
        if cid in self._uncertain:
            raise KabuApiError(
                "前回の送信で受付の可否を確認できていません。"
                "再送せず、kabuステーションの注文一覧を確認してください"
            )
        self.plan_order(request)
        buying = request.side is OrderSide.BUY
        body: dict[str, Any] = {
            "Symbol": request.symbol,
            "Exchange": EXCHANGE_SOR,
            "SecurityType": 1,  # 株式（ETFを含む）
            "Side": "2" if buying else "1",
            "CashMargin": 1,  # 現物
            "DelivType": 2 if buying else 0,  # 買いはお預り金、売りは指定なし
            "FundType": self.etf_config.fund_type if buying else "  ",
            "AccountType": self.etf_config.account_type,
            "Qty": request.quantity,
            "FrontOrderType": 10,  # 成行
            "Price": 0,
            # 0だと次の営業日に持ち越されうるので当日を明示する
            "ExpireDay": int(self._now().astimezone(JST).strftime("%Y%m%d")),
        }
        # 送信前に「不明」としておき、受付か拒否がはっきりしたら外す
        self._uncertain.add(cid)
        try:
            data = self._request("POST", "/sendorder", body) or {}
        except KabuApiError as exc:
            if exc.status is not None and 400 <= exc.status < 500:
                self._uncertain.discard(cid)  # 明確に拒否された
                raise
            raise KabuApiError(
                f"発注の受付を確認できません。注文一覧を確認してください（{exc}）",
                status=exc.status,
            ) from exc
        except OSError as exc:  # 応答待ちのタイムアウト等
            raise KabuApiError(
                f"発注の受付を確認できません。注文一覧を確認してください（{exc}）"
            ) from exc
        if data.get("Result"):
            self._uncertain.discard(cid)
            raise KabuApiError(f"発注が拒否されました（コード {data['Result']}）")
        order_id = data.get("OrderId")
        if not order_id:
            raise KabuApiError(
                "発注受付番号を取得できません。注文一覧を確認してください"
            )
        self._uncertain.discard(cid)
        result = OrderResult(
            request=request,
            status=OrderStatus.OPEN,
            message=f"受付注文番号: {order_id}",
        )
        self._orders[cid] = result
        self._order_ids[cid] = str(order_id)
        return result


def main(
    argv: list[str] | None = None,
    broker: KabuEtfBroker | None = None,
    ask: Callable[[str], str] = input,
) -> int:
    parser = argparse.ArgumentParser(description="指数ETFの現物発注")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="取引できるETFの一覧（接続不要）")
    order = sub.add_parser("order", help="注文内容の確認。--execute で発注")
    order.add_argument("--symbol", required=True, help="銘柄コード（例: 1321）")
    order.add_argument("--side", required=True, choices=["buy", "sell"])
    order.add_argument("--quantity", required=True, type=int, help="口数")
    order.add_argument("--execute", action="store_true", help="実際に発注する")
    cancel = sub.add_parser("cancel", help="未約定注文の取消")
    cancel.add_argument("--order-id", required=True, help="受付注文番号")
    args = parser.parse_args(argv)

    if args.command == "list":
        for code, name in INDEX_ETFS.items():
            print(f"{code}  {name}")
        return 0

    try:
        broker = broker or KabuEtfBroker()
        print(f"環境: {broker.config.environment}（ポート{broker.config.port}）")
        if args.command == "cancel":
            if not broker.cancel_order(args.order_id):
                raise KabuApiError("取消できませんでした。注文一覧を確認してください")
            print("取消を受け付けました")
            return 0
        request = OrderRequest(
            args.symbol, OrderSide(args.side), args.quantity, uuid.uuid4().hex
        )
        plan = broker.plan_order(request)
        label = "買い" if plan.side is OrderSide.BUY else "売り"
        print(f"{plan.symbol} {plan.name} / 現物 {label} {plan.quantity}口 成行")
        print(f"現在値 {plan.price:,.1f}円 / 概算 {plan.estimated_yen:,.0f}円")
        if not args.execute:
            print("確認のみ（発注していません）。発注するには --execute を付けます")
            return 0
        if broker.config.environment == "production":
            answer = ask("本番の注文です。発注するなら銘柄コードを入力: ")
            if answer.strip() != plan.symbol:
                print("中止しました（発注していません）")
                return 1
        result = broker.place_order(request)
        print(f"発注を受け付けました。{result.message}")
        print("約定したかは注文一覧で確認してください")
        return 0
    except (KabuApiError, ValueError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
