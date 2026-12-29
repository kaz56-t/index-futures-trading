"""kabuステーションAPI クライアント（フェーズ2）。

安全側の形（2026-12-28 Tsuji決定）:
- APIパスワードは Tsuji の Windows PC のローカル設定（環境変数
  KABU_API_PASSWORD）にだけ置く。コード・リポジトリ・ログに入れない。
- APIを叩くのは Tsuji の PC で動くこのプログラムだけ。
- 既定は検証環境（ポート18081、実発注できない）。本番（18080）は
  KABU_API_ENV=production と KABU_ALLOW_PRODUCTION=1 の両方が
  明示されたときだけ接続できる。

仕様は公式OpenAPI（kabucom/kabusapi reference/kabu_STATION_API.yaml v1.5）
に基づく。先物は POST /sendorder/future、成行（FrontOrderType=120）・
FAK（TimeInForce=2）。銘柄コードは GET /symbolname/future で
FutureCode（例: NK225micro）と DerivMonth（0=直近限月）から解決する。

注意: get_account() の daily_pnl_yen は建玉の評価損益（ProfitLoss）の
合計で、当日の実現損益は含まない。日次損失上限の判定に使う前に、
実現損益の取り込みを実機で確認して足すこと（フェーズ5前の課題）。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from typing import Any

from live.broker import (
    AccountSnapshot,
    Broker,
    OrderRequest,
    OrderResult,
    OrderSide,
    OrderStatus,
)

JST = timezone(timedelta(hours=9))

VERIFICATION_PORT = 18081
PRODUCTION_PORT = 18080

# 先物コード（/symbolname/future の FutureCode）。論理シンボルとして使う。
FUTURE_CODES = {
    "NK225",
    "NK225mini",
    "NK225micro",
    "TOPIX",
    "TOPIXmini",
    "GROWTH",
    "JPX400",
    "DOW",
    "VI",
    "Core30",
    "REIT",
}

# 市場コード: 23=日中、24=夜間（成行FAKは日通し=2では出せない）
EXCHANGE_DAY = 23
EXCHANGE_NIGHT = 24

Transport = Callable[[str, str, dict[str, str], bytes | None], tuple[int, bytes]]


class KabuApiError(RuntimeError):
    """APIエラー。パスワードやトークンは含めない。"""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class KabuConfig:
    """接続設定。パスワードは環境変数から読むのが既定。"""

    password: str = field(default="", repr=False)
    environment: str = "verification"  # "verification" | "production"
    allow_production: bool = False
    deriv_month: int = 0  # 0=直近限月、yyyyMMで指定も可
    exchange: int | None = None  # Noneなら時刻で日中/夜間を自動判定
    timeout_seconds: float = 10.0

    @property
    def port(self) -> int:
        if self.environment == "production":
            if not self.allow_production:
                raise KabuApiError(
                    "本番環境への接続は明示設定が必要です（KABU_ALLOW_PRODUCTION=1）"
                )
            return PRODUCTION_PORT
        if self.environment != "verification":
            raise KabuApiError(f"未知の環境です: {self.environment}")
        return VERIFICATION_PORT

    @property
    def base_url(self) -> str:
        return f"http://localhost:{self.port}/kabusapi"

    @classmethod
    def from_env(cls) -> KabuConfig:
        return cls(
            password=os.environ.get("KABU_API_PASSWORD", ""),
            environment=os.environ.get("KABU_API_ENV", "verification"),
            allow_production=os.environ.get("KABU_ALLOW_PRODUCTION") == "1",
        )


def _urllib_transport(
    method: str, url: str, headers: dict[str, str], body: bytes | None
) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except urllib.error.URLError as exc:
        raise KabuApiError(
            "kabuステーションに接続できません。アプリが起動して"
            f"ログイン済みか確認してください（{exc.reason}）"
        ) from exc


def session_exchange(now: datetime) -> int:
    """JST時刻から市場コードを決める。取引時間外はエラー。"""
    t = now.astimezone(JST).time()
    if time(8, 45) <= t <= time(15, 45):
        return EXCHANGE_DAY
    if t >= time(17, 0) or t <= time(6, 0):
        return EXCHANGE_NIGHT
    raise KabuApiError(f"取引時間外です（JST {t:%H:%M}）。発注できません")


class KabuBroker(Broker):
    """Broker抽象のkabuステーションAPI実装（先物のみ）。

    現物ETFは live/kabu_etf.py の KabuEtfBroker を使う。
    """

    PRODUCT = "3"  # 照会する商品区分（3=先物）

    def __init__(
        self,
        config: KabuConfig | None = None,
        transport: Transport | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config or KabuConfig.from_env()
        self._transport = transport or _urllib_transport
        self._now = now or (lambda: datetime.now(JST))
        self._token: str | None = None
        self._symbol_cache: dict[str, str] = {}
        self._orders: dict[str, OrderResult] = {}  # client_order_id -> 結果
        self._order_ids: dict[str, str] = {}  # client_order_id -> 注文番号

    # --- HTTP / 認証 -------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        *,
        auth: bool = True,
        retry_auth: bool = True,
    ) -> Any:
        url = self.config.base_url + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["X-API-KEY"] = self._ensure_token()
        payload = json.dumps(body).encode() if body is not None else None
        status, raw = self._transport(method, url, headers, payload)
        if status == 401 and auth and retry_auth:
            # トークン失効（再起動・再ログイン・早朝強制ログアウト等）
            self._token = None
            return self._request(
                method, path, body, params, auth=auth, retry_auth=False
            )
        try:
            data = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            data = None
        if status != 200:
            message = ""
            if isinstance(data, dict):
                message = str(data.get("Message") or data.get("message") or "")
            raise KabuApiError(
                f"APIエラー HTTP {status}: {message}".rstrip(": "),
                status=status,
            )
        return data

    def _ensure_token(self) -> str:
        if self._token:
            return self._token
        if not self.config.password:
            raise KabuApiError(
                "APIパスワードが未設定です。環境変数 KABU_API_PASSWORD に"
                "kabuステーションで設定したAPIパスワードを入れてください"
            )
        data = self._request(
            "POST", "/token", {"APIPassword": self.config.password}, auth=False
        )
        token = (data or {}).get("Token")
        if not token:
            raise KabuApiError("トークン発行に失敗しました")
        self._token = token
        return token

    # --- 銘柄解決 -----------------------------------------------------
    def resolve_symbol(self, symbol: str) -> str:
        """論理シンボル（NK225micro等）を限月込み銘柄コードに解決する。"""
        if symbol not in FUTURE_CODES:
            return symbol  # 既に銘柄コードとして扱う
        if symbol not in self._symbol_cache:
            data = self._request(
                "GET",
                "/symbolname/future",
                params={
                    "FutureCode": symbol,
                    "DerivMonth": self.config.deriv_month,
                },
            )
            code = (data or {}).get("Symbol")
            if not code:
                raise KabuApiError(f"銘柄コードを取得できません: {symbol}")
            self._symbol_cache[symbol] = code
        return self._symbol_cache[symbol]

    # --- 照会 ---------------------------------------------------------
    def _positions(self, symbol: str) -> list[dict[str, Any]]:
        code = self.resolve_symbol(symbol)
        data = self._request(
            "GET", "/positions", params={"product": self.PRODUCT, "symbol": code}
        )
        return data or []

    def get_position(self, symbol: str) -> int:
        total = 0
        for pos in self._positions(symbol):
            qty = int(float(pos.get("LeavesQty") or 0))
            total += qty if str(pos.get("Side")) == "2" else -qty
        return total

    def get_account(self) -> AccountSnapshot:
        wallet = self._request("GET", "/wallet/future") or {}
        cash = float(wallet.get("FutureTradeLimit") or 0)
        positions = self._request("GET", "/positions", params={"product": self.PRODUCT})
        pnl = sum(float(p.get("ProfitLoss") or 0) for p in (positions or []))
        return AccountSnapshot(cash_yen=cash, daily_pnl_yen=pnl)

    def open_orders(self, symbol: str) -> list[OrderResult]:
        code = self.resolve_symbol(symbol)
        data = self._request("GET", "/orders", params={"product": self.PRODUCT}) or []
        results = []
        for order in data:
            if order.get("Symbol") != code:
                continue
            if int(order.get("State") or 0) == 5:
                continue  # 終了（全約定・取消・失効等）
            order_qty = int(float(order.get("OrderQty") or 0))
            cum_qty = int(float(order.get("CumQty") or 0))
            if cum_qty >= order_qty:
                continue
            side = OrderSide.BUY if str(order.get("Side")) == "2" else OrderSide.SELL
            request = OrderRequest(
                symbol=symbol,
                side=side,
                quantity=order_qty,
                client_order_id=str(order.get("ID")),
            )
            results.append(
                OrderResult(
                    request=request,
                    status=OrderStatus.OPEN,
                    filled_quantity=cum_qty,
                )
            )
        return results

    # --- 発注・取消 ---------------------------------------------------
    def place_order(self, request: OrderRequest) -> OrderResult:
        existing = self._orders.get(request.client_order_id)
        if existing is not None:
            return existing  # 冪等: 二重発注しない
        code = self.resolve_symbol(request.symbol)
        current = self.get_position(request.symbol)
        # 建玉を減らす分は返済（TradeType=2）、増やす分は新規（1）。
        # 反転（買い持ち→売り持ち等）は返済と新規の2注文に分ける。
        closing = 0
        if current != 0 and (current > 0) != (request.signed_quantity > 0):
            closing = min(abs(current), request.quantity)
        opening = request.quantity - closing
        order_ids = []
        if closing:
            order_ids.append(self._send_future(code, request.side, closing, 2))
        if opening:
            order_ids.append(self._send_future(code, request.side, opening, 1))
        result = OrderResult(
            request=request,
            status=OrderStatus.OPEN,
            message=f"受付注文番号: {', '.join(order_ids)}",
        )
        self._orders[request.client_order_id] = result
        if order_ids:
            self._order_ids[request.client_order_id] = order_ids[-1]
        return result

    def _send_future(
        self, code: str, side: OrderSide, qty: int, trade_type: int
    ) -> str:
        exchange = self.config.exchange or session_exchange(self._now())
        body: dict[str, Any] = {
            "Symbol": code,
            "Exchange": exchange,
            "TradeType": trade_type,
            "TimeInForce": 2,  # FAK
            "Side": "2" if side is OrderSide.BUY else "1",
            "Qty": qty,
            "Price": 0,
            "ExpireDay": 0,
            "FrontOrderType": 120,  # 成行
        }
        if trade_type == 2:
            body["ClosePositionOrder"] = 0  # 日付古い順・損益高い順
        data = self._request("POST", "/sendorder/future", body) or {}
        order_id = data.get("OrderId")
        if not order_id:
            raise KabuApiError("発注受付番号を取得できませんでした")
        return str(order_id)

    def cancel_order(self, client_order_id: str) -> bool:
        order_id = self._order_ids.get(client_order_id, client_order_id)
        try:
            self._request("PUT", "/cancelorder", {"OrderId": order_id})
        except KabuApiError:
            return False
        result = self._orders.get(client_order_id)
        if result is not None:
            result.status = OrderStatus.CANCELLED
        return True


def _check(show_account: bool = False) -> int:
    """疎通確認（読み取りのみ）。口座情報は既定では表示しない。"""
    broker = KabuBroker()
    env = broker.config.environment
    print(f"環境: {env}（ポート{broker.config.port}）")
    code = broker.resolve_symbol("NK225micro")
    print(f"トークン発行: OK / 日経225マイクロ直近限月の銘柄コード: {code}")
    soft = broker._request("GET", "/apisoftlimit") or {}
    print(f"ソフトリミット（先物マイクロ）: {soft.get('FutureMicro')} 枚")
    if show_account:
        account = broker.get_account()
        print(f"新規建玉可能額: {account.cash_yen:,.0f}円")
        print(f"建玉評価損益: {account.daily_pnl_yen:,.0f}円")
        print(f"マイクロ建玉: {broker.get_position('NK225micro')} 枚")
    print("疎通確認OK（発注はしていません）")
    return 0


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="kabuステーションAPI クライアント")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="検証環境への疎通確認（読み取りのみ）")
    check.add_argument(
        "--show-account",
        action="store_true",
        help="口座情報も表示する（自分の画面でのみ使う）",
    )
    args = parser.parse_args()
    try:
        sys.exit(_check(show_account=args.show_account))
    except KabuApiError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        sys.exit(1)
