"""kabuステーションAPIクライアントのテスト（HTTPモック、実機接続なし）。"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live.broker import OrderRequest, OrderSide, OrderStatus  # noqa: E402
from live.kabu import (  # noqa: E402
    JST,
    KabuApiError,
    KabuBroker,
    KabuConfig,
    session_exchange,
)


class FakeTransport:
    """URLパスで応答を切り替える偽HTTP。呼び出しを記録する。"""

    def __init__(self, positions=None, orders=None):
        self.calls = []
        self.positions = positions or []
        self.orders = orders or []
        self.token_calls = 0
        self.fail_first_auth = False

    def __call__(self, method, url, headers, body):
        parsed = urlparse(url)
        path = parsed.path.replace("/kabusapi", "")
        payload = json.loads(body) if body else None
        self.calls.append((method, path, parse_qs(parsed.query), headers, payload))
        if path == "/token":
            self.token_calls += 1
            assert payload == {"APIPassword": "test-password"}
            return 200, json.dumps({"ResultCode": 0, "Token": "tok"}).encode()
        if self.fail_first_auth and headers.get("X-API-KEY") == "tok":
            self.fail_first_auth = False
            return 401, json.dumps({"Code": 4001001, "Message": "expired"}).encode()
        assert headers.get("X-API-KEY") == "tok"
        if path == "/symbolname/future":
            return 200, json.dumps(
                {"Symbol": "169010018", "SymbolName": "日経225マイクロ 27/01"}
            ).encode()
        if path == "/positions":
            return 200, json.dumps(self.positions).encode()
        if path == "/wallet/future":
            return 200, json.dumps({"FutureTradeLimit": 450000}).encode()
        if path == "/orders":
            return 200, json.dumps(self.orders).encode()
        if path == "/sendorder/future":
            return 200, json.dumps(
                {"Result": 0, "OrderId": f"OID{len(self.calls)}"}
            ).encode()
        if path == "/cancelorder":
            body = {"Result": 0, "OrderId": payload["OrderId"]}
            return 200, json.dumps(body).encode()
        raise AssertionError(f"unexpected {method} {path}")

    def sent_orders(self):
        return [c[4] for c in self.calls if c[1] == "/sendorder/future"]


def make_broker(transport, **config_kwargs):
    config = KabuConfig(password="test-password", **config_kwargs)
    # 日中セッション内（10:00 JST）に固定
    now = lambda: datetime(2026, 12, 28, 10, 0, tzinfo=JST)  # noqa: E731
    return KabuBroker(config=config, transport=transport, now=now)


def test_default_is_verification_port():
    assert KabuConfig().port == 18081
    assert KabuConfig().base_url == "http://localhost:18081/kabusapi"


def test_production_requires_explicit_allow():
    with pytest.raises(KabuApiError):
        _ = KabuConfig(environment="production").port
    config = KabuConfig(environment="production", allow_production=True)
    assert config.port == 18080


def test_password_not_in_repr():
    assert "test-password" not in repr(KabuConfig(password="test-password"))


def test_missing_password_errors():
    broker = KabuBroker(config=KabuConfig(), transport=FakeTransport())
    with pytest.raises(KabuApiError, match="KABU_API_PASSWORD"):
        broker.get_position("NK225micro")


def test_resolve_symbol_and_position():
    transport = FakeTransport(
        positions=[
            {"Symbol": "169010018", "Side": "2", "LeavesQty": 2, "ProfitLoss": 1000},
            {"Symbol": "169010018", "Side": "1", "LeavesQty": 1, "ProfitLoss": -500},
        ]
    )
    broker = make_broker(transport)
    assert broker.resolve_symbol("NK225micro") == "169010018"
    assert broker.get_position("NK225micro") == 1
    # 銘柄解決はキャッシュされ、トークンも1回だけ発行される
    assert transport.token_calls == 1
    symbol_calls = [c for c in transport.calls if c[1] == "/symbolname/future"]
    assert len(symbol_calls) == 1
    assert symbol_calls[0][2]["FutureCode"] == ["NK225micro"]
    assert symbol_calls[0][2]["DerivMonth"] == ["0"]


def test_get_account():
    transport = FakeTransport(
        positions=[{"Side": "2", "LeavesQty": 1, "ProfitLoss": -3000}]
    )
    account = make_broker(transport).get_account()
    assert account.cash_yen == 450000
    assert account.daily_pnl_yen == -3000


def test_place_new_order_market_fak():
    transport = FakeTransport()
    broker = make_broker(transport)
    request = OrderRequest("NK225micro", OrderSide.BUY, 1, "cid-1")
    result = broker.place_order(request)
    assert result.status is OrderStatus.OPEN
    (sent,) = transport.sent_orders()
    assert sent == {
        "Symbol": "169010018",
        "Exchange": 23,
        "TradeType": 1,
        "TimeInForce": 2,
        "Side": "2",
        "Qty": 1,
        "Price": 0,
        "ExpireDay": 0,
        "FrontOrderType": 120,
    }
    # 冪等: 同じ client_order_id の再送は二重発注しない
    assert broker.place_order(request) is result
    assert len(transport.sent_orders()) == 1


def test_closing_order_is_repayment():
    transport = FakeTransport(
        positions=[{"Symbol": "169010018", "Side": "2", "LeavesQty": 1}]
    )
    broker = make_broker(transport)
    broker.place_order(OrderRequest("NK225micro", OrderSide.SELL, 1, "cid-2"))
    (sent,) = transport.sent_orders()
    assert sent["TradeType"] == 2
    assert sent["Side"] == "1"
    assert sent["ClosePositionOrder"] == 0


def test_flip_splits_into_close_and_open():
    transport = FakeTransport(
        positions=[{"Symbol": "169010018", "Side": "2", "LeavesQty": 1}]
    )
    broker = make_broker(transport)
    broker.place_order(OrderRequest("NK225micro", OrderSide.SELL, 2, "cid-3"))
    sent = transport.sent_orders()
    assert [(s["TradeType"], s["Qty"]) for s in sent] == [(2, 1), (1, 1)]


def test_cancel_order():
    transport = FakeTransport()
    broker = make_broker(transport)
    broker.place_order(OrderRequest("NK225micro", OrderSide.BUY, 1, "cid-4"))
    assert broker.cancel_order("cid-4") is True
    cancel = [c for c in transport.calls if c[1] == "/cancelorder"]
    assert cancel[0][0] == "PUT"
    assert cancel[0][4]["OrderId"].startswith("OID")


def test_open_orders_filters_finished():
    transport = FakeTransport(
        orders=[
            {
                "ID": "A",
                "Symbol": "169010018",
                "State": 3,
                "OrderQty": 1,
                "CumQty": 0,
                "Side": "2",
            },
            {
                "ID": "B",
                "Symbol": "169010018",
                "State": 5,
                "OrderQty": 1,
                "CumQty": 1,
                "Side": "2",
            },
            {
                "ID": "C",
                "Symbol": "999999999",
                "State": 3,
                "OrderQty": 1,
                "CumQty": 0,
                "Side": "1",
            },
        ]
    )
    open_orders = make_broker(transport).open_orders("NK225micro")
    assert [o.request.client_order_id for o in open_orders] == ["A"]


def test_token_reissued_on_401():
    transport = FakeTransport()
    broker = make_broker(transport)
    broker.resolve_symbol("NK225micro")
    transport.fail_first_auth = True
    assert broker.get_position("NK225micro") == 0
    assert transport.token_calls == 2


def test_session_exchange():
    assert session_exchange(datetime(2026, 12, 28, 10, 0, tzinfo=JST)) == 23
    assert session_exchange(datetime(2026, 12, 28, 20, 0, tzinfo=JST)) == 24
    assert session_exchange(datetime(2026, 12, 29, 2, 0, tzinfo=JST)) == 24
    with pytest.raises(KabuApiError):
        session_exchange(datetime(2026, 12, 28, 16, 30, tzinfo=JST))
