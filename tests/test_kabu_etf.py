"""現物ETF発注のテスト（HTTPモック、実機接続なし）。"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from live.broker import OrderRequest, OrderSide, OrderStatus  # noqa: E402
from live.kabu import JST, KabuApiError, KabuConfig  # noqa: E402
from live.kabu_etf import (  # noqa: E402
    ALLOWED_ETFS,
    ETFS_BY_ASSET,
    EtfConfig,
    KabuEtfBroker,
    check_tse_session,
    main,
)

OPEN_TIME = datetime(2026, 12, 29, 10, 0, tzinfo=JST)  # 火曜の前場


def holding(qty, symbol="1321", account_type=4, hold=0, value=100_000):
    return {
        "Symbol": symbol,
        "AccountType": account_type,
        "LeavesQty": qty,
        "HoldQty": hold,
        "ProfitLoss": 99999,
        "Valuation": value,
    }


class FakeTransport:
    def __init__(self, **kw):
        self.positions = kw.get("positions", [])
        self.orders = kw.get("orders", [])
        self.price = kw.get("price", 60_000.0)
        self.unit = kw.get("unit", 1)
        self.wallet = kw.get("wallet", {"AuKCStockAccountWallet": 500_000})
        self.send = kw.get("send", (200, {"Result": 0, "OrderId": "OID1"}))
        self.calls = []

    def __call__(self, method, url, headers, body):
        parsed = urlparse(url)
        path = parsed.path.replace("/kabusapi", "")
        query = parse_qs(parsed.query)
        payload = json.loads(body) if body else None
        self.calls.append((method, path, query, payload))
        if path == "/sendorder":
            if isinstance(self.send, Exception):
                raise self.send
            return self.send[0], json.dumps(self.send[1]).encode()
        if path in ("/positions", "/orders"):
            assert query["product"] == ["1"]  # 現物だけを照会する
        responses = {
            "/token": {"Token": "tok"},
            "/positions": [
                p
                for p in self.positions
                if "symbol" not in query or p["Symbol"] in query["symbol"]
            ],
            "/orders": self.orders,
            "/wallet/cash": self.wallet,
            "/symbol/1321@1": {"TradingUnit": self.unit},
            "/board/1321@1": {"CurrentPrice": self.price, "PreviousClose": 61_000},
            "/cancelorder": {"Result": 0, "OrderId": "OID1"},
        }
        return 200, json.dumps(responses[path]).encode()

    def sent(self):
        return [c[3] for c in self.calls if c[1] == "/sendorder"]


def make_broker(transport, now=OPEN_TIME, etf_config=None, **config):
    return KabuEtfBroker(
        config=KabuConfig(password="test-password", **config),
        etf_config=etf_config,
        transport=transport,
        now=lambda: now,
    )


def buy(qty=1, cid="c1", symbol="1321"):
    return OrderRequest(symbol, OrderSide.BUY, qty, cid)


def sell(qty=1, cid="c1"):
    return OrderRequest("1321", OrderSide.SELL, qty, cid)


def test_buy_body_and_idempotent():
    t = FakeTransport()
    broker = make_broker(t)
    result = broker.place_order(buy(2))
    assert result.status is OrderStatus.OPEN
    assert t.sent() == [
        {
            "Symbol": "1321",
            "Exchange": 9,
            "SecurityType": 1,
            "Side": "2",
            "CashMargin": 1,
            "DelivType": 2,
            "FundType": "02",
            "AccountType": 4,
            "Qty": 2,
            "FrontOrderType": 10,
            "Price": 0,
            "ExpireDay": 20261229,
        }
    ]
    assert broker.place_order(buy(2)) is result
    assert len(t.sent()) == 1
    assert broker.cancel_order("c1")
    assert t.calls[-1][3] == {"OrderId": "OID1"}


def test_sell_body():
    t = FakeTransport(positions=[holding(3)])
    make_broker(t).place_order(sell(3))
    (sent,) = t.sent()
    assert (sent["Side"], sent["DelivType"], sent["FundType"]) == ("1", 0, "  ")


@pytest.mark.parametrize("symbol", ["7203", "1570", "NK225micro", "999"])
def test_only_allowed_etfs(symbol):
    t = FakeTransport()
    with pytest.raises(KabuApiError, match="許可リスト"):
        make_broker(t).place_order(buy(symbol=symbol))
    assert t.calls == []  # APIに何も送らない


@pytest.mark.parametrize(
    ("kwargs", "request_", "message"),
    [
        ({"unit": 10}, buy(5), "売買単位"),
        ({}, buy(9), "上限"),
        ({"positions": [holding(8)]}, buy(1), "上限"),
        # 合計の上限は他のETFの保有額も含める
        ({"positions": [holding(9, "1540", value=450_000)]}, buy(1), "合計保有額"),
        ({"positions": [holding(9, "1540", value=None)]}, buy(1), "保有額を取得"),
        (
            {
                "orders": [
                    {"Symbol": "1540", "State": 3, "OrderQty": 1, "Side": "2"},
                ]
            },
            buy(1),
            "別のETF",
        ),
        ({"wallet": {"AuKCStockAccountWallet": 59_999}}, buy(1), "買付可能額"),
        ({"wallet": {}}, buy(1), "買付可能額"),
        ({"price": None}, buy(1), "現在値"),
        ({"unit": None}, buy(1), "売買単位"),
        ({}, sell(1), "売れる数量は0口"),
        ({"positions": [holding(3, hold=2)]}, sell(2), "売れる数量は1口"),
        ({"positions": [holding(3, account_type=2)]}, sell(1), "売れる数量は0口"),
        (
            {
                "orders": [
                    {"Symbol": "1321", "State": 3, "OrderQty": 1, "Side": "2"},
                ]
            },
            buy(1),
            "未約定",
        ),
    ],
)
def test_rejected_before_sending(kwargs, request_, message):
    t = FakeTransport(**kwargs)
    with pytest.raises(KabuApiError, match=message):
        make_broker(t).place_order(request_)
    assert t.sent() == []


def test_total_limit_ignores_individual_stocks():
    t = FakeTransport(positions=[holding(100, "7203", value=900_000)])
    make_broker(t).place_order(buy())
    assert len(t.sent()) == 1


def test_allowed_list_has_no_duplicates():
    assert len(ALLOWED_ETFS) == sum(len(g) for g in ETFS_BY_ASSET.values())


def test_sell_allowed_even_above_position_limit():
    t = FakeTransport(positions=[holding(20)])
    make_broker(t).place_order(sell(20))
    assert len(t.sent()) == 1


@pytest.mark.parametrize(
    ("day", "hour", "minute", "ok"),
    [
        (29, 8, 59, False),
        (29, 9, 0, True),
        (29, 11, 30, False),
        (29, 12, 30, True),
        (29, 15, 24, True),
        (29, 15, 25, False),
        (26, 10, 0, False),  # 土曜
    ],
)
def test_session(day, hour, minute, ok):
    now = datetime(2026, 12, day, hour, minute, tzinfo=JST)
    if ok:
        check_tse_session(now)
    else:
        with pytest.raises(KabuApiError, match="取引時間外"):
            check_tse_session(now)


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("timed out"), (500, {"Message": "err"}), (200, {"Result": 0})],
)
def test_unknown_result_is_not_resent(failure):
    t = FakeTransport(send=failure)
    broker = make_broker(t)
    with pytest.raises(KabuApiError, match="注文一覧を確認"):
        broker.place_order(buy())
    t.send = (200, {"Result": 0, "OrderId": "OID2"})
    with pytest.raises(KabuApiError, match="再送せず"):
        broker.place_order(buy())
    assert len(t.sent()) == 1


@pytest.mark.parametrize("failure", [(400, {"Message": "err"}), (200, {"Result": 8})])
def test_clear_rejection_can_be_retried(failure):
    t = FakeTransport(send=failure)
    broker = make_broker(t)
    with pytest.raises(KabuApiError):
        broker.place_order(buy())
    t.send = (200, {"Result": 0, "OrderId": "OID2"})
    broker.place_order(buy())
    assert len(t.sent()) == 2


def test_account_uses_daily_change_not_cumulative_pnl():
    t = FakeTransport(positions=[holding(2)])
    account = make_broker(t).get_account()
    assert account.cash_yen == 500_000
    assert account.daily_pnl_yen == -2_000


def test_position_limit_is_configurable():
    t = FakeTransport()
    broker = make_broker(t, etf_config=EtfConfig(max_total_yen=59_999))
    with pytest.raises(KabuApiError, match="上限"):
        broker.place_order(buy())


ORDER_ARGS = ["order", "--symbol", "1321", "--side", "buy", "--quantity", "1"]


def test_cli_is_dry_run_by_default(capsys):
    t = FakeTransport()
    assert main(ORDER_ARGS, broker=make_broker(t)) == 0
    assert t.sent() == []
    assert "発注していません" in capsys.readouterr().out
    assert main([*ORDER_ARGS, "--execute"], broker=make_broker(t)) == 0
    assert len(t.sent()) == 1


@pytest.mark.parametrize(("answer", "count"), [("y", 0), ("1321", 1)])
def test_cli_production_needs_typed_confirmation(answer, count):
    t = FakeTransport()
    broker = make_broker(t, environment="production", allow_production=True)
    main([*ORDER_ARGS, "--execute"], broker=broker, ask=lambda _: answer)
    assert len(t.sent()) == count
