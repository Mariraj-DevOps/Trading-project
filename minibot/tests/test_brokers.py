import pytest

from mini_bot import brokers
from mini_bot.brokers import AngelOne, Binance, Delta, Manual, ids_from, totp

PLAN = {"market": "NIFTYBEES", "side": 1, "qty": 24, "entry": 290.6, "stop": 282.3, "target": 307.2,
        "broker_symbol": "NIFTYBEES-EQ", "broker_token": "10576"}


def test_totp_matches_rfc6238():
    secret = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"            # "12345678901234567890"
    assert totp(secret, at=59, digits=8) == "94287082"
    assert totp(secret, at=1111111109, digits=8) == "07081804"


def test_practice_mode_never_sends():
    class Boom:
        def __getattr__(self, k):
            raise AssertionError("practice mode must not touch the broker")
    a = AngelOne({"live": False}, client=Boom())
    p = a.place(PLAN)
    assert p["sent"] is False and not p["live"] and len(p["steps"]) == 2


def test_angel_orders_and_live_placement():
    calls = []

    class Fake:
        def placeOrderFullResponse(self, o):
            calls.append(("order", o)); return {"status": True, "data": {"orderid": "A1"}}
        def gttCreateRule(self, g):
            calls.append(("gtt", g)); return 77
    a = AngelOne({"live": True}, client=Fake())
    pv = a.preview(PLAN)
    o, g = pv["steps"][0]["request"], pv["steps"][1]["request"]
    assert o["producttype"] == "DELIVERY" and o["ordertype"] == "MARKET" and o["quantity"] == "24"
    assert g["transactiontype"] == "SELL" and g["triggerprice"] == 282.3 and g["price"] < g["triggerprice"]
    r = a.place(PLAN)
    assert r["ok"] and [c[0] for c in calls] == ["order", "gtt"]
    assert ids_from(a, r) == {"order_id": "A1", "gtt_id": 77}
    assert a.preview({**PLAN, "side": -1})["problem"]                       # no shorts in a cash account


def test_delta_sizes_in_contracts_and_sends_reduce_only_stop():
    sent = []

    def http(method, path, body, query, auth):
        if path.startswith("/v2/products/"):
            return {"id": 27, "symbol": "BTCUSD", "contract_value": "0.001"}
        sent.append(body)
        return {"id": len(sent), "average_fill_price": "60010" if len(sent) == 1 else None}
    d = Delta({"live": True}, http=http)
    t = {"market": "BTCUSDT", "side": -1, "qty": 0.0157, "entry": 60000, "stop": 61500, "target": 57000}
    pv = d.preview(t)
    entry, stop, tgt = (s["request"] for s in pv["steps"])
    assert entry == {"product_id": 27, "size": 15, "side": "sell", "order_type": "market_order"}
    assert stop["side"] == "buy" and stop["reduce_only"] == "true" and stop["stop_order_type"] == "stop_loss_order"
    assert tgt["limit_price"] == "57000"
    r = d.place(t)
    ids = ids_from(d, r)
    assert r["ok"] and ids["stop_id"] == 2 and ids["size"] == 15 and ids["fill"] == 60010
    assert d.preview({**t, "qty": 0.0004})["problem"]                       # below one contract


def test_delta_signature(monkeypatch):
    import hashlib, hmac, io, json
    monkeypatch.setenv("DELTA_API_KEY", "k"); monkeypatch.setenv("DELTA_API_SECRET", "s")
    seen = {}

    def urlopen(req, timeout):
        seen.update(headers=dict(req.header_items()), url=req.full_url, data=req.data)
        return io.BytesIO(json.dumps({"success": True, "result": {"id": 1}}).encode())
    monkeypatch.setattr(brokers.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(brokers.time, "time", lambda: 1700000000)
    Delta().request("POST", "/v2/orders", {"a": 1})
    want = hmac.new(b"s", b'POST1700000000/v2/orders{"a":1}', hashlib.sha256).hexdigest()
    assert seen["headers"]["Signature"] == want and seen["url"] == "https://api.india.delta.exchange/v2/orders"


def test_binance_spot_buy_with_stop():
    class Ex:
        def __init__(self): self.orders = []
        def amount_to_precision(self, s, a): return f"{a:.4f}"
        def price_to_precision(self, s, p): return f"{p:.2f}"
        def create_order(self, *a):
            self.orders.append(a); return {"id": str(len(self.orders)), "average": 60001.0}
    ex = Ex()
    b = Binance({"live": True}, exchange=ex)
    t = {"market": "BTCUSDT", "side": 1, "qty": 0.01, "entry": 60000, "stop": 58000, "target": None}
    r = b.place(t)
    assert r["ok"] and ex.orders[0][:3] == ("BTC/USDT", "market", "buy")
    assert ex.orders[1][1] == "STOP_LOSS_LIMIT" and ex.orders[1][5]["stopPrice"] == 58000.0
    assert b.preview({**t, "side": -1})["problem"]


def test_manual_is_a_copy_ready_order():
    p = Manual({"name": "INDmoney"}).place(PLAN)
    assert p["title"] == "INDmoney" and p["sent"] is False and "BUY 24 NIFTYBEES-EQ" in p["steps"][0]["what"]
