"""Trade Copilot — broker connectors. The Copilot decides; these send YOUR confirmed order to where you trade.

  angel    Angel One (SmartAPI): NSE ETFs/stocks. Market buy (DELIVERY) + a GTT stop-loss rule.     buy only
  delta    Delta Exchange India: crypto futures. Market order + reduce-only stop-loss (+ target).   buy and sell
  binance  Binance spot: market buy + a stop-loss-limit sell order.                                buy only
  manual   INDmoney, Groww, Zerodha, MT5 or anything else: a copy-ready order you place yourself.

Every broker starts in PRACTICE mode: it shows the exact orders it WOULD send and sends nothing. A broker sends real
orders only when its config says "live": true AND you confirm on screen. Keys come from environment variables only:

  Angel One   ANGEL_API_KEY  ANGEL_CLIENT_CODE  ANGEL_PIN  ANGEL_TOTP_SECRET     (pip install smartapi-python)
  Delta       DELTA_API_KEY  DELTA_API_SECRET
  Binance     BINANCE_API_KEY  BINANCE_API_SECRET                                 (trade permission only, NO withdrawals)

SEBI rules: API orders at Indian brokers need the broker's API approval and a registered static IP. Set that up with
Angel One first, or keep Angel One in practice mode and place the shown order yourself in the app.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import os
import struct
import time
import urllib.parse
import urllib.request

log = logging.getLogger("mini.brokers")


def totp(secret: str, at: float | None = None, digits: int = 6, step: int = 30) -> str:
    """RFC 6238 one-time code (the 6 digits your authenticator app shows), from the base32 secret."""
    key = base64.b32decode(secret.replace(" ", "").upper() + "=" * (-len(secret.replace(" ", "")) % 8))
    counter = struct.pack(">Q", int((at if at is not None else time.time()) // step))
    h = hmac.new(key, counter, hashlib.sha1).digest()
    o = h[-1] & 0x0F
    code = (struct.unpack(">I", h[o:o + 4])[0] & 0x7FFFFFFF) % 10 ** digits
    return str(code).zfill(digits)


def _env(*names: str) -> dict:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise RuntimeError("Set these environment variables first: " + ", ".join(missing))
    return {n: os.environ[n] for n in names}


class Broker:
    key = "manual"
    title = "your broker"
    can_short = True
    sends_orders = False

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or {}
        self.live = bool(self.cfg.get("live")) and self.sends_orders
        self.title = self.cfg.get("name", self.title)

    # -- what a trade becomes at this broker
    def orders(self, t: dict) -> list[dict]:
        raise NotImplementedError

    def preview(self, t: dict) -> dict:
        problem = None
        if t["side"] == -1 and not self.can_short:
            problem = f"{self.title} can't sell short. Only buy ideas can be placed there."
        try:
            steps = [] if problem else self.orders(t)
        except Exception as e:                       # e.g. size below the contract minimum
            steps, problem = [], str(e)
        return {"broker": self.key, "title": self.title, "live": self.live, "sends_orders": self.sends_orders,
                "steps": steps, "problem": problem}

    def place(self, t: dict) -> dict:
        """Practice: return the preview. Live: send each order, stop at the first failure, report what happened."""
        p = self.preview(t)
        if p["problem"]:
            raise ValueError(p["problem"])
        if not self.live:
            p["sent"] = False
            return p
        results = []
        for step in p["steps"]:
            try:
                results.append({"what": step["what"], "ok": True, "result": self._send(step, t, results)})
            except Exception as e:
                results.append({"what": step["what"], "ok": False, "error": str(e)})
                break
        p.update(sent=True, results=results, ok=all(r["ok"] for r in results) and len(results) == len(p["steps"]))
        return p

    def _send(self, step: dict, t: dict, done: list) -> dict:
        raise NotImplementedError

    # -- managing an open trade (live brokers override)
    def move_stop(self, trade: dict, new_stop: float) -> dict:
        return {"sent": False, "what": f"Move the stop-loss of {trade['market']} to {new_stop:g} in {self.title}."}

    def still_open(self, trade: dict) -> bool | None:
        """Is this trade's position still open at the broker? True / False (its stop filled) / None (can't tell).
        Automatic mode only sells when this says True, so it never sells something you no longer hold."""
        return None

    def close(self, trade: dict) -> dict:
        word = "Sell" if trade["side"] == 1 else "Buy back"
        return {"sent": False, "what": f"{word} {trade['qty']:g} {trade['market']} at market in {self.title}, "
                                       "and delete its stop-loss order."}


class Manual(Broker):
    """INDmoney, Groww, Zerodha, MT5 … : the Copilot writes the order, you tap it in."""
    title = "your broker app"

    def orders(self, t: dict) -> list[dict]:
        sym = t.get("broker_symbol") or t["market"]
        verb = "BUY" if t["side"] == 1 else "SELL"
        steps = [{"what": f"{verb} {t['qty']:g} {sym} at market (≈ {t['entry']:g})."}]
        steps.append({"what": f"Set a stop-loss: {'SELL' if t['side'] == 1 else 'BUY'} {t['qty']:g} if the price reaches "
                              f"{t['stop']:g} (GTT / stop order)."})
        if t.get("target"):
            steps.append({"what": f"Optional: a target order at {t['target']:g}."})
        return steps


# ---------------------------------------------------------------------------------------------- Angel One
class AngelOne(Broker):
    key, title, can_short, sends_orders = "angel", "Angel One", False, True

    def __init__(self, cfg=None, client=None):
        super().__init__(cfg)
        self._client = client

    def client(self):
        if self._client is None:
            try:
                from SmartApi import SmartConnect
            except ImportError as e:
                raise RuntimeError("Install the Angel One library: python -m pip install smartapi-python") from e
            k = _env("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET")
            c = SmartConnect(api_key=k["ANGEL_API_KEY"])
            r = c.generateSession(k["ANGEL_CLIENT_CODE"], k["ANGEL_PIN"], totp(k["ANGEL_TOTP_SECRET"]))
            if not r or not r.get("status", True) or "data" not in r:
                raise RuntimeError(f"Angel One login failed: {r.get('message') if isinstance(r, dict) else r}")
            self._client = c
        return self._client

    def token(self, sym: str, t: dict) -> str:
        if t.get("broker_token"):
            return str(t["broker_token"])
        r = self.client().searchScrip("NSE", sym)
        for row in (r or {}).get("data") or []:
            if row.get("tradingsymbol") == sym:
                return str(row["symboltoken"])
        raise RuntimeError(f"Angel One doesn't know {sym}. Put its symboltoken in the config as broker_token.")

    def orders(self, t: dict) -> list[dict]:
        sym = t.get("broker_symbol") or f"{t['market']}-EQ"
        qty = int(t["qty"])
        if qty < 1:
            raise ValueError("Less than one unit: nothing to buy.")
        tok = t.get("broker_token") or "(looked up when sending)"
        order = {"variety": "NORMAL", "tradingsymbol": sym, "symboltoken": tok, "transactiontype": "BUY",
                 "exchange": "NSE", "ordertype": "MARKET", "producttype": "DELIVERY", "duration": "DAY",
                 "quantity": str(qty)}
        limit = round(t["stop"] * 0.99, 2)                  # fill even in a fast fall
        gtt = {"tradingsymbol": sym, "symboltoken": tok, "exchange": "NSE", "producttype": "DELIVERY",
               "transactiontype": "SELL", "price": limit, "qty": qty, "disclosedqty": qty,
               "triggerprice": round(t["stop"], 2), "timeperiod": 365}
        return [{"what": f"Buy {qty} {sym} on NSE at market (delivery).", "kind": "order", "request": order},
                {"what": f"GTT stop-loss: sell {qty} if the price touches {gtt['triggerprice']:g} "
                         f"(limit {limit:g}).", "kind": "gtt", "request": gtt}]

    def _send(self, step, t, done):
        c, req = self.client(), dict(step["request"])
        if not str(req["symboltoken"]).isdigit():
            req["symboltoken"] = self.token(req["tradingsymbol"], t)
        if step["kind"] == "order":
            r = c.placeOrderFullResponse(req)
            if not r or not r.get("status"):
                raise RuntimeError(f"order refused: {r.get('message') if isinstance(r, dict) else r}")
            return {"order_id": r["data"]["orderid"]}
        return {"gtt_id": c.gttCreateRule(req)}

    def move_stop(self, trade, new_stop):
        gid = (trade.get("broker_ids") or {}).get("gtt_id")
        if not (self.live and gid):
            return super().move_stop(trade, new_stop)
        sym = trade.get("broker_symbol") or f"{trade['market']}-EQ"
        q = int(trade["qty"])
        self.client().gttModifyRule({"id": gid, "symboltoken": self.token(sym, trade), "exchange": "NSE",
                                     "price": round(new_stop * 0.99, 2), "qty": q, "disclosedqty": q,
                                     "triggerprice": round(new_stop, 2), "timeperiod": 365})
        return {"sent": True, "what": f"GTT stop-loss moved to {new_stop:g} at Angel One."}

    def still_open(self, trade):
        gid = (trade.get("broker_ids") or {}).get("gtt_id")
        if not (self.live and gid):
            return None
        r = self.client().gttDetails(gid)
        status = str(((r or {}).get("data") or {}).get("status", "")).upper()
        if status in ("NEW", "ACTIVE"):
            return True                                   # the GTT stop is still waiting: you hold the shares
        if status in ("TRIGGERED", "SENTTOEXCHANGE", "EXECUTED"):
            return False                                  # the stop fired
        return None                                       # cancelled or unknown: ask the person

    def close(self, trade):
        if not self.live:
            return super().close(trade)
        sym = trade.get("broker_symbol") or f"{trade['market']}-EQ"
        tok = self.token(sym, trade)
        c = self.client()
        r = c.placeOrderFullResponse({"variety": "NORMAL", "tradingsymbol": sym, "symboltoken": tok, "transactiontype": "SELL",
                                      "exchange": "NSE", "ordertype": "MARKET", "producttype": "DELIVERY",
                                      "duration": "DAY", "quantity": str(int(trade["qty"]))})
        if not r or not r.get("status"):
            raise RuntimeError(f"Angel One refused the sell: {r.get('message') if isinstance(r, dict) else r}. "
                               "The GTT stop is still in place.")
        gid = (trade.get("broker_ids") or {}).get("gtt_id")
        if gid:
            try:
                c.gttCancelRule({"id": gid, "symboltoken": tok, "exchange": "NSE"})
            except Exception as e:
                log.warning("could not cancel GTT %s: %s", gid, e)
        return {"sent": True, "what": f"Sold {int(trade['qty'])} {sym} at market; GTT cancelled.", "result": r}


# ---------------------------------------------------------------------------------------------- Delta Exchange India
class Delta(Broker):
    key, title, can_short, sends_orders = "delta", "Delta Exchange", True, True
    BASE = "https://api.india.delta.exchange"

    def __init__(self, cfg=None, http=None):
        super().__init__(cfg)
        self.base = self.cfg.get("base_url", self.BASE)
        self._http = http                       # injectable for tests: fn(method, path, body, query, auth) -> dict
        self._products: dict = {}

    def request(self, method: str, path: str, body: dict | None = None, query: dict | None = None, auth: bool = True) -> dict:
        if self._http:
            return self._http(method, path, body, query, auth)
        qs = "?" + "&".join(f"{k}={urllib.parse.quote_plus(str(v))}" for k, v in query.items()) if query else ""
        data = json.dumps(body, separators=(",", ":")) if body is not None else ""
        headers = {"Content-Type": "application/json", "User-Agent": "mini-copilot"}
        if auth:
            k = _env("DELTA_API_KEY", "DELTA_API_SECRET")
            ts = str(int(time.time()))
            sig = hmac.new(k["DELTA_API_SECRET"].encode(), (method + ts + path + qs + data).encode(), hashlib.sha256).hexdigest()
            headers.update({"api-key": k["DELTA_API_KEY"], "timestamp": ts, "signature": sig})
        req = urllib.request.Request(self.base + path + qs, data.encode() if data else None, headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                out = json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Delta refused: {e.read().decode(errors='replace')[:300]}") from e
        if not out.get("success", True):
            raise RuntimeError(f"Delta refused: {out.get('error')}")
        return out.get("result", out)

    def product(self, sym: str) -> dict:
        if sym not in self._products:
            self._products[sym] = self.request("GET", f"/v2/products/{sym}", auth=False)
        return self._products[sym]

    def symbol(self, t: dict) -> str:
        return t.get("broker_symbol") or t["market"].replace("USDT", "USD")

    def orders(self, t: dict) -> list[dict]:
        sym = self.symbol(t)
        p = self.product(sym)
        cv = float(p.get("contract_value") or 1)
        size = int(math.floor(t["qty"] / cv))
        if size < 1:
            raise ValueError(f"{t['qty']:g} {t['market']} is less than one {sym} contract ({cv:g}). Raise your risk or skip it.")
        side, back = ("buy", "sell") if t["side"] == 1 else ("sell", "buy")
        pid = p["id"]
        steps = [{"what": f"{side.title()} {size} {sym} contract{'s' if size > 1 else ''} (= {size * cv:g}) at market.",
                  "request": {"product_id": pid, "size": size, "side": side, "order_type": "market_order"}},
                 {"what": f"Stop-loss: {back} {size} at market if the price reaches {t['stop']:g} (reduce-only).",
                  "request": {"product_id": pid, "size": size, "side": back, "order_type": "market_order",
                              "stop_order_type": "stop_loss_order", "stop_price": f"{t['stop']:g}", "reduce_only": "true"}}]
        if t.get("target"):
            steps.append({"what": f"Target: {back} {size} at {t['target']:g} (limit, reduce-only).",
                          "request": {"product_id": pid, "size": size, "side": back, "order_type": "limit_order",
                                      "limit_price": f"{t['target']:g}", "reduce_only": "true"}})
        return steps

    def _send(self, step, t, done):
        r = self.request("POST", "/v2/orders", step["request"])
        return {"order_id": r.get("id"), "average_fill_price": r.get("average_fill_price")}

    def move_stop(self, trade, new_stop):
        ids = trade.get("broker_ids") or {}
        if not (self.live and ids.get("stop_id")):
            return super().move_stop(trade, new_stop)
        self.request("PUT", "/v2/orders", {"id": ids["stop_id"], "product_id": ids["product_id"],
                                           "stop_price": f"{new_stop:g}", "size": ids["size"]})
        return {"sent": True, "what": f"Stop moved to {new_stop:g} at Delta."}

    def still_open(self, trade):
        ids = trade.get("broker_ids") or {}
        if not (self.live and ids.get("product_id")):
            return None
        r = self.request("GET", "/v2/positions", query={"product_id": ids["product_id"]})
        size = abs(float((r or {}).get("size") or 0))
        return size >= float(ids.get("size") or 1)

    def close(self, trade):
        ids = trade.get("broker_ids") or {}
        if not (self.live and ids.get("product_id")):
            return super().close(trade)
        back = "sell" if trade["side"] == 1 else "buy"
        r = self.request("POST", "/v2/orders", {"product_id": ids["product_id"], "size": ids["size"], "side": back,
                                                "order_type": "market_order", "reduce_only": "true"})
        for k in ("stop_id", "target_id"):
            if ids.get(k):
                try:
                    self.request("DELETE", "/v2/orders", {"id": ids[k], "product_id": ids["product_id"]})
                except Exception as e:
                    log.warning("could not cancel %s: %s", ids[k], e)
        return {"sent": True, "what": f"Closed {ids['size']} contracts at market; stop and target cancelled.", "result": r}


# ---------------------------------------------------------------------------------------------- Binance spot
class Binance(Broker):
    key, title, can_short, sends_orders = "binance", "Binance", False, True

    def __init__(self, cfg=None, exchange=None):
        super().__init__(cfg)
        self._ex = exchange

    def ex(self):
        if self._ex is None:
            import ccxt
            k = _env("BINANCE_API_KEY", "BINANCE_API_SECRET")
            self._ex = ccxt.binance({"apiKey": k["BINANCE_API_KEY"], "secret": k["BINANCE_API_SECRET"], "enableRateLimit": True})
            self._ex.load_markets()
        return self._ex

    def symbol(self, t: dict) -> str:
        return t.get("broker_symbol") or (t["market"][:-4] + "/USDT" if t["market"].endswith("USDT") else t["market"])

    def orders(self, t: dict) -> list[dict]:
        sym, q = self.symbol(t), t["qty"]
        limit = t["stop"] * 0.995
        return [{"what": f"Buy {q:g} {sym} at market.", "kind": "entry",
                 "request": {"symbol": sym, "type": "market", "side": "buy", "amount": q}},
                {"what": f"Stop-loss: sell {q:g} if the price falls to {t['stop']:g} (limit {limit:.6g}).", "kind": "stop",
                 "request": {"symbol": sym, "type": "STOP_LOSS_LIMIT", "side": "sell", "amount": q, "price": limit,
                             "params": {"stopPrice": t["stop"], "timeInForce": "GTC"}}}]

    def _send(self, step, t, done):
        e, r = self.ex(), dict(step["request"])
        amount = float(e.amount_to_precision(r["symbol"], r["amount"]))
        price = float(e.price_to_precision(r["symbol"], r["price"])) if r.get("price") else None
        params = dict(r.get("params") or {})
        if "stopPrice" in params:
            params["stopPrice"] = float(e.price_to_precision(r["symbol"], params["stopPrice"]))
        o = e.create_order(r["symbol"], r["type"], r["side"], amount, price, params)
        return {"order_id": o.get("id"), "average_fill_price": o.get("average")}

    def move_stop(self, trade, new_stop):
        ids = trade.get("broker_ids") or {}
        if not (self.live and ids.get("stop_id")):
            return super().move_stop(trade, new_stop)
        sym = self.symbol(trade)
        e = self.ex()
        e.cancel_order(ids["stop_id"], sym)
        step = self.orders({**trade, "stop": new_stop})[1]
        res = self._send(step, trade, [])
        return {"sent": True, "what": f"Stop moved to {new_stop:g} at Binance.", "stop_id": res["order_id"]}

    def still_open(self, trade):
        sid = (trade.get("broker_ids") or {}).get("stop_id")
        if not (self.live and sid):
            return None
        status = (self.ex().fetch_order(sid, self.symbol(trade)) or {}).get("status")
        return {"open": True, "closed": False}.get(status)    # closed = the stop sold; canceled = ask the person

    def close(self, trade):
        ids = trade.get("broker_ids") or {}
        if not self.live:
            return super().close(trade)
        sym, e = self.symbol(trade), self.ex()
        if ids.get("stop_id"):
            try:
                e.cancel_order(ids["stop_id"], sym)
            except Exception as ex:
                log.warning("could not cancel stop: %s", ex)
        o = e.create_order(sym, "market", "sell", float(e.amount_to_precision(sym, trade["qty"])))
        return {"sent": True, "what": f"Sold {trade['qty']:g} {sym} at market; stop cancelled.", "result": {"id": o.get("id")}}


KINDS = {"manual": Manual, "angel": AngelOne, "delta": Delta, "binance": Binance}


def make_brokers(cfg: dict) -> dict:
    """{key: Broker} from the config's "brokers" block. "manual" always exists."""
    out = {"manual": Manual(cfg.get("manual"))}
    for key, c in (cfg or {}).items():
        if key in KINDS and key != "manual":
            out[key] = KINDS[key](c)
    return out


def ids_from(broker: Broker, p: dict) -> dict:
    """Remember the order ids a live placement returned, so stops can be moved and trades closed later."""
    if not p.get("sent"):
        return {}
    res = [r.get("result") or {} for r in p.get("results", [])]
    ids: dict = {}
    if broker.key == "angel":
        ids = {"order_id": res[0].get("order_id") if res else None, "gtt_id": res[1].get("gtt_id") if len(res) > 1 else None}
    elif broker.key == "delta":
        st = p["steps"]
        ids = {"product_id": st[0]["request"]["product_id"], "size": st[0]["request"]["size"],
               "entry_id": res[0].get("order_id") if res else None,
               "stop_id": res[1].get("order_id") if len(res) > 1 else None,
               "target_id": res[2].get("order_id") if len(res) > 2 else None}
    elif broker.key == "binance":
        ids = {"entry_id": res[0].get("order_id") if res else None, "stop_id": res[1].get("order_id") if len(res) > 1 else None}
    fill = res[0].get("average_fill_price") if res else None
    if fill:
        ids["fill"] = float(fill)
    return ids
