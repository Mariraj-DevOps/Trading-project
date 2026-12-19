"""Order placement for Mini Bot. PaperBroker simulates fills on real prices; LiveBroker sends real orders through ccxt."""
from __future__ import annotations

import logging

log = logging.getLogger("mini.broker")


class PaperBroker:
    """No keys, no real orders. Uses live public prices and keeps a simulated balance."""

    def __init__(self, exchange, start_equity: float, fee_pct: float = 0.05, slippage_pct: float = 0.02):
        self.ex = exchange
        self.balance = float(start_equity)
        self.fee = fee_pct / 100
        self.slip = slippage_pct / 100
        self.open_pos: dict[str, dict] = {}

    # -- state persistence so a restart keeps the paper balance
    def dump(self) -> dict:
        return {"balance": self.balance, "open_pos": self.open_pos}

    def load(self, d: dict | None) -> None:
        if d:
            self.balance = d.get("balance", self.balance)
            self.open_pos = d.get("open_pos", {})

    def price(self, symbol: str) -> float:
        return float(self.ex.fetch_ticker(symbol)["last"])

    def equity(self) -> float:
        eq = self.balance
        for sym, p in self.open_pos.items():
            eq += p["side"] * p["qty"] * (self.price(sym) - p["entry"])
        return eq

    def round_qty(self, symbol: str, qty: float) -> float:
        return float(f"{qty:.6g}")

    def min_qty(self, symbol: str) -> float:
        return 0.0

    def open(self, symbol: str, side: int, qty: float, stop: float, target: float) -> tuple[float, list]:
        px = self.price(symbol) * (1 + side * self.slip)
        self.balance -= qty * px * self.fee
        self.open_pos[symbol] = {"side": side, "qty": qty, "entry": px}
        return px, []

    def is_open(self, symbol: str) -> bool:
        return symbol in self.open_pos

    def cancel(self, symbol: str, order_ids: list | None) -> None:
        pass

    def close(self, symbol: str, side: int, qty: float, order_ids: list | None = None) -> float:
        p = self.open_pos.pop(symbol, None)
        px = self.price(symbol) * (1 - side * self.slip)
        if p:
            self.balance += p["side"] * p["qty"] * (px - p["entry"]) - p["qty"] * px * self.fee
        return px


class LiveBroker:
    """Real orders. Spot = long only, stop watched by the bot. Futures = longs and shorts, plus a protective
    stop order on the exchange so you are covered even if the bot or your internet goes down."""

    def __init__(self, exchange, market_type: str, quote: str, leverage: int = 1):
        self.ex = exchange
        self.futures = market_type == "future"
        self.quote = quote
        self.leverage = leverage
        self._lev_set: set[str] = set()

    def dump(self) -> dict:
        return {}

    def load(self, d: dict | None) -> None:
        pass

    def price(self, symbol: str) -> float:
        return float(self.ex.fetch_ticker(symbol)["last"])

    def equity(self) -> float:
        bal = self.ex.fetch_balance()
        return float(bal["total"].get(self.quote) or 0.0)

    def round_qty(self, symbol: str, qty: float) -> float:
        return float(self.ex.amount_to_precision(symbol, qty))

    def min_qty(self, symbol: str) -> float:
        m = self.ex.market(symbol)
        return float(((m.get("limits") or {}).get("amount") or {}).get("min") or 0.0)

    def _prepare(self, symbol: str) -> None:
        if self.futures and symbol not in self._lev_set:
            try:
                self.ex.set_leverage(self.leverage, symbol)
            except Exception as e:  # some exchanges set leverage elsewhere
                log.warning("could not set leverage on %s: %s", symbol, e)
            self._lev_set.add(symbol)

    def _protect(self, symbol: str, side: int, qty: float, key: str, price: float) -> str | None:
        """Reduce-only stop-loss or take-profit order that lives on the exchange (futures only)."""
        if not self.futures:
            return None
        try:
            o = self.ex.create_order(symbol, "market", "sell" if side == 1 else "buy", qty, None,
                                     {key: float(self.ex.price_to_precision(symbol, price)), "reduceOnly": True})
            return o.get("id")
        except Exception as e:
            log.error("%s NOT PLACED on %s (the bot will still watch it): %s", key, symbol, e)
            return None

    def open(self, symbol: str, side: int, qty: float, stop: float, target: float) -> tuple[float, list]:
        if side == -1 and not self.futures:
            raise RuntimeError("short selling needs market_type 'future'")
        self._prepare(symbol)
        o = self.ex.create_order(symbol, "market", "buy" if side == 1 else "sell", qty)
        px = float(o.get("average") or o.get("price") or self.price(symbol))
        ids = [self._protect(symbol, side, qty, "stopLossPrice", stop),
               self._protect(symbol, side, qty, "takeProfitPrice", target)]
        return px, [i for i in ids if i]

    def _cancel(self, symbol: str, order_id: str | None) -> None:
        if order_id:
            try:
                self.ex.cancel_order(order_id, symbol)
            except Exception as e:
                log.warning("cancel %s on %s failed (may already be gone): %s", order_id, symbol, e)

    def cancel(self, symbol: str, order_ids: list | None) -> None:
        """Remove leftover protective orders (e.g. the take-profit after the stop filled)."""
        for oid in order_ids or []:
            self._cancel(symbol, oid)

    def is_open(self, symbol: str) -> bool:
        if not self.futures:
            return True
        try:
            for p in self.ex.fetch_positions([symbol]):
                if abs(float(p.get("contracts") or 0)) > 0:
                    return True
            return False
        except Exception as e:
            log.warning("could not read positions for %s: %s", symbol, e)
            return True

    def close(self, symbol: str, side: int, qty: float, order_ids: list | None = None) -> float:
        for oid in order_ids or []:
            self._cancel(symbol, oid)
        params = {"reduceOnly": True} if self.futures else {}
        o = self.ex.create_order(symbol, "market", "sell" if side == 1 else "buy", qty, None, params)
        return float(o.get("average") or o.get("price") or self.price(symbol))
