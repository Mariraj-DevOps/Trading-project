"""MetaTrader 5 connection: daily candles, account equity, and orders whose STOP LOSS sits on the broker's server.

Needs Windows, the MetaTrader 5 terminal installed and logged in to your broker, and `pip install MetaTrader5`.
Log in inside the terminal, or set MT5_LOGIN, MT5_PASSWORD and MT5_SERVER as environment variables (never in a
config file). Use a DEMO account first: MT5 brokers give free demo accounts with the same prices.

Symbol names differ between brokers (XAUUSD, XAUUSDm, GOLD, EURUSD.r …): use the exact names from your terminal's
Market Watch in trend.json.
"""
from __future__ import annotations

import logging
import os

import pandas as pd

log = logging.getLogger("mini.mt5")
MAGIC = 515151          # marks Mini Bot's own positions, so it never touches trades you placed by hand
_mt5 = None


def module(cfg: dict | None = None):
    """The MetaTrader5 package, initialised once."""
    global _mt5
    if _mt5 is not None:
        return _mt5
    try:
        import MetaTrader5 as mt
    except ImportError as e:
        raise SystemExit("MetaTrader5 package missing: run  pip install MetaTrader5  (Windows only)") from e
    cfg = cfg or {}
    kw = {}
    if cfg.get("terminal_path"):
        kw["path"] = cfg["terminal_path"]
    if os.environ.get("MT5_LOGIN"):
        kw.update(login=int(os.environ["MT5_LOGIN"]), password=os.environ.get("MT5_PASSWORD", ""),
                  server=os.environ.get("MT5_SERVER", ""))
    if not mt.initialize(**kw):
        raise SystemExit(f"MetaTrader 5 did not start: {mt.last_error()}. Is the terminal installed and logged in?")
    _mt5 = mt
    return mt


def use(mt) -> None:
    """Tests: plug in a fake MetaTrader5 module."""
    global _mt5
    _mt5 = mt


def daily(symbol: str, count: int, cfg: dict | None = None) -> pd.DataFrame:
    """Closed daily candles (today's unfinished candle is left out)."""
    mt = module(cfg)
    mt.symbol_select(symbol, True)
    rates = mt.copy_rates_from_pos(symbol, mt.TIMEFRAME_D1, 1, min(count, 99_000))
    if rates is None or len(rates) == 0:
        raise ValueError(f"no daily candles for {symbol}: {mt.last_error()}")
    df = pd.DataFrame(rates)
    return pd.DataFrame({"ts": df["time"].astype("int64") * 1000, "open": df["open"], "high": df["high"],
                         "low": df["low"], "close": df["close"], "volume": df.get("tick_volume", 0)})


class MT5Broker:
    """Market orders with a server-side stop loss; the stop is moved as the trend runs."""

    def __init__(self, cfg: dict | None = None, deviation: int = 30):
        self.mt = module(cfg)
        self.deviation = deviation

    # ------------------------------------------------------------------------------------------ account
    def equity(self) -> float:
        return float(self.mt.account_info().equity)

    def _info(self, symbol: str):
        self.mt.symbol_select(symbol, True)
        info = self.mt.symbol_info(symbol)
        if info is None:
            raise ValueError(f"{symbol} not found at this broker: check the name in Market Watch")
        return info

    def lots_for(self, symbol: str, risk_money: float, stop_distance: float, side: int,
                 max_value: float | None = None) -> float:
        """Lots so that a stop hit loses about risk_money (in account currency), within broker limits and
        using at most half of the free margin; and, with max_value, worth at most that much (account currency)."""
        info = self._info(symbol)
        per_lot = stop_distance / info.trade_tick_size * info.trade_tick_value
        if per_lot <= 0:
            return 0.0
        lots = risk_money / per_lot
        tick = self.mt.symbol_info_tick(symbol)
        price = tick.ask if side == 1 else tick.bid
        kind = self.mt.ORDER_TYPE_BUY if side == 1 else self.mt.ORDER_TYPE_SELL
        margin_one = self.mt.order_calc_margin(kind, symbol, 1.0, price) or 0
        free = float(self.mt.account_info().margin_free)
        if margin_one > 0:
            lots = min(lots, 0.5 * free / margin_one)
        if max_value is not None:
            value_one = price / info.trade_tick_size * info.trade_tick_value      # what 1 lot is worth
            if value_one > 0:
                lots = min(lots, max_value / value_one)
        step = info.volume_step
        lots = int(lots / step + 1e-9) * step
        lots = min(lots, info.volume_max)
        return round(lots, 8) if lots >= info.volume_min else 0.0

    def _filling(self, info) -> int:
        fm = int(getattr(info, "filling_mode", 0))
        if fm & 1:
            return self.mt.ORDER_FILLING_FOK
        if fm & 2:
            return self.mt.ORDER_FILLING_IOC
        return self.mt.ORDER_FILLING_RETURN

    def _send(self, req: dict, what: str):
        res = self.mt.order_send(req)
        if res is None or res.retcode != self.mt.TRADE_RETCODE_DONE:
            raise RuntimeError(f"{what} refused: {getattr(res, 'retcode', None)} {getattr(res, 'comment', self.mt.last_error())}")
        return res

    # ------------------------------------------------------------------------------------------ orders
    def open(self, symbol: str, side: int, lots: float, stop: float, comment: str = "mini trend") -> dict:
        info = self._info(symbol)
        tick = self.mt.symbol_info_tick(symbol)
        price = tick.ask if side == 1 else tick.bid
        req = {"action": self.mt.TRADE_ACTION_DEAL, "symbol": symbol, "volume": float(lots),
               "type": self.mt.ORDER_TYPE_BUY if side == 1 else self.mt.ORDER_TYPE_SELL, "price": price,
               "sl": round(stop, info.digits), "deviation": self.deviation, "magic": MAGIC, "comment": comment,
               "type_time": self.mt.ORDER_TIME_GTC, "type_filling": self._filling(info)}
        res = self._send(req, f"{symbol} open")
        ticket = self._ticket(symbol, res)
        return {"price": float(res.price or price), "ticket": ticket, "lots": float(lots)}

    def _ticket(self, symbol: str, res) -> int | None:
        for p in self.mt.positions_get(symbol=symbol) or ():
            if p.magic == MAGIC:
                return int(p.ticket)
        return int(getattr(res, "order", 0)) or None

    def position(self, symbol: str, ticket: int | None):
        for p in self.mt.positions_get(symbol=symbol) or ():
            if p.magic == MAGIC and (ticket is None or int(p.ticket) == int(ticket)):
                return p
        return None

    def move_stop(self, symbol: str, ticket: int, stop: float) -> None:
        info = self._info(symbol)
        self._send({"action": self.mt.TRADE_ACTION_SLTP, "symbol": symbol, "position": int(ticket),
                    "sl": round(stop, info.digits), "tp": 0.0, "magic": MAGIC}, f"{symbol} move stop")

    def close(self, symbol: str, ticket: int) -> float:
        p = self.position(symbol, ticket)
        if p is None:
            return self.last_exit_price(symbol, ticket)
        info = self._info(symbol)
        tick = self.mt.symbol_info_tick(symbol)
        buy = p.type == self.mt.POSITION_TYPE_BUY
        req = {"action": self.mt.TRADE_ACTION_DEAL, "symbol": symbol, "volume": float(p.volume),
               "type": self.mt.ORDER_TYPE_SELL if buy else self.mt.ORDER_TYPE_BUY, "position": int(ticket),
               "price": tick.bid if buy else tick.ask, "deviation": self.deviation, "magic": MAGIC,
               "comment": "mini trend exit", "type_time": self.mt.ORDER_TIME_GTC, "type_filling": self._filling(info)}
        res = self._send(req, f"{symbol} close")
        return float(res.price or (tick.bid if buy else tick.ask))

    def reduce(self, symbol: str, ticket: int, lots: float) -> tuple[float, float]:
        """Close part of a position (a trim). Returns (lots actually closed, fill price); (0, 0) if below the minimum."""
        p = self.position(symbol, ticket)
        if p is None:
            return 0.0, 0.0
        info = self._info(symbol)
        step = info.volume_step
        lots = round(min(int(lots / step + 1e-9) * step, float(p.volume) - info.volume_min), 8)
        if lots < info.volume_min:                    # too small, or it would leave less than the minimum
            return 0.0, 0.0
        tick = self.mt.symbol_info_tick(symbol)
        buy = p.type == self.mt.POSITION_TYPE_BUY
        req = {"action": self.mt.TRADE_ACTION_DEAL, "symbol": symbol, "volume": float(lots),
               "type": self.mt.ORDER_TYPE_SELL if buy else self.mt.ORDER_TYPE_BUY, "position": int(ticket),
               "price": tick.bid if buy else tick.ask, "deviation": self.deviation, "magic": MAGIC,
               "comment": "mini trend trim", "type_time": self.mt.ORDER_TIME_GTC, "type_filling": self._filling(info)}
        res = self._send(req, f"{symbol} trim")
        return lots, float(res.price or (tick.bid if buy else tick.ask))

    def last_exit_price(self, symbol: str, ticket: int) -> float | None:
        """Where the broker closed the position (e.g. the stop was hit while the bot was away)."""
        deals = self.mt.history_deals_get(position=int(ticket)) or ()
        outs = [d for d in deals if getattr(d, "entry", 0) in (1, 3)]      # DEAL_ENTRY_OUT / OUT_BY
        return float(outs[-1].price) if outs else None
