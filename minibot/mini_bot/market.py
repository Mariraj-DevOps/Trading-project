"""Where Mini Bot gets its data — the same way for backtests, analysis and live trading.

  history  : years of candles (+ futures intel) for training — Binance's public archive when trading on Binance,
             otherwise paged from your exchange's API
  recent   : the latest candles (+ intel) for the live decision
  frames   : ready-to-use feature tables for several coins at once (the model learns from all of them together)
"""
from __future__ import annotations

import logging

import pandas as pd

from . import data, derivs, vision
from .engine import build
from .indicators import HTF_FOR, TF_MS

log = logging.getLogger("mini.market")

DEFAULT_TRAIN_COINS = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "LTC"]


def symbol_for(base_or_symbol: str, quote: str = "USDT", market_type: str = "spot") -> str:
    """'SOL' -> 'SOL/USDT' (spot) or 'SOL/USDT:USDT' (futures). Full symbols are returned unchanged."""
    if "/" in base_or_symbol:
        return base_or_symbol
    return f"{base_or_symbol}/{quote}" + (f":{quote}" if market_type == "future" else "")


class Market:
    def __init__(self, ex, exchange: str = "binance", market_type: str = "spot", quote: str = "USDT",
                 use_intel: bool = True, use_archive: bool = True, intel_api=derivs.recent_intel):
        self.ex, self.exchange, self.market_type, self.quote = ex, exchange, market_type, quote
        self.use_intel, self.intel_api = use_intel, intel_api
        self.use_archive = use_archive and exchange == "binance"

    @property
    def leader(self) -> str:
        return symbol_for("BTC", self.quote, self.market_type)

    # -------------------------------------------------------------------------------------------- history
    def history(self, symbol: str, tf: str, days: int) -> pd.DataFrame:
        if self.use_archive:
            k = vision.klines(symbol, tf, days, "futures" if self.market_type == "future" else "spot")
            if len(k) > 500:
                k = k[data.COLS]
                if self.ex is not None:                    # the archive lags ~1 day: top up from the API
                    try:
                        k = data.to_frame(k.values.tolist() + data.fetch_recent(self.ex, symbol, tf, 500).values.tolist())
                    except Exception as e:
                        log.warning("%s %s: could not top up the archive (%s)", symbol, tf, e)
                return k
        return data.fetch_history(self.ex, symbol, tf, days)

    def intel_history(self, symbol: str, tf: str, days: int) -> dict | None:
        if not self.use_intel:
            return None
        hist = {}
        try:
            hist = vision.market_intel(symbol, tf, days)
        except Exception as e:
            log.warning("%s: futures archive unavailable (%s)", symbol, e)
        return derivs.merge_intel(hist, self.intel_recent(symbol, tf))

    # -------------------------------------------------------------------------------------------- live
    def recent(self, symbol: str, tf: str, limit: int = 600) -> pd.DataFrame:
        return data.fetch_recent(self.ex, symbol, tf, limit)

    def intel_recent(self, symbol: str, tf: str) -> dict | None:
        if not self.use_intel or self.intel_api is None:
            return None
        try:
            return self.intel_api(symbol, tf)
        except Exception as e:
            log.warning("%s: live futures data unavailable (%s)", symbol, e)
            return {}

    # -------------------------------------------------------------------------------------------- feature tables
    def history_frames(self, symbols: list, tf: str, days: int, fng=None) -> dict:
        """Feature tables for training: every coin, with its higher timeframe, futures intel and BTC as leader."""
        htf_tf = HTF_FOR[tf]
        raw = {}
        for sym in dict.fromkeys(symbols + ([self.leader] if self.use_intel else [])):
            try:
                raw[sym] = self.history(sym, tf, days)
            except Exception as e:
                log.warning("%s %s: no history (%s)", sym, tf, e)
        leader = raw.get(self.leader)
        frames = {}
        for sym in symbols:
            k = raw.get(sym)
            if k is None or len(k) < 1000:
                log.warning("%s %s: not enough history, left out", sym, tf)
                continue
            frames[sym] = build(k, tf, data.resample(k, htf_tf), fng, self.intel_history(sym, tf, days),
                                leader if self.use_intel else None)
        return frames

    def live_frame(self, symbol: str, tf: str, fng=None, limit: int = 600, candles: pd.DataFrame | None = None) -> pd.DataFrame:
        """Feature table of the latest closed candles, for the live decision."""
        k = candles if candles is not None else self.recent(symbol, tf, limit)
        htf = data.resample(k, HTF_FOR[tf]) if len(k) else k
        try:                                                # proper higher-timeframe candles reach further back
            htf = self.recent(symbol, HTF_FOR[tf], 400)
        except Exception:
            pass
        leader = None
        if self.use_intel:
            leader = k if symbol == self.leader else self.recent(self.leader, tf, limit)
        return build(k, tf, htf, fng, self.intel_recent(symbol, tf), leader)


def candle_close_ms(f: pd.DataFrame, tf: str) -> int:
    return int(f["ts"].iat[-1]) + TF_MS[tf]
