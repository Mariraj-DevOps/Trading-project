"""Live futures market intelligence from Binance's public futures API (no keys needed).

Gives the same columns as vision.py for the most recent days, so the live bot sees exactly what the model was
trained on. Works whatever exchange you trade on: Binance futures is simply the biggest crypto futures market,
so its funding, open interest and positioning describe the whole market's mood.
"""
from __future__ import annotations

import logging

import pandas as pd

from . import vision

log = logging.getLogger("mini.derivs")
_EX = None


def _ex():
    global _EX
    if _EX is None:
        import ccxt
        _EX = ccxt.binanceusdm({"enableRateLimit": True})
    return _EX


def _frame(rows: list, cols: dict) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=list(cols.values()))
    df = pd.DataFrame(rows)
    out = pd.DataFrame({dst: pd.to_numeric(df[src], errors="coerce") for src, dst in cols.items()})
    out["ts"] = out["ts"].astype("int64")
    return out.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def _klines(method, sym: str, tf: str, limit: int) -> list:
    rows = method({"symbol": sym, "interval": tf, "limit": min(limit, 1500)})
    return [{"ts": r[0], "volume": r[5], "taker_buy_volume": r[9], "close": r[4]} for r in rows]


def recent_intel(symbol: str, tf: str, limit: int = 600, ex=None) -> dict:
    """Latest flow, premium, funding and positioning for `symbol`. Missing pieces come back empty, never raise."""
    ex = ex or _ex()
    sym = vision.market_id(symbol)
    out: dict = {}
    try:
        out["flow"] = _frame(_klines(ex.fapiPublicGetKlines, sym, tf, limit),
                             {"ts": "ts", "volume": "volume", "taker_buy_volume": "taker_buy_volume"})
        pk = _klines(ex.fapiPublicGetPremiumIndexKlines, sym, tf, limit)
        out["premium"] = _frame(pk, {"ts": "ts", "close": "premium"})
        out["funding"] = _frame(ex.fapiPublicGetFundingRate({"symbol": sym, "limit": 200}),
                                {"fundingTime": "ts", "fundingRate": "funding"})
    except Exception as e:                                    # coin not on Binance futures, or no connection
        log.warning("%s: futures data unavailable (%s)", symbol, e)
        return {}
    try:
        q = {"symbol": sym, "period": "1h", "limit": 500}    # hourly, the same as the training history
        oi = _frame(ex.fapiDataGetOpenInterestHist(q), {"timestamp": "ts", "sumOpenInterest": "oi",
                                                         "sumOpenInterestValue": "oi_value"})
        parts = [oi,
                 _frame(ex.fapiDataGetGlobalLongShortAccountRatio(q), {"timestamp": "ts", "longShortRatio": "ls_acc"}),
                 _frame(ex.fapiDataGetTopLongShortAccountRatio(q), {"timestamp": "ts", "longShortRatio": "top_ls_acc"}),
                 _frame(ex.fapiDataGetTopLongShortPositionRatio(q), {"timestamp": "ts", "longShortRatio": "top_ls_pos"}),
                 _frame(ex.fapiDataGetTakerlongshortRatio(q), {"timestamp": "ts", "buySellRatio": "taker_ls"})]
        m = parts[0]
        for p in parts[1:]:
            m = m.merge(p, on="ts", how="outer")
        out["metrics"] = m.sort_values("ts").reset_index(drop=True)
    except Exception as e:
        log.warning("%s: open interest / positioning unavailable (%s)", symbol, e)
    return out


def merge_intel(history: dict | None, recent: dict | None) -> dict:
    """Archive history + the latest days from the API, newest value wins."""
    history, recent = history or {}, recent or {}
    out = {}
    for k in set(history) | set(recent):
        parts = [p for p in (history.get(k), recent.get(k)) if p is not None and len(p)]
        if parts:
            out[k] = (pd.concat(parts, ignore_index=True).drop_duplicates("ts", keep="last")
                      .sort_values("ts").reset_index(drop=True))
    return out
