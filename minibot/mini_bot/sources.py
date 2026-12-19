"""Daily candles for the Trend Portfolio, from wherever you have them.

  mt5      your MT5 broker (Windows, MetaTrader 5 terminal installed and logged in) — the same prices you trade
  yahoo    free daily history, decades deep, for gold, forex, indices, stocks and crypto (research only)
  binance  Binance's public archive (crypto; also PAXG = gold token, EUR/GBP/AUD vs USDT)
  csv      a folder of CSV files named <market>.csv with ts(ms) or date, open, high, low, close
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.request

import pandas as pd

from . import vision

log = logging.getLogger("mini.sources")
COLS = ["ts", "open", "high", "low", "close", "volume"]


def to_ms(dt: pd.Series) -> pd.Series:
    """Datetimes -> epoch milliseconds (whatever resolution pandas uses internally)."""
    return ((dt - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).astype("int64")


def _daily_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    dt = (pd.to_datetime(df["ts"], utc=True) if df["ts"].dtype == object
          else pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True))
    df["ts"] = to_ms(dt.dt.normalize())
    if "volume" not in df:
        df["volume"] = 0.0
    return df[COLS].drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)


def yahoo_daily(symbol: str, years: float) -> pd.DataFrame:
    end = int(time.time())
    start = end - int(years * 365.25 * 86400)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={start}&period2={end}&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        res = json.load(r)["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"ts": pd.Series(res["timestamp"], dtype="int64") * 1000, "open": q["open"], "high": q["high"],
                       "low": q["low"], "close": q["close"], "volume": q.get("volume")})
    return _daily_frame(df)


def binance_daily(symbol: str, years: float) -> pd.DataFrame:
    k = vision.klines(symbol, "1d", int(years * 365.25), "spot")
    return _daily_frame(k[COLS]) if len(k) else pd.DataFrame(columns=COLS)


def csv_daily(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    if "ts" not in df:
        df["ts"] = to_ms(pd.to_datetime(df["date"], utc=True))
    return _daily_frame(df)


def load_daily(source: str, markets: dict, years: float, cfg: dict | None = None) -> dict:
    """{market name: daily candles} for every market that has data at this source."""
    cfg = cfg or {}
    out = {}
    for name, m in markets.items():
        try:
            if source == "mt5":
                from . import mt5
                df = mt5.daily(name, int(years * 365.25 * 5 / 7) + 50, cfg.get("mt5", {}))
            elif source == "yahoo":
                sym = m.sources.get("yahoo")
                df = yahoo_daily(sym, years) if sym else None
            elif source == "binance":
                sym = m.sources.get("binance")
                df = binance_daily(sym, years) if sym else None
            elif source == "csv":
                p = os.path.join(cfg.get("csv_folder", "data"), m.sources.get("csv", f"{name}.csv"))
                df = csv_daily(p) if os.path.exists(p) else None
            else:
                raise ValueError(f"unknown source {source}")
        except Exception as e:
            log.warning("%s: no data from %s (%s)", name, source, e)
            df = None
        if df is not None and len(df):
            out[name] = df
    return out
