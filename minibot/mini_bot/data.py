"""Candle download helpers (ccxt) and CSV loading."""
from __future__ import annotations

import time

import pandas as pd

from .indicators import TF_MS

COLS = ["ts", "open", "high", "low", "close", "volume"]


def to_frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLS)
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def closed_only(df: pd.DataFrame, tf: str, now_ms: int | None = None) -> pd.DataFrame:
    """Drop the candle that is still forming."""
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    return df[df["ts"] + TF_MS[tf] <= now_ms].reset_index(drop=True)


def fetch_recent(exchange, symbol: str, tf: str, limit: int = 600) -> pd.DataFrame:
    return closed_only(to_frame(exchange.fetch_ohlcv(symbol, tf, limit=limit)), tf, exchange.milliseconds())


def fetch_history(exchange, symbol: str, tf: str, days: int) -> pd.DataFrame:
    """Page through the exchange's candle history for the last `days` days."""
    since = exchange.milliseconds() - days * 86_400_000
    rows: list = []
    while True:
        batch = exchange.fetch_ohlcv(symbol, tf, since=since, limit=1000)
        if not batch:
            break
        rows += batch
        nxt = batch[-1][0] + TF_MS[tf]
        if nxt <= since or nxt >= exchange.milliseconds():
            break
        since = nxt
        time.sleep(exchange.rateLimit / 1000)
    return closed_only(to_frame(rows), tf, exchange.milliseconds())


def load_csv(path: str) -> pd.DataFrame:
    """CSV with columns ts(ms),open,high,low,close[,volume]."""
    df = pd.read_csv(path)
    if "volume" not in df:
        df["volume"] = 0.0
    return to_frame(df[COLS].values.tolist())


def resample(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Build higher-timeframe candles from lower ones (used when only a CSV is available)."""
    ms = TF_MS[tf]
    g = df.assign(bucket=(df["ts"] // ms) * ms).groupby("bucket")
    out = pd.DataFrame({
        "ts": g["ts"].first().index, "open": g["open"].first().values, "high": g["high"].max().values,
        "low": g["low"].min().values, "close": g["close"].last().values, "volume": g["volume"].sum().values,
    })
    return out.reset_index(drop=True)


def ts_to_date(ms: int):
    return pd.to_datetime(int(ms), unit="ms", utc=True).date()
