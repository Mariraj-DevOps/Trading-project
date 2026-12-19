"""Years of free Binance history from the official public archive (data.binance.vision), cached on disk.

Used for training and backtesting. It is much faster than paging the API and holds more than plain candles:
  * candles with TAKER BUY volume (who is hitting the market: buyers or sellers)
  * futures funding rate (what longs pay shorts every 8h → how crowded longs are)
  * premium index (perpetual price vs spot index, every candle)
  * open interest and long/short ratios (how much money is in positions, and on which side)

Files are downloaded once into ./cache and reused. The archive lags by about a day; the live bot fills the last
days from the exchange API (see derivs.py).
"""
from __future__ import annotations

import io
import logging
import os
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import pandas as pd

log = logging.getLogger("mini.vision")

HOSTS = ([os.environ["MINI_VISION_HOST"]] if os.environ.get("MINI_VISION_HOST") else []) + [
    "https://data.binance.vision", "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"]
CACHE = os.environ.get("MINI_CACHE", os.path.join(os.getcwd(), "cache"))
KLINE_COLS = ["ts", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count",
              "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
METRIC_COLS = {"sum_open_interest": "oi", "sum_open_interest_value": "oi_value",
               "count_toptrader_long_short_ratio": "top_ls_acc", "sum_toptrader_long_short_ratio": "top_ls_pos",
               "count_long_short_ratio": "ls_acc", "sum_taker_long_short_vol_ratio": "taker_ls"}


def market_id(symbol: str) -> str:
    """'BTC/USDT' or 'BTC/USDT:USDT' -> 'BTCUSDT'."""
    return symbol.split(":")[0].replace("/", "")


# ------------------------------------------------------------------------------------------------ download + cache
def _download(path: str) -> bytes | None:
    for host in HOSTS:
        for attempt in range(3):
            try:
                with urllib.request.urlopen(f"{host}/{path}", timeout=30) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    break                                    # not on this host (e.g. month not published yet)
                time.sleep(1 + attempt)
            except Exception:
                time.sleep(1 + attempt)
    return None


def _cached_csv(path: str, cache_name: str, parse, final: bool) -> pd.DataFrame | None:
    """Download one archive zip, parse it, and keep the parsed CSV. `final` = the period is over (safe to cache)."""
    fn = os.path.join(CACHE, cache_name)
    if os.path.exists(fn):
        return pd.read_csv(fn) if os.path.getsize(fn) > 1 else None
    raw = _download(path)
    df = None
    if raw:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            with z.open(z.namelist()[0]) as fh:
                df = parse(fh.read())
    if final:
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        if df is None:
            open(fn, "w").close()                            # remember "nothing there" (e.g. coin not listed yet)
        else:
            df.to_csv(fn, index=False)
    return df


def _read(b: bytes, cols: list[str]) -> pd.DataFrame:
    text = b.decode()
    header = text[:20].lower().startswith(("open_time", "calc_time", "create_time"))
    return pd.read_csv(io.StringIO(text), header=0 if header else None, names=None if header else cols)


def _months(start: date, end: date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def _today() -> date:
    return datetime.now(timezone.utc).date()


def _monthly(kind: str, sym: str, days: int, path_for, parse) -> pd.DataFrame:
    end = _today()
    start = end - timedelta(days=days)
    jobs = []
    for y, m in _months(start, end):
        month_over = (y, m) < (end.year, end.month)
        if month_over:
            p, name = path_for(f"{y}-{m:02d}")
            jobs.append((p, f"{kind}/{sym}/{y}-{m:02d}.csv", True))
        else:                                                # current month: daily files
            d = date(y, m, 1)
            while d < end:
                p, name = path_for(d.isoformat(), daily=True)
                jobs.append((p, f"{kind}/{sym}/{d.isoformat()}.csv", d < end - timedelta(days=1)))
                d += timedelta(days=1)
    with ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(lambda j: _cached_csv(j[0], j[1], parse, j[2]), jobs))
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------------ public functions
def klines(symbol: str, tf: str, days: int, market: str = "futures") -> pd.DataFrame:
    """Candles: ts, open, high, low, close, volume, taker_buy_volume. market = 'futures' (USDT-M) or 'spot'."""
    sym = market_id(symbol)
    base = "data/futures/um" if market == "futures" else "data/spot"

    def path_for(period, daily=False):
        return f"{base}/{'daily' if daily else 'monthly'}/klines/{sym}/{tf}/{sym}-{tf}-{period}.zip", None

    def parse(b):
        df = _read(b, KLINE_COLS)
        df.columns = KLINE_COLS[: len(df.columns)]
        return df[["ts", "open", "high", "low", "close", "volume", "taker_buy_volume"]]

    df = _monthly(f"klines-{market}-{tf}", sym, days, path_for, parse)
    if df.empty:
        return df
    df["ts"] = df["ts"].astype("int64")
    df.loc[df["ts"] > 10**14, "ts"] //= 1000                 # newer spot files use microseconds
    cutoff = int((time.time() - days * 86400) * 1000)
    return df[df["ts"] >= cutoff].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def premium(symbol: str, tf: str, days: int) -> pd.DataFrame:
    """Premium index candles: ts, premium (close of the candle: perpetual vs spot index, as a fraction)."""
    sym = market_id(symbol)

    def path_for(period, daily=False):
        return f"data/futures/um/{'daily' if daily else 'monthly'}/premiumIndexKlines/{sym}/{tf}/{sym}-{tf}-{period}.zip", None

    def parse(b):
        df = _read(b, KLINE_COLS)
        df.columns = KLINE_COLS[: len(df.columns)]
        return pd.DataFrame({"ts": df["ts"], "premium": df["close"]})

    df = _monthly(f"premium-{tf}", sym, days, path_for, parse)
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True) if len(df) else df


def funding(symbol: str, days: int) -> pd.DataFrame:
    """Funding rate history: ts (when it was set), funding (fraction per 8h)."""
    sym = market_id(symbol)

    def path_for(period, daily=False):
        if daily:                                            # funding is only published monthly
            return f"data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{period[:7]}.zip", None
        return f"data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{period}.zip", None

    def parse(b):
        df = _read(b, ["calc_time", "funding_interval_hours", "last_funding_rate"])
        return pd.DataFrame({"ts": df["calc_time"], "funding": df["last_funding_rate"]})

    df = _monthly("funding", sym, days, path_for, parse)
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True) if len(df) else df


def metrics(symbol: str, days: int) -> pd.DataFrame:
    """Open interest + long/short ratios, one row per hour (last snapshot of the hour, stamped at the hour's end):
    ts, oi, oi_value, top_ls_acc, top_ls_pos, ls_acc, taker_ls. Published as daily files only."""
    sym = market_id(symbol)
    end = _today()
    start = end - timedelta(days=days)

    def parse(b):
        df = pd.read_csv(io.BytesIO(b))
        ts = pd.to_datetime(df["create_time"], utc=True)
        out = pd.DataFrame({"ts": ((ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).astype("int64")})
        for src, dst in METRIC_COLS.items():
            out[dst] = pd.to_numeric(df.get(src), errors="coerce")
        out = out.sort_values("ts")
        out["hour"] = out["ts"] // 3_600_000
        out = out.groupby("hour").last().reset_index()
        out["ts"] = (out.pop("hour") + 1) * 3_600_000        # last snapshot of each hour, known at the hour's end
        return out

    jobs, d = [], start
    while d < end:
        jobs.append((f"data/futures/um/daily/metrics/{sym}/{sym}-metrics-{d.isoformat()}.zip",
                     f"metrics/{sym}/{d.isoformat()}.csv", d < end - timedelta(days=1)))
        d += timedelta(days=1)
    with ThreadPoolExecutor(16) as pool:
        parts = list(pool.map(lambda j: _cached_csv(j[0], j[1], parse, j[2]), jobs))
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def market_intel(symbol: str, tf: str, days: int, with_metrics: bool = True) -> dict:
    """Everything above for one coin, as the dict that indicators.features(..., intel=) expects."""
    k = klines(symbol, tf, days, "futures")
    out = {"flow": k[["ts", "volume", "taker_buy_volume"]] if len(k) else pd.DataFrame(),
           "premium": premium(symbol, tf, days), "funding": funding(symbol, days + 30)}
    if with_metrics:
        out["metrics"] = metrics(symbol, days + 3)
    return out
