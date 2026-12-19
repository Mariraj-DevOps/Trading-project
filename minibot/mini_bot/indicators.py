"""Everything Mini Bot measures on every candle.

Each column is computed only from the current and past candles (never the future), so the same numbers can be
used for training, backtesting and live trading.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TF_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "1d": 86_400_000, "1w": 604_800_000,
}
HTF_FOR = {"15m": "1h", "30m": "4h", "1h": "4h", "2h": "1d", "4h": "1d"}


# ------------------------------------------------------------------------------------------------ building blocks
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up, dn = rma(d.clip(lower=0), n), rma(-d.clip(upper=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def dmi(df: pd.DataFrame, n: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    up, dn = df["high"].diff(), -df["low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = rma(true_range(df), n)
    pdi, mdi = 100 * rma(plus, n) / tr, 100 * rma(minus, n) / tr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return pdi, mdi, rma(dx.fillna(0), n)


def rolling_rank(s: pd.Series, n: int) -> pd.Series:
    """Where today's value sits among the last n values: 0 = lowest, 1 = highest."""
    return s.rolling(n, min_periods=max(10, n // 4)).rank(pct=True)


def htf_context(ltf: pd.DataFrame, ltf_tf: str, htf: pd.DataFrame | None, htf_tf: str) -> pd.DataFrame:
    """Higher-timeframe trend and RSI, taken only from HTF candles that had CLOSED when each LTF candle closed."""
    n = len(ltf)
    if htf is None or htf.empty:
        return pd.DataFrame({"htf_trend": np.zeros(n), "htf_rsi": np.full(n, 50.0)})
    h = htf[["ts", "close"]].copy()
    e50 = ema(h["close"], 50)
    h["htf_trend"] = np.sign(h["close"] - e50) + np.sign(e50.diff(3))
    h["htf_rsi"] = rsi(h["close"], 14)
    h["avail"] = (h["ts"] + TF_MS[htf_tf]).astype("int64")
    left = pd.DataFrame({"avail": (ltf["ts"] + TF_MS[ltf_tf]).astype("int64").to_numpy()})
    m = pd.merge_asof(left, h[["avail", "htf_trend", "htf_rsi"]].sort_values("avail"), on="avail", direction="backward")
    return pd.DataFrame({"htf_trend": m["htf_trend"].fillna(0).to_numpy(), "htf_rsi": m["htf_rsi"].fillna(50).to_numpy()})


def daily_series_to_candles(ltf: pd.DataFrame, daily: pd.DataFrame | None, col: str, default: float) -> np.ndarray:
    """Attach a once-a-day number (e.g. Fear & Greed) using YESTERDAY's value, so nothing leaks from the future."""
    if daily is None or daily.empty:
        return np.full(len(ltf), default)
    d = daily[["ts", col]].copy()
    d["avail"] = (d["ts"] + TF_MS["1d"]).astype("int64")
    left = pd.DataFrame({"avail": ltf["ts"].astype("int64").to_numpy()})
    m = pd.merge_asof(left, d[["avail", col]].sort_values("avail"), on="avail", direction="backward")
    return m[col].fillna(default).to_numpy()


# ------------------------------------------------------------------------------------------------ the feature table
def features(df: pd.DataFrame, tf: str, htf: pd.DataFrame | None = None, fear_greed: pd.DataFrame | None = None) -> pd.DataFrame:
    x = df.reset_index(drop=True).copy()
    c, h, l, o, v = x["close"], x["high"], x["low"], x["open"], x["volume"]
    atr = rma(true_range(x), 14)
    x["atr"] = atr
    lc = np.log(c)

    # momentum over several horizons
    for k in (1, 3, 6, 12, 24, 48):
        x[f"ret_{k}"] = lc.diff(k) / (atr / c).replace(0, np.nan)

    # trend
    for n in (20, 50, 200):
        e = ema(c, n)
        x[f"ema{n}"] = e
        x[f"dist_ema{n}"] = (c - e) / atr
    x["slope_ema20"] = x["ema20"].diff(5) / atr
    x["slope_ema50"] = x["ema50"].diff(10) / atr
    x["ema_stack"] = np.sign(x["ema20"] - x["ema50"]) + np.sign(x["ema50"] - x["ema200"])
    pdi, mdi, adx = dmi(x, 14)
    x["adx"], x["di_diff"] = adx, (pdi - mdi)

    # oscillators
    x["rsi"] = rsi(c, 14)
    x["rsi_slope"] = x["rsi"].diff(3)
    macd = ema(c, 12) - ema(c, 26)
    x["macd_hist"] = (macd - ema(macd, 9)) / atr

    # volatility
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    x["bb_pctb"] = (c - (mid - 2 * sd)) / (4 * sd).replace(0, np.nan)
    bw = 4 * sd / mid
    x["bb_squeeze"] = rolling_rank(bw, 120)
    x["atr_pct"] = atr / c
    x["atr_rank"] = rolling_rank(atr / c, 200)

    # breakout / range position
    hi20, lo20 = h.rolling(20).max().shift(), l.rolling(20).min().shift()
    x["donch_pos"] = (c - lo20) / (hi20 - lo20).replace(0, np.nan)
    x["break_up"] = (c > hi20).astype(float)
    x["break_dn"] = (c < lo20).astype(float)

    # market structure: higher highs & higher lows (+) or lower highs & lower lows (-)
    hh = np.sign(h.rolling(10).max() - h.rolling(10).max().shift(10))
    hl = np.sign(l.rolling(10).min() - l.rolling(10).min().shift(10))
    x["structure"] = hh + hl

    # volume
    x["vol_z"] = (v - v.rolling(50).mean()) / v.rolling(50).std().replace(0, np.nan)
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    x["obv_slope"] = obv.diff(10) / (v.rolling(50).mean() * 10).replace(0, np.nan)

    # candle shape
    rng = (h - l).replace(0, np.nan)
    x["body"] = (c - o) / rng
    x["upper_wick"] = (h - np.maximum(o, c)) / rng
    x["lower_wick"] = (np.minimum(o, c) - l) / rng

    # time (crypto trades 24/7, but activity differs by hour and weekday)
    dt = pd.to_datetime(x["ts"], unit="ms", utc=True)
    hour = dt.dt.hour + dt.dt.minute / 60
    x["hour_sin"], x["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    x["weekday"] = dt.dt.dayofweek.astype(float)

    # higher timeframe + market mood
    ctx = htf_context(x, tf, htf, HTF_FOR.get(tf, "1d"))
    x["htf_trend"], x["htf_rsi"] = ctx["htf_trend"].to_numpy(), ctx["htf_rsi"].to_numpy()
    x["fear_greed"] = daily_series_to_candles(x, fear_greed, "value", 50.0)

    return x.replace([np.inf, -np.inf], np.nan)


FEATURE_COLUMNS = [
    "ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "ret_48",
    "dist_ema20", "dist_ema50", "dist_ema200", "slope_ema20", "slope_ema50", "ema_stack", "adx", "di_diff",
    "rsi", "rsi_slope", "macd_hist", "bb_pctb", "bb_squeeze", "atr_pct", "atr_rank",
    "donch_pos", "break_up", "break_dn", "structure", "vol_z", "obv_slope",
    "body", "upper_wick", "lower_wick", "hour_sin", "hour_cos", "weekday",
    "htf_trend", "htf_rsi", "fear_greed",
]
WARMUP = 250   # candles needed before every column is meaningful
