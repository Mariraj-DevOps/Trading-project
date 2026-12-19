"""Everything Mini Bot measures on every candle.

Each column is computed only from the current and past candles (never the future), so the same numbers can be
used for training, backtesting and live trading.
"""
from __future__ import annotations

import warnings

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


def zscore(s: pd.Series, n: int) -> pd.Series:
    m, sd = s.rolling(n, min_periods=max(10, n // 4)).mean(), s.rolling(n, min_periods=max(10, n // 4)).std()
    return (s - m) / sd.replace(0, np.nan)


def _asof(ltf_close_ms: np.ndarray, src: pd.DataFrame, cols: list[str], avail_ms: np.ndarray | None = None) -> pd.DataFrame:
    """For each candle, the latest row of `src` that was already KNOWN when the candle closed."""
    if src is None or len(src) == 0:
        return pd.DataFrame({c: np.full(len(ltf_close_ms), np.nan) for c in cols})
    r = src[cols].copy()
    r["avail"] = (src["ts"].to_numpy() if avail_ms is None else avail_ms).astype("int64")
    r = r.sort_values("avail")
    left = pd.DataFrame({"avail": ltf_close_ms.astype("int64")})
    m = pd.merge_asof(left, r, on="avail", direction="backward")
    return m[cols].reset_index(drop=True)


def intel_features(x: pd.DataFrame, tf: str, intel: dict | None) -> dict:
    """Futures market intelligence (Binance USDT-M): who is aggressive, how crowded, how much money is in."""
    n = len(x)
    out = {c: np.full(n, np.nan) for c in INTEL_COLUMNS}
    if not intel:
        return out
    close_ms = (x["ts"] + TF_MS[tf]).to_numpy()

    fl = intel.get("flow")
    if fl is not None and len(fl):                             # taker buy volume of the same candle
        m = _asof(x["ts"].to_numpy(), fl, ["volume", "taker_buy_volume"])
        vol = m["volume"].replace(0, np.nan)
        imb = 2 * m["taker_buy_volume"] / vol - 1               # -1 all sellers hit the bid … +1 all buyers lift the ask
        out["taker_imb"] = ema(imb, 3).to_numpy()
        out["taker_imb_z"] = zscore(imb, 100).to_numpy()
        delta = 2 * m["taker_buy_volume"] - m["volume"]
        out["cvd_24"] = (delta.rolling(24).sum() / vol.rolling(24).sum()).to_numpy()

    pr = intel.get("premium")
    if pr is not None and len(pr):                             # premium index close of the same candle
        m = _asof(x["ts"].to_numpy(), pr, ["premium"])
        bps = m["premium"] * 1e4
        out["prem"] = bps.to_numpy()
        out["prem_z"] = zscore(bps, 200).to_numpy()
        out["prem_chg"] = bps.diff(6).to_numpy()

    fu = intel.get("funding")
    if fu is not None and len(fu):                             # funding rate already SET before the candle closed
        f = fu.sort_values("ts").reset_index(drop=True).copy()
        f["fund"] = f["funding"] * 1e4
        f["fund_z"] = zscore(f["fund"], 90)
        f["fund_3d"] = f["fund"].rolling(9, min_periods=3).mean()
        m = _asof(close_ms, f, ["fund", "fund_z", "fund_3d"])
        for c in ("fund", "fund_z", "fund_3d"):
            out[c] = m[c].to_numpy()

    me = intel.get("metrics")
    if me is not None and len(me):                             # open interest + positioning snapshots
        m = _asof(close_ms, me, ["oi_value", "ls_acc", "top_ls_pos", "taker_ls"])
        loi = np.log(m["oi_value"].where(m["oi_value"] > 0))
        for k in (1, 6, 24):
            out[f"oi_chg_{k}"] = (100 * loi.diff(k)).to_numpy()
        out["oi_z"] = zscore(loi.diff(24), 100).to_numpy()
        out["ls_acc_z"] = zscore(np.log(m["ls_acc"].where(m["ls_acc"] > 0)), 100).to_numpy()
        out["top_ls_z"] = zscore(np.log(m["top_ls_pos"].where(m["top_ls_pos"] > 0)), 100).to_numpy()
        out["taker_ls"] = ema(np.log(m["taker_ls"].where(m["taker_ls"] > 0)), 3).to_numpy()
    return out


def leader_features(x: pd.DataFrame, tf: str, leader: pd.DataFrame | None) -> dict:
    """What BTC (the market leader) is doing, and how this coin is doing against it."""
    n = len(x)
    if leader is None or len(leader) == 0:
        return {c: np.full(n, np.nan) for c in LEADER_COLUMNS}
    b = leader.sort_values("ts").reset_index(drop=True).copy()
    batr = rma(true_range(b), 14)
    lc = np.log(b["close"])
    unit = (batr / b["close"]).replace(0, np.nan)
    for k in (1, 6, 24):
        b[f"btc_ret_{k}"] = lc.diff(k) / unit
    b["btc_dist_ema200"] = (b["close"] - ema(b["close"], 200)) / batr
    b["btc_vol_rank"] = rolling_rank(batr / b["close"], 200)
    cols = ["btc_ret_1", "btc_ret_6", "btc_ret_24", "btc_dist_ema200", "btc_vol_rank"]
    m = _asof(x["ts"].to_numpy(), b, cols)                     # same candle (both closed at the same time)
    out = {c: m[c].to_numpy() for c in cols}
    out["rel_strength_24"] = x["ret_24"].to_numpy() - out["btc_ret_24"]
    return out


# ------------------------------------------------------------------------------------------------ the feature table
def features(df: pd.DataFrame, tf: str, htf: pd.DataFrame | None = None, fear_greed: pd.DataFrame | None = None,
             intel: dict | None = None, leader: pd.DataFrame | None = None) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _features(df, tf, htf, fear_greed, intel, leader)


def _features(df, tf, htf, fear_greed, intel, leader) -> pd.DataFrame:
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
    x["weekday"] = dt.dt.weekday.astype(float)

    # higher timeframe + market mood
    ctx = htf_context(x, tf, htf, HTF_FOR.get(tf, "1d"))
    x["htf_trend"], x["htf_rsi"] = ctx["htf_trend"].to_numpy(), ctx["htf_rsi"].to_numpy()
    x["fear_greed"] = daily_series_to_candles(x, fear_greed, "value", 50.0)

    extra = {**intel_features(x, tf, intel), **leader_features(x, tf, leader)}
    x = pd.concat([x, pd.DataFrame(extra, index=x.index)], axis=1)
    return x.replace([np.inf, -np.inf], np.nan)


FEATURE_COLUMNS = [
    "ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "ret_48",
    "dist_ema20", "dist_ema50", "dist_ema200", "slope_ema20", "slope_ema50", "ema_stack", "adx", "di_diff",
    "rsi", "rsi_slope", "macd_hist", "bb_pctb", "bb_squeeze", "atr_pct", "atr_rank",
    "donch_pos", "break_up", "break_dn", "structure", "vol_z", "obv_slope",
    "body", "upper_wick", "lower_wick", "hour_sin", "hour_cos", "weekday",
    "htf_trend", "htf_rsi", "fear_greed",
]
INTEL_COLUMNS = [
    "taker_imb", "taker_imb_z", "cvd_24",                       # aggressive buyers vs sellers
    "prem", "prem_z", "prem_chg",                               # perpetual premium over spot
    "fund", "fund_z", "fund_3d",                                # funding rate: how crowded and on which side
    "oi_chg_1", "oi_chg_6", "oi_chg_24", "oi_z",                # money flowing into / out of positions
    "ls_acc_z", "top_ls_z", "taker_ls",                         # long/short positioning
]
LEADER_COLUMNS = ["btc_ret_1", "btc_ret_6", "btc_ret_24", "btc_dist_ema200", "btc_vol_rank", "rel_strength_24"]
ALL_FEATURES = FEATURE_COLUMNS + INTEL_COLUMNS + LEADER_COLUMNS
WARMUP = 250   # candles needed before every column is meaningful
