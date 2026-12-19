"""Mari Trend Pilot rules in Python — the same logic as pine/mari-trend-pilot.pine.

1. Trend   : EMA(mid) > EMA(slow), close > EMA(slow), higher timeframe agrees.  ADX < adx_min = choppy, no trade.
2. Wait    : in an uptrend, wait for price to pull back to EMA(fast).
3. Trigger : green candle closes above EMA(fast) and above the previous high  -> BUY  (mirror for SELL).
4. Stop    : beyond the pullback extreme plus sl_pad * ATR. Skip if the stop is wider than max_risk_atr * ATR.
5. Targets : TP1/TP2/TP3 at tp1_r/tp2_r/tp3_r times the risk. After TP1 the stop goes to entry, then trails.
6. Exit    : stop / break-even / trailing stop hit, or the trend flips.
Everything is evaluated on CLOSED candles only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

import numpy as np
import pandas as pd

TF_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "1d": 86_400_000, "1w": 604_800_000,
}
# Same auto higher-timeframe choice as the Pine script.
HTF_FOR = {"5m": "1h", "15m": "1h", "30m": "4h", "1h": "4h", "2h": "1d", "4h": "1d", "1d": "1w"}


@dataclass
class Params:
    fast: int = 20
    mid: int = 50
    slow: int = 200
    adx_len: int = 14
    adx_min: float = 20.0
    use_htf: bool = True
    htf_ema: int = 50
    atr_len: int = 14
    sl_pad: float = 0.5
    max_risk_atr: float = 3.0
    tp1_r: float = 1.0
    tp2_r: float = 2.0
    tp3_r: float = 3.0
    be_after_tp1: bool = True
    trail_mult: float = 3.0
    allow_short: bool = True

    @classmethod
    def from_dict(cls, d: dict | None) -> "Params":
        d = d or {}
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown strategy settings: {sorted(unknown)}")
        return cls(**d)


@dataclass
class Trade:
    side: int            # 1 = long, -1 = short
    entry: float
    stop: float
    risk: float          # price distance entry -> initial stop (1R)
    t1: float
    t2: float
    t3: float
    entry_ts: int
    hit1: bool = False
    hit2: bool = False
    hit3: bool = False
    exit: float | None = None
    exit_ts: int | None = None
    reason: str | None = None

    @property
    def r(self) -> float | None:
        if self.exit is None:
            return None
        return (self.exit - self.entry) * self.side / self.risk

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Trade":
        return cls(**d)


# ---------------------------------------------------------------------------------------------------------------
# Indicators (TradingView-style: EMA, Wilder RMA for ATR / ADX)
# ---------------------------------------------------------------------------------------------------------------
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)


def adx(df: pd.DataFrame, n: int) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = rma(true_range(df), n)
    pdi = 100 * rma(plus, n) / tr
    mdi = 100 * rma(minus, n) / tr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return rma(dx.fillna(0), n)


def htf_bias(ltf: pd.DataFrame, ltf_tf: str, htf: pd.DataFrame | None, htf_tf: str, ema_len: int) -> np.ndarray:
    """+1 / -1 / 0 per LTF candle, using only HTF candles that had fully CLOSED when that LTF candle closed."""
    if htf is None or htf.empty:
        return np.zeros(len(ltf))
    h = htf[["ts", "close"]].copy()
    h["bias"] = np.sign(h["close"] - ema(h["close"], ema_len))
    h["avail"] = (h["ts"] + TF_MS[htf_tf]).astype("int64")
    left = pd.DataFrame({"avail": (ltf["ts"] + TF_MS[ltf_tf]).astype("int64").values})
    m = pd.merge_asof(left, h[["avail", "bias"]].sort_values("avail"), on="avail", direction="backward")
    return m["bias"].fillna(0).to_numpy()


def prepare(df: pd.DataFrame, p: Params, bias: np.ndarray) -> pd.DataFrame:
    out = df.reset_index(drop=True).copy()
    out["emaF"] = ema(out["close"], p.fast)
    out["emaM"] = ema(out["close"], p.mid)
    out["emaS"] = ema(out["close"], p.slow)
    out["atr"] = rma(true_range(out), p.atr_len)
    out["adx"] = adx(out, p.adx_len)
    out["htf"] = bias
    htf_up = (out["htf"] > 0) | (not p.use_htf)
    htf_dn = (out["htf"] < 0) | (not p.use_htf)
    out["up"] = (out["emaM"] > out["emaS"]) & (out["close"] > out["emaS"]) & htf_up
    out["dn"] = (out["emaM"] < out["emaS"]) & (out["close"] < out["emaS"]) & htf_dn
    out["strong"] = out["adx"] >= p.adx_min
    return out


# ---------------------------------------------------------------------------------------------------------------
# Trade management — shared by the backtest and the live bot so both behave identically
# ---------------------------------------------------------------------------------------------------------------
def manage(t: Trade, bar: dict, p: Params) -> tuple[float | None, str | None, list[str]]:
    """Update an open trade with one closed candle. Returns (exit_price, reason, events)."""
    events: list[str] = []
    s = t.side
    stop_hit = bar["low"] <= t.stop if s == 1 else bar["high"] >= t.stop
    if stop_hit:  # checked first: if stop and target are both touched in one candle, assume the worse
        reason = "stop" if not t.hit1 else ("breakeven" if t.stop == t.entry else "trailing_stop")
        return t.stop, reason, events
    for k, level in ((1, t.t1), (2, t.t2), (3, t.t3)):
        if not getattr(t, f"hit{k}") and (bar["high"] >= level if s == 1 else bar["low"] <= level):
            setattr(t, f"hit{k}", True)
            events.append(f"tp{k}")
            if k == 1 and p.be_after_tp1:
                t.stop = max(t.stop, t.entry) if s == 1 else min(t.stop, t.entry)
    if t.hit1:
        trail = bar["close"] - s * p.trail_mult * bar["atr"]
        t.stop = max(t.stop, trail) if s == 1 else min(t.stop, trail)
    if (s == 1 and bar["dn"]) or (s == -1 and bar["up"]):
        return bar["close"], "trend_flip", events
    return None, None, events


class Pilot:
    """Walks candles one by one, exactly like the Pine script does on a chart."""

    def __init__(self, p: Params):
        self.p = p
        self.pb_dir = 0
        self.pb_ext = np.nan
        self.trade: Trade | None = None
        self.closed: list[Trade] = []
        self.last_signal: Trade | None = None   # entry created on the most recent candle, if any
        self.last_exit: Trade | None = None     # trade closed on the most recent candle, if any

    def step(self, bar: dict, prev: dict) -> None:
        p = self.p
        self.last_signal = None
        self.last_exit = None

        # 1. pullback tracker
        if self.pb_dir == 1 and not bar["up"]:
            self.pb_dir = 0
        if self.pb_dir == -1 and not bar["dn"]:
            self.pb_dir = 0
        if self.pb_dir == 0 and bar["up"] and bar["low"] <= bar["emaF"]:
            self.pb_dir, self.pb_ext = 1, bar["low"]
        elif self.pb_dir == 0 and bar["dn"] and bar["high"] >= bar["emaF"]:
            self.pb_dir, self.pb_ext = -1, bar["high"]
        if self.pb_dir == 1:
            self.pb_ext = min(self.pb_ext, bar["low"])
        if self.pb_dir == -1:
            self.pb_ext = max(self.pb_ext, bar["high"])

        # 2. manage open trade
        exited = False
        if self.trade is not None:
            px, reason, _ = manage(self.trade, bar, p)
            if px is not None:
                self.trade.exit, self.trade.exit_ts, self.trade.reason = px, int(bar["ts"]), reason
                self.closed.append(self.trade)
                self.last_exit = self.trade
                self.trade = None
                exited = True

        # 3. resumption candle: the pullback is over whether or not we trade it.
        #    (Without this the pullback low goes stale while a trade is open, and every later setup
        #     is wrongly skipped as "stop too wide".)
        c, o = bar["close"], bar["open"]
        long_resume = self.pb_dir == 1 and bar["up"] and c > bar["emaF"] and c > o and c > prev["high"]
        short_resume = self.pb_dir == -1 and bar["dn"] and c < bar["emaF"] and c < o and c < prev["low"]
        pb_ext = self.pb_ext
        if long_resume or short_resume:
            self.pb_dir = 0

        # 4. new entry
        if exited or self.trade is not None:
            return
        long_trig = long_resume and bar["strong"]
        short_trig = short_resume and bar["strong"] and p.allow_short
        if not (long_trig or short_trig):
            return
        d = 1 if long_trig else -1
        sl0 = pb_ext - d * p.sl_pad * bar["atr"]
        r0 = abs(c - sl0)
        if not (0 < r0 <= p.max_risk_atr * bar["atr"]):
            return
        self.trade = Trade(side=d, entry=c, stop=sl0, risk=r0,
                           t1=c + d * p.tp1_r * r0, t2=c + d * p.tp2_r * r0, t3=c + d * p.tp3_r * r0,
                           entry_ts=int(bar["ts"]))
        self.last_signal = self.trade


def run(prepared: pd.DataFrame, p: Params, warmup: int | None = None) -> Pilot:
    """Replay every candle through a fresh Pilot. Skips the warm-up where the slow EMA is not meaningful yet."""
    pilot = Pilot(p)
    start = max(1, p.slow if warmup is None else warmup)
    rows = prepared.to_dict("records")
    for i in range(start, len(rows)):
        pilot.step(rows[i], rows[i - 1])
    return pilot
