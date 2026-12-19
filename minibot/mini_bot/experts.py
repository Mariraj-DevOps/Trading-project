"""Six independent strategies ("experts"). Each one votes from -1 (strong sell) to +1 (strong buy) on every candle.
A regime detector decides how much each expert's vote counts in the current market.

  trend      — rides an established trend (EMA stack, slope, ADX, higher timeframe)
  breakout   — buys a break of the 20-candle range after a volatility squeeze, with volume behind it
  reversion  — fades stretched moves, but only in a sideways market and never against the higher timeframe
  momentum   — MACD and multi-horizon returns accelerating in one direction
  structure  — higher highs + higher lows (or the opposite)
  flow       — volume flowing in (OBV) and candles closing strong
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EXPERTS = ["trend", "breakout", "reversion", "momentum", "structure", "flow"]

# How much each expert counts in each market regime.
WEIGHTS = {
    "trending": {"trend": 0.30, "breakout": 0.15, "reversion": 0.00, "momentum": 0.25, "structure": 0.20, "flow": 0.10},
    "ranging":  {"trend": 0.05, "breakout": 0.20, "reversion": 0.40, "momentum": 0.10, "structure": 0.10, "flow": 0.15},
    "mixed":    {"trend": 0.20, "breakout": 0.15, "reversion": 0.15, "momentum": 0.20, "structure": 0.15, "flow": 0.15},
    "wild":     {"trend": 0.25, "breakout": 0.00, "reversion": 0.00, "momentum": 0.25, "structure": 0.25, "flow": 0.25},
}


def _clip(s) -> pd.Series:
    return pd.Series(np.clip(s, -1, 1))


def regime(f: pd.DataFrame) -> pd.Series:
    """trending (ADX ≥ 25), ranging (ADX < 18), wild (top 7% volatility), otherwise mixed."""
    r = np.where(f["adx"] >= 25, "trending", np.where(f["adx"] < 18, "ranging", "mixed"))
    r = np.where(f["atr_rank"] >= 0.93, "wild", r)
    return pd.Series(r, index=f.index)


def votes(f: pd.DataFrame) -> pd.DataFrame:
    v = pd.DataFrame(index=f.index)
    adx_strength = np.clip(f["adx"] / 30, 0, 1)

    v["trend"] = _clip((f["ema_stack"] / 2 * 0.4 + np.tanh(f["slope_ema50"]) * 0.3 + f["htf_trend"] / 2 * 0.3) * (0.4 + 0.6 * adx_strength))

    squeeze_release = (f["bb_squeeze"].shift(3) < 0.25).astype(float)
    vol_ok = 0.5 + 0.5 * (f["vol_z"] > 0.5)
    v["breakout"] = _clip((f["break_up"] - f["break_dn"]) * vol_ok * (0.6 + 0.4 * squeeze_release))

    sideways = (f["adx"] < 20).astype(float)
    stretched = np.where(f["rsi"] < 30, (30 - f["rsi"]) / 15, np.where(f["rsi"] > 70, -(f["rsi"] - 70) / 15, 0.0))
    band = np.where(f["bb_pctb"] < 0, 0.5, np.where(f["bb_pctb"] > 1, -0.5, 0.0))
    against_htf = np.sign(stretched + band) * np.sign(f["htf_trend"]) < 0
    v["reversion"] = _clip((stretched + band) * sideways * np.where(against_htf, 0.0, 1.0))

    v["momentum"] = _clip(np.tanh(f["macd_hist"] * 2) * 0.5 + np.tanh((f["ret_6"] + f["ret_24"] / 2) / 4) * 0.5)

    v["structure"] = _clip(f["structure"] / 2)

    v["flow"] = _clip(np.tanh(f["obv_slope"].fillna(0) * 2) * 0.6 + f["body"].fillna(0) * 0.4)

    return v.fillna(0.0)


def ensemble(f: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Returns (combined vote -1..+1, regime name, individual votes)."""
    v = votes(f)
    reg = regime(f)
    w = pd.DataFrame([WEIGHTS[r] for r in reg], index=f.index)[EXPERTS]
    combined = (v[EXPERTS] * w).sum(axis=1) / w.sum(axis=1)
    return combined, reg, v
