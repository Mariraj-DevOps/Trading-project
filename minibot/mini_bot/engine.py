"""Shared pipeline: candles -> indicators -> expert votes -> labels -> model -> decisions -> simulated trades."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .brain import Decision, Settings, cost_r, decide
from .indicators import WARMUP, features
from .model import Predictor, add_votes, auc_or_nan, labels, walk_forward


def build(ltf: pd.DataFrame, tf: str, htf: pd.DataFrame | None = None, fng: pd.DataFrame | None = None) -> pd.DataFrame:
    return add_votes(features(ltf, tf, htf, fng))


def train(f: pd.DataFrame, s: Settings) -> Predictor:
    return Predictor(s.barrier).fit(f, labels(f, s.barrier))


def train_with_skill(f: pd.DataFrame, s: Settings, window: int = 2000) -> tuple[Predictor, float, float]:
    """Train on all known history, and measure honest skill: walk-forward predictions over the most recent
    `window` candles whose outcome is known."""
    y = labels(f, s.barrier)
    oos = walk_forward(f, y, s.barrier, step=1000)
    known = y["y_long"].notna().to_numpy()
    idx = np.flatnonzero(known)[-window:]
    sl = auc_or_nan(oos["p_long"].to_numpy()[idx], y["y_long"].to_numpy()[idx])
    ss = auc_or_nan(oos["p_short"].to_numpy()[idx], y["y_short"].to_numpy()[idx])
    return Predictor(s.barrier).fit(f, y), sl, ss


def decisions(f: pd.DataFrame, probs: pd.DataFrame, s: Settings, skill: pd.DataFrame | None = None) -> list[Decision | None]:
    out: list[Decision | None] = []
    for i in range(len(f)):
        pl, ps = probs["p_long"].iat[i], probs["p_short"].iat[i]
        if i < WARMUP or not np.isfinite(pl):
            out.append(None)
            continue
        sl = ss = None
        if skill is not None:
            sl, ss = skill["long"].iat[i], skill["short"].iat[i]
        out.append(decide(f.iloc[i], pl, ps, s, None, sl, ss))
    return out


def simulate(f: pd.DataFrame, sides: np.ndarray, s: Settings) -> list[dict]:
    """One trade at a time. Entry at the signal candle's close; stop checked before target inside a candle;
    exit at market after `horizon` candles. Costs (fees + slippage) are subtracted from every trade."""
    c, h, l, atr, ts = (f[k].to_numpy() for k in ("close", "high", "low", "atr", "ts"))
    trades, i, n = [], 0, len(f)
    while i < n - 1:
        side = int(sides[i])
        if side == 0 or not np.isfinite(atr[i]):
            i += 1
            continue
        entry, risk = c[i], s.sl_atr * atr[i]
        stop, target = entry - side * risk, entry + side * s.rr * risk
        exit_px, why, j = None, "time", i
        for j in range(i + 1, min(i + s.horizon, n - 1) + 1):
            if (side == 1 and l[j] <= stop) or (side == -1 and h[j] >= stop):
                exit_px, why = stop, "stop"
                break
            if (side == 1 and h[j] >= target) or (side == -1 and l[j] <= target):
                exit_px, why = target, "target"
                break
        if exit_px is None:
            exit_px = c[j]
        r = (exit_px - entry) * side / risk - cost_r(entry, risk, s)
        trades.append({"entry_ts": int(ts[i]), "exit_ts": int(ts[j]), "side": side, "entry": entry, "exit": exit_px,
                       "R": r, "reason": why})
        i = j + 1
    return trades


def stats(trades: list[dict], risk_pct: float = 1.0) -> dict:
    if not trades:
        return {"trades": 0}
    rs = np.array([t["R"] for t in trades])
    equity = np.cumprod(1 + rs * risk_pct / 100)
    peak = np.maximum.accumulate(equity)
    wins, losses = rs[rs > 0], rs[rs <= 0]
    streak = cur = 0
    for r in rs:
        cur = cur + 1 if r <= 0 else 0
        streak = max(streak, cur)
    return {
        "trades": len(rs),
        "buys/sells": f"{sum(t['side'] == 1 for t in trades)}/{sum(t['side'] == -1 for t in trades)}",
        "win_rate_pct": round(100 * len(wins) / len(rs), 1),
        "avg_R": round(float(rs.mean()), 3),
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 2) if losses.sum() != 0 else None,
        "worst_losing_streak": streak,
        "max_drawdown_pct": round(float(100 * (1 - (equity / peak).min())), 1),
        "account_change_pct": round(float(100 * (equity[-1] - 1)), 1),
    }
