"""Brings everything together into one decision: BUY, SELL or WAIT — with entry, stop, target and the reasons.

A trade is taken only when ALL of these agree:
  1. the model's probability makes the trade worth it after fees (positive expected value, at least `min_ev` R)
  2. the experts' combined vote points the same way (at least `min_vote`)
  3. the market is not in a "wild" volatility spike (unless allowed)
  4. the model has PROVEN skill on this coin + timeframe recently (out-of-sample AUC ≥ min_skill)
  5. fees + slippage are small next to the stop distance (at most `max_cost_r` of it)
  6. live only: the news mood is not strongly against it and there is no major-risk event in the headlines
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np
import pandas as pd

from .experts import EXPERTS
from .model import Barrier
from .news import Mood


@dataclass
class Settings:
    sl_atr: float = 1.5
    rr: float = 2.0
    horizon: int = 24
    min_ev: float = 0.15           # minimum expected profit per trade, in R, after costs
    min_vote: float = 0.15
    allow_wild: bool = False
    min_skill: float = 0.55        # model must have beaten a coin flip (0.50) by this much, out of sample
    news_block: float = -0.35      # news mood at or below this blocks buys (mirror for sells)
    allow_short: bool = True
    fee_pct: float = 0.05          # per side (Binance futures taker 0.05%, spot 0.1%)
    slippage_pct: float = 0.02     # per side
    max_cost_r: float = 0.2        # skip trades where fees + slippage eat more than this share of the stop

    @classmethod
    def from_dict(cls, d: dict | None) -> "Settings":
        d = {k: v for k, v in (d or {}).items() if not k.startswith("_")}     # "_..." keys are comments
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown settings: {sorted(unknown)}")
        return cls(**d)

    @property
    def barrier(self) -> Barrier:
        return Barrier(self.sl_atr, self.rr, self.horizon)


@dataclass
class Decision:
    action: str                    # BUY / SELL / WAIT
    price: float
    stop: float | None = None
    target: float | None = None
    p_long: float = float("nan")
    p_short: float = float("nan")
    ev_long: float = float("nan")
    ev_short: float = float("nan")
    vote: float = 0.0
    regime: str = ""
    votes: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)

    @property
    def side(self) -> int:
        return 1 if self.action == "BUY" else -1 if self.action == "SELL" else 0


def cost_r(price: float, risk: float, s: Settings) -> float:
    """Round-trip fees + slippage, measured in R (units of the stop distance)."""
    return 2 * (s.fee_pct + s.slippage_pct) / 100 * price / risk if risk > 0 else np.inf


def expected_value(p: float, rr: float, cost: float) -> float:
    return p * rr - (1 - p) - cost


def decide(row: pd.Series, p_long: float, p_short: float, s: Settings, mood: Mood | None = None,
           skill_long: float | None = None, skill_short: float | None = None) -> Decision:
    price, atr = float(row["close"]), float(row["atr"])
    risk = s.sl_atr * atr
    cost = cost_r(price, risk, s)
    evl = expected_value(p_long, s.rr, cost) if np.isfinite(p_long) else -np.inf
    evs = expected_value(p_short, s.rr, cost) if np.isfinite(p_short) else -np.inf
    vote, reg = float(row["vote"]), str(row["regime"])
    d = Decision("WAIT", price, p_long=p_long, p_short=p_short, ev_long=evl, ev_short=evs, vote=vote, regime=reg,
                 votes={e: round(float(row[f"vote_{e}"]), 2) for e in EXPERTS})

    side = 1 if evl >= evs else -1
    ev = max(evl, evs)
    if not np.isfinite(ev):
        d.reasons.append("no prediction yet (model needs more history)")
        return d
    if ev < s.min_ev:
        d.reasons.append(f"odds not good enough: best expected value {ev:+.2f}R < {s.min_ev}R")
    if side == -1 and not s.allow_short:
        d.reasons.append("selling (short) is turned off")
    if side * vote < s.min_vote:
        d.reasons.append(f"experts don't agree: vote {vote:+.2f} for a {'buy' if side == 1 else 'sell'}")
    skill = skill_long if side == 1 else skill_short
    if skill is not None and not (np.isfinite(skill) and skill >= s.min_skill):
        shown = f"{skill:.2f}" if skill is not None and np.isfinite(skill) else "not measured yet"
        d.reasons.append(f"model has not proven skill for {'buys' if side == 1 else 'sells'} here (AUC {shown}, need {s.min_skill})")
    if cost > s.max_cost_r:
        d.reasons.append(f"stop too tight for the fees: costs would eat {cost:.2f}R (max {s.max_cost_r}R)")
    if reg == "wild" and not s.allow_wild:
        d.reasons.append("market is in a volatility spike")
    if mood is not None:
        if mood.event_risk:
            d.reasons.append("major-risk news event in the last 24h")
        if side * mood.score <= s.news_block:
            d.reasons.append(f"news mood is against it ({mood.score:+.2f})")
    if d.reasons:
        return d

    d.action = "BUY" if side == 1 else "SELL"
    d.stop = price - side * risk
    d.target = price + side * s.rr * risk
    d.reasons.append(f"{'buy' if side == 1 else 'sell'} wins {100 * (p_long if side == 1 else p_short):.0f}% of the time in similar setups"
                     f" → expected {ev:+.2f}R per trade after costs; experts vote {vote:+.2f} in a {reg} market")
    return d
