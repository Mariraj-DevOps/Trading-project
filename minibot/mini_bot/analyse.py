"""Today's analysis and prediction for your coins — no trading, just the full picture.

    python -m mini_bot.analyse --symbols BTC/USDT ETH/USDT --timeframes 15m 1h 4h
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np

from . import data
from .backtest import DEFAULT_DAYS
from .brain import Decision, Settings, decide
from .engine import build, train_with_skill
from .indicators import HTF_FOR
from .news import Mood, fear_greed_history, fetch_headlines, mood_for

warnings.filterwarnings("ignore")


def analyse_one(ex, symbol: str, tf: str, s: Settings, fng, headlines, days: int | None = None) -> tuple[Decision, dict, Mood]:
    days = days or DEFAULT_DAYS[tf]
    ltf = data.fetch_history(ex, symbol, tf, days)
    htf = data.fetch_history(ex, symbol, HTF_FOR[tf], days + 200)
    f = build(ltf, tf, htf, fng)
    pred, sk_l, sk_s = train_with_skill(f, s)                   # honest skill + final model on all history
    pl, ps = pred.predict(f.iloc[[-1]])
    mood = mood_for(symbol, headlines)
    skill = {"buy": sk_l, "sell": sk_s}
    return decide(f.iloc[-1], float(pl[0]), float(ps[0]), s, mood, sk_l, sk_s), skill, mood


def report(symbol: str, tf: str, d: Decision, skill: dict, mood: Mood, fg: float | None) -> str:
    lines = [f"\n━━━━ {symbol} · {tf} ━━━━  price {d.price:.6g}"]
    lines.append(f"  Market regime   : {d.regime}")
    lines.append("  Expert votes    : " + "  ".join(f"{k} {v:+.2f}" for k, v in d.votes.items()))
    lines.append(f"  Combined vote   : {d.vote:+.2f}   (-1 strong sell … +1 strong buy)")
    lines.append(f"  Model forecast  : BUY wins {100 * d.p_long:.0f}%  ·  SELL wins {100 * d.p_short:.0f}%")
    lines.append(f"  Expected value  : BUY {d.ev_long:+.2f}R  ·  SELL {d.ev_short:+.2f}R   (after fees)")
    for side in ("buy", "sell"):
        a = skill[side]
        verdict = "not measured" if not np.isfinite(a) else "PROVEN" if a >= Settings().min_skill else "not proven"
        lines.append(f"  Model skill {side:4s}: AUC {a:.2f}  (0.50 = coin flip) → {verdict}")
    lines.append(f"  News mood (24h) : {mood.label} ({mood.score:+.2f}) from {mood.relevant} headlines"
                 + ("  ⚠ major-risk event" if mood.event_risk else ""))
    for sc, title in mood.top[:3]:
        lines.append(f"      {'+' if sc > 0 else '-' if sc < 0 else '·'} {title[:100]}")
    if fg is not None:
        lines.append(f"  Fear & Greed    : {fg:.0f}/100")
    if d.action == "WAIT":
        lines.append("  ▶ DECISION      : WAIT")
        for r in d.reasons:
            lines.append(f"      · {r}")
    else:
        lines.append(f"  ▶ DECISION      : {d.action} at {d.price:.6g}")
        lines.append(f"      stop {d.stop:.6g}  ·  target {d.target:.6g}  ·  exit anyway after {Settings().horizon} candles")
        lines.append(f"      why: {d.reasons[0]}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Mini Bot analysis & prediction")
    ap.add_argument("--exchange", default="binance")
    ap.add_argument("--symbols", nargs="+", default=["BTC/USDT"])
    ap.add_argument("--timeframes", nargs="+", default=["15m", "1h", "4h"])
    ap.add_argument("--config", help="read 'settings' from a config.json")
    a = ap.parse_args()

    import ccxt
    s = Settings()
    if a.config:
        with open(a.config) as fh:
            s = Settings.from_dict(json.load(fh).get("settings", {}))
    ex = getattr(ccxt, a.exchange)({"enableRateLimit": True})
    fng = fear_greed_history()
    fg_now = float(fng["value"].iat[-1]) if len(fng) else None
    headlines = fetch_headlines()
    for sym in a.symbols:
        for tf in a.timeframes:
            print(f"analysing {sym} {tf} ...", flush=True)
            d, skill, mood = analyse_one(ex, sym, tf, s, fng, headlines)
            print(report(sym, tf, d, skill, mood, fg_now))
    print("\nNot financial advice. Probabilities come from past data and can be wrong.")


if __name__ == "__main__":
    main()
