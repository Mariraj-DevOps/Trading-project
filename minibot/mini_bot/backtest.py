"""Honest walk-forward backtest: the model is only ever asked about candles it was NOT trained on.

    python -m mini_bot.backtest --symbol BTC/USDT --timeframes 15m 1h 4h

Prints, per timeframe, Mini Bot against two simple baselines so you can see whether the extra intelligence helps:
  * "experts only" — trade whenever the expert vote is strong, no model
  * "buy & hold"   — just hold the coin
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import data
from .brain import Settings
from .engine import build, decisions, simulate, stats
from .indicators import HTF_FOR, WARMUP
from .model import labels, quality, rolling_skill, walk_forward
from .news import fear_greed_history

DEFAULT_DAYS = {"15m": 180, "30m": 365, "1h": 730, "2h": 1100, "4h": 1800}


def run_backtest(ltf, tf, htf, fng, s: Settings, risk_pct: float = 1.0, step: int = 250) -> dict:
    f = build(ltf, tf, htf, fng)
    y = labels(f, s.barrier)
    probs = walk_forward(f, y, s.barrier, step=step)
    tested = probs["p_long"].notna()
    if tested.sum() == 0:
        return {"error": f"not enough history: {len(f)} candles, need more than {WARMUP + 1500}"}

    skill = pd.DataFrame({"long": rolling_skill(probs["p_long"], y["y_long"], s.horizon),
                          "short": rolling_skill(probs["p_short"], y["y_short"], s.horizon)}, index=f.index)
    sides = np.array([d.side if d else 0 for d in decisions(f, probs, s, skill)])
    mini = simulate(f, sides, s)

    vote_sides = np.where(tested & (f["vote"] >= 0.35), 1, np.where(tested & (f["vote"] <= -0.35) & s.allow_short, -1, 0))
    experts_only = simulate(f, vote_sides, s)

    first = int(np.argmax(tested.to_numpy()))
    hold = 100 * (f["close"].iat[-1] / f["close"].iat[first] - 1)
    be = 1 / (1 + s.rr)   # hit rate needed to break even before costs
    return {
        "tested_from": str(data.ts_to_date(f["ts"].iat[first])),
        "candles_tested": int(tested.sum()),
        "model_buy_quality": quality(probs["p_long"], y["y_long"], be + 0.1),
        "model_sell_quality": quality(probs["p_short"], y["y_short"], be + 0.1),
        "mini_bot": stats(mini, risk_pct),
        "experts_only": stats(experts_only, risk_pct),
        "buy_and_hold_pct": round(float(hold), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Walk-forward backtest of Mini Bot")
    ap.add_argument("--exchange", default="binance")
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--timeframes", nargs="+", default=["15m", "1h", "4h"])
    ap.add_argument("--days", type=int, help="history to test (default depends on timeframe)")
    ap.add_argument("--csv", help="use a CSV (ts,open,high,low,close,volume) instead of downloading")
    ap.add_argument("--risk-pct", type=float, default=1.0)
    ap.add_argument("--no-short", action="store_true")
    ap.add_argument("--no-fear-greed", action="store_true")
    ap.add_argument("--config", help="read 'settings' from a config.json")
    a = ap.parse_args()

    cfg = {}
    if a.config:
        with open(a.config) as fh:
            cfg = json.load(fh).get("settings", {})
    s = Settings.from_dict(cfg)
    if a.no_short:
        s.allow_short = False
    fng = None if a.no_fear_greed else fear_greed_history()

    ex = None
    if not a.csv:
        import ccxt
        ex = getattr(ccxt, a.exchange)({"enableRateLimit": True})

    for tf in a.timeframes:
        htf_tf = HTF_FOR[tf]
        days = a.days or DEFAULT_DAYS[tf]
        if a.csv:
            raw = data.load_csv(a.csv)
            ltf, htf = data.resample(raw, tf), data.resample(raw, htf_tf)
        else:
            print(f"downloading {a.symbol} {tf} ({days} days) + {htf_tf} ...")
            ltf = data.fetch_history(ex, a.symbol, tf, days)
            htf = data.fetch_history(ex, a.symbol, htf_tf, days + 200)
        print(f"training and testing {tf} walk-forward, this can take a minute ...")
        res = run_backtest(ltf, tf, htf, fng, s, a.risk_pct)
        print(f"\n===== {a.symbol} {tf} =====")
        for k, v in res.items():
            print(f"  {k:20s} {v}")
    print("\nHow to read it: model 'auc' above ~0.55 means real skill (0.50 = coin flip). Mini Bot should beat "
          "'experts_only' and have a profit factor above ~1.3 before you trust a timeframe.")


if __name__ == "__main__":
    main()
