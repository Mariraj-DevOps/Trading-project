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
from .market import Market, symbol_for
from .model import labels, quality, rolling_skill, walk_forward, walk_forward_pooled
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


def evaluate(f: pd.DataFrame, y: pd.DataFrame, probs: pd.DataFrame, s: Settings, risk_pct: float = 1.0) -> dict:
    """Score one coin's out-of-sample predictions: model quality, Mini Bot's trades, and the baselines."""
    tested = probs["p_long"].notna()
    if tested.sum() == 0:
        return {"error": "not enough history to test"}
    skill = pd.DataFrame({"long": rolling_skill(probs["p_long"], y["y_long"], s.horizon),
                          "short": rolling_skill(probs["p_short"], y["y_short"], s.horizon)}, index=f.index)
    sides = np.array([d.side if d else 0 for d in decisions(f, probs, s, skill)])
    mini = simulate(f, sides, s)
    vote_sides = np.where(tested & (f["vote"] >= 0.35), 1, np.where(tested & (f["vote"] <= -0.35) & s.allow_short, -1, 0))
    first = int(np.argmax(tested.to_numpy()))
    be = 1 / (1 + s.rr)
    return {
        "tested_from": str(data.ts_to_date(f["ts"].iat[first])),
        "candles_tested": int(tested.sum()),
        "model_buy_quality": quality(probs["p_long"], y["y_long"], be + 0.1),
        "model_sell_quality": quality(probs["p_short"], y["y_short"], be + 0.1),
        "mini_bot": stats(mini, risk_pct),
        "experts_only": stats(simulate(f, vote_sides, s), risk_pct),
        "buy_and_hold_pct": round(float(100 * (f["close"].iat[-1] / f["close"].iat[first] - 1)), 1),
        "_trades": mini,
    }


def run_pooled(frames: dict, s: Settings, targets: list | None = None, risk_pct: float = 1.0, step: int = 250) -> dict:
    """Backtest where ONE model learns from every coin in `frames` (built with engine.build), walk-forward in time,
    and is judged coin by coin. Adds an 'ALL' line: every coin's trades together."""
    targets = targets or list(frames)
    ys = {k: labels(f, s.barrier) for k, f in frames.items()}
    probs = walk_forward_pooled(frames, ys, s.barrier, targets, step=step)
    out, every = {}, []
    for k in targets:
        res = evaluate(frames[k], ys[k], probs[k], s, risk_pct)
        every += res.pop("_trades", [])
        out[k] = res
    every.sort(key=lambda t: t["entry_ts"])
    out["ALL"] = {"mini_bot": stats(every, risk_pct)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Walk-forward backtest of Mini Bot")
    ap.add_argument("--exchange", default="binance")
    ap.add_argument("--market-type", choices=["spot", "future"], help="default: from --config, else spot")
    ap.add_argument("--symbols", "--symbol", nargs="+", default=None, help="coins to judge (default: config symbols)")
    ap.add_argument("--train-coins", nargs="*", help="extra coins the model learns from (default: config train_coins)")
    ap.add_argument("--timeframes", nargs="+", default=["15m", "1h", "4h"])
    ap.add_argument("--days", type=int, help="history to test (default depends on timeframe)")
    ap.add_argument("--csv", help="test one CSV (ts,open,high,low,close,volume) instead of downloading")
    ap.add_argument("--risk-pct", type=float, default=1.0)
    ap.add_argument("--step", type=int, default=250, help="retrain the model every this many candles")
    ap.add_argument("--no-short", action="store_true")
    ap.add_argument("--no-fear-greed", action="store_true")
    ap.add_argument("--intel", dest="intel", action="store_true", default=None,
                    help="add futures intel (funding, premium, open interest, taker flow) + BTC as leader")
    ap.add_argument("--no-intel", dest="intel", action="store_false")
    ap.add_argument("--config", help="read symbols, train_coins, market_type and 'settings' from a config.json")
    a = ap.parse_args()

    cfg = {}
    if a.config:
        with open(a.config) as fh:
            cfg = json.load(fh)
    s = Settings.from_dict(cfg.get("settings", {}))
    if a.no_short:
        s.allow_short = False
    fng = None if a.no_fear_greed else fear_greed_history()
    market_type = a.market_type or cfg.get("market_type", "spot")
    quote = cfg.get("quote", "USDT")
    symbols = a.symbols or cfg.get("symbols") or ["BTC/USDT"]
    symbols = [symbol_for(x, quote, market_type) for x in symbols]
    extra = a.train_coins if a.train_coins is not None else cfg.get("train_coins", [])
    pool = list(dict.fromkeys(symbols + [symbol_for(x, quote, market_type) for x in extra]))

    for tf in a.timeframes:
        days = a.days or DEFAULT_DAYS[tf]
        if a.csv:
            raw = data.load_csv(a.csv)
            frames = {"csv": build(data.resample(raw, tf), tf, data.resample(raw, HTF_FOR[tf]), fng)}
            targets = ["csv"]
        else:
            import ccxt
            ex = getattr(ccxt, a.exchange)({"enableRateLimit": True,
                                            "options": {"defaultType": "future" if market_type == "future" else "spot"}})
            use_intel = a.intel if a.intel is not None else cfg.get("use_futures_intel", False)
            mk = Market(ex, a.exchange, market_type, quote, use_intel=use_intel)
            print(f"loading {tf} history for {len(pool)} coins ({days} days) — first run downloads, later runs use ./cache ...")
            frames = mk.history_frames(pool, tf, days, fng)
            targets = [x for x in symbols if x in frames]
        print(f"training and testing {tf} walk-forward on {len(frames)} coins, this can take several minutes ...")
        res = run_pooled(frames, s, targets, a.risk_pct, a.step)
        for k, v in res.items():
            print(f"\n===== {k} {tf} =====")
            for kk, vv in v.items():
                print(f"  {kk:20s} {vv}")
    print("\nHow to read it: model 'auc' above ~0.55 means real skill (0.50 = coin flip). Mini Bot should beat "
          "'experts_only' and have a profit factor above ~1.3 before you trust a timeframe.")


if __name__ == "__main__":
    main()
