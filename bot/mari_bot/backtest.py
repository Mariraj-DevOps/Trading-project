"""Backtest the Pilot rules on real exchange history (or a CSV) before risking money.

    python -m mari_bot.backtest --symbol BTC/USDT --timeframes 15m 1h 4h --days 365
    python -m mari_bot.backtest --csv my_btc_1h.csv --timeframes 1h
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from . import data
from .strategy import HTF_FOR, Params, htf_bias, prepare, run


def stats(trades, risk_pct: float, fee_pct: float) -> dict:
    """R after fees; equity curve compounding `risk_pct` of the account per trade."""
    if not trades:
        return {"trades": 0}
    rs = []
    for t in trades:
        fee_r = 2 * (fee_pct / 100) * t.entry / t.risk     # entry + exit fee, measured in R
        rs.append(t.r - fee_r)
    rs = np.array(rs)
    equity = np.cumprod(1 + rs * risk_pct / 100)
    peak = np.maximum.accumulate(equity)
    wins, losses = rs[rs > 0], rs[rs <= 0]
    return {
        "trades": len(rs),
        "longs": sum(t.side == 1 for t in trades),
        "shorts": sum(t.side == -1 for t in trades),
        "win_rate_pct": round(100 * len(wins) / len(rs), 1),
        "avg_R": round(rs.mean(), 2),
        "total_R": round(rs.sum(), 1),
        "profit_factor": round(wins.sum() / abs(losses.sum()), 2) if losses.sum() != 0 else None,
        "worst_losing_streak": _streak(rs),
        "max_drawdown_pct": round(100 * (1 - (equity / peak).min()), 1),
        "account_change_pct": round(100 * (equity[-1] - 1), 1),
    }


def _streak(rs) -> int:
    best = cur = 0
    for r in rs:
        cur = cur + 1 if r <= 0 else 0
        best = max(best, cur)
    return best


def backtest_frames(ltf, tf, htf, p: Params, risk_pct=1.0, fee_pct=0.05):
    prepared = prepare(ltf, p, htf_bias(ltf, tf, htf, HTF_FOR[tf], p.htf_ema))
    pilot = run(prepared, p)
    return stats(pilot.closed, risk_pct, fee_pct), pilot


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest the Mari Pilot rules")
    ap.add_argument("--exchange", default="binance")
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--timeframes", nargs="+", default=["15m", "1h", "4h"])
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--csv", help="use a CSV (ts,open,high,low,close) instead of downloading")
    ap.add_argument("--risk-pct", type=float, default=1.0)
    ap.add_argument("--fee-pct", type=float, default=0.05, help="fee per side in percent")
    ap.add_argument("--no-short", action="store_true", help="longs only (spot accounts)")
    ap.add_argument("--config", help="read strategy settings from a config.json")
    a = ap.parse_args()

    strat = {}
    if a.config:
        with open(a.config) as f:
            strat = json.load(f).get("strategy", {})
    p = Params.from_dict(strat)
    if a.no_short:
        p.allow_short = False

    ex = None
    if not a.csv:
        import ccxt
        ex = getattr(ccxt, a.exchange)({"enableRateLimit": True})

    for tf in a.timeframes:
        htf_tf = HTF_FOR[tf]
        if a.csv:
            raw = data.load_csv(a.csv)
            ltf = data.resample(raw, tf)        # the CSV can be any smaller timeframe (e.g. 15m)
            htf = data.resample(raw, htf_tf)
        else:
            print(f"downloading {a.symbol} {tf} + {htf_tf} ...")
            ltf = data.fetch_history(ex, a.symbol, tf, a.days)
            htf = data.fetch_history(ex, a.symbol, htf_tf, a.days + 120)
        result, _ = backtest_frames(ltf, tf, htf, p, a.risk_pct, a.fee_pct)
        print(f"\n== {a.symbol} {tf} (trend filter {htf_tf}) ==")
        for k, v in result.items():
            print(f"  {k:22s} {v}")


if __name__ == "__main__":
    main()
