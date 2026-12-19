"""Today's analysis and prediction for your coins — no trading, just the full picture.

    python -m mini_bot.analyse --symbols BTC/USDT ETH/USDT --timeframes 15m 1h 4h
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np

from .backtest import DEFAULT_DAYS
from .brain import Decision, Settings, decide
from .engine import train_pooled
from .market import Market, symbol_for
from .news import Mood, fear_greed_history, fetch_headlines, mood_for

warnings.filterwarnings("ignore")


def analyse_tf(mk: Market, symbols: list, pool: list, tf: str, s: Settings, fng, headlines,
               days: int | None = None) -> list:
    """Train one model on every coin in `pool` for this timeframe, then judge each of `symbols` right now."""
    days = days or DEFAULT_DAYS[tf]
    frames = mk.history_frames(pool, tf, days, fng)
    targets = [x for x in symbols if x in frames]
    if not targets:
        return []
    pred, skill = train_pooled(frames, s, targets)
    out = []
    for sym in targets:
        f = mk.live_frame(sym, tf, fng)
        pl, ps = pred.predict(f.iloc[[-1]])
        sk_l, sk_s = skill[sym]
        mood = mood_for(sym, headlines)
        out.append((sym, decide(f.iloc[-1], float(pl[0]), float(ps[0]), s, mood, sk_l, sk_s),
                    {"buy": sk_l, "sell": sk_s}, mood, f.iloc[-1]))
    return out


def _fmt(row, col, fmt, unit=""):
    v = row.get(col) if row is not None else None
    return "n/a" if v is None or not np.isfinite(v) else format(v, fmt) + unit


def report(symbol: str, tf: str, d: Decision, skill: dict, mood: Mood, fg: float | None, row=None) -> str:
    lines = [f"\n━━━━ {symbol} · {tf} ━━━━  price {d.price:.6g}"]
    lines.append(f"  Market regime   : {d.regime}")
    lines.append(f"  Futures intel   : funding {_fmt(row, 'fund', '+.2f', ' bps')} · premium {_fmt(row, 'prem', '+.1f', ' bps')}"
                 f" · open interest 24 candles {_fmt(row, 'oi_chg_24', '+.1f', '%')} · taker buy/sell {_fmt(row, 'taker_imb', '+.2f')}")
    lines.append(f"  BTC (leader)    : last 24 candles {_fmt(row, 'btc_ret_24', '+.1f', ' ATR')} · this coin vs BTC {_fmt(row, 'rel_strength_24', '+.1f', ' ATR')}")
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
    ap.add_argument("--exchange", default=None)
    ap.add_argument("--market-type", choices=["spot", "future"])
    ap.add_argument("--symbols", nargs="+", default=None)
    ap.add_argument("--train-coins", nargs="*")
    ap.add_argument("--timeframes", nargs="+", default=["15m", "1h", "4h"])
    ap.add_argument("--config", help="read exchange, symbols, train_coins, market_type and 'settings' from config.json")
    a = ap.parse_args()

    import ccxt
    cfg = {}
    if a.config:
        with open(a.config) as fh:
            cfg = json.load(fh)
    s = Settings.from_dict(cfg.get("settings", {}))
    exchange = a.exchange or cfg.get("exchange", "binance")
    market_type = a.market_type or cfg.get("market_type", "spot")
    quote = cfg.get("quote", "USDT")
    symbols = [symbol_for(x, quote, market_type) for x in (a.symbols or cfg.get("symbols") or ["BTC/USDT"])]
    extra = a.train_coins if a.train_coins is not None else cfg.get("train_coins", [])
    pool = list(dict.fromkeys(symbols + [symbol_for(x, quote, market_type) for x in extra]))
    ex = getattr(ccxt, exchange)({"enableRateLimit": True,
                                  "options": {"defaultType": "future" if market_type == "future" else "spot"}})
    mk = Market(ex, exchange, market_type, quote, cfg.get("use_futures_intel", False), cfg.get("use_archive", True))
    fng = fear_greed_history()
    fg_now = float(fng["value"].iat[-1]) if len(fng) else None
    headlines = fetch_headlines()
    for tf in a.timeframes:
        print(f"analysing {tf}: learning from {len(pool)} coins ...", flush=True)
        for sym, d, skill, mood, row in analyse_tf(mk, symbols, pool, tf, s, fng, headlines):
            print(report(sym, tf, d, skill, mood, fg_now, row))
    print("\nNot financial advice. Probabilities come from past data and can be wrong.")


if __name__ == "__main__":
    main()
