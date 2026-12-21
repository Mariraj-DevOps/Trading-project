"""Trade Copilot — the engine. A master trader's judgement, written down and tested.

For every market and timeframe it answers three questions, using only rules whose past results are measured:

  1. Is there a setup right now?   trend ride · breakout · pullback (long, and short where allowed)
  2. Has that setup paid, here?    every past occurrence simulated: next-bar entry, stop, target or trail, costs
  3. May you take it?              PERMISSION: TRADE / WAIT / AVOID, with the reasons, the stop, the target and the size

Then, for trades you hold: HOLD / TIGHTEN / TAKE PART / EXIT — and when to leave it alone.
And for you: a daily loss limit, a cap on trades, a pause after losses in a row, and a coach that reads your journal.

    python -m mini_bot.copilot research --config copilot.json      # how each setup did, and whether permission helped
The browser app: python -m mini_bot.copilot_app --config copilot.json --open
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .indicators import ema, rma, true_range
from .trend import GROUP_COSTS

log = logging.getLogger("mini.copilot")

TF_MS = {"5m": 300_000, "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
LOOKBACKS = (20, 60, 120, 250)


# ------------------------------------------------------------------------------------------------ setups
@dataclass(frozen=True)
class Setup:
    key: str
    name: str
    stop_atr: float
    target_atr: float | None     # None: no fixed target, the stop trails instead
    max_bars: int
    trail_atr: float | None = None
    idea: str = ""


SETUPS = {
    "ride": Setup("ride", "Trend ride", 3.0, None, 300, 3.0,
                  "A new trend has formed. Ride it with a stop that only follows the price."),
    "breakout": Setup("breakout", "Breakout", 2.0, 4.0, 40, None,
                      "The price closed above its 20-bar high while the trend is up."),
    "pullback": Setup("pullback", "Pullback", 2.0, 2.5, 10, None,
                      "A short dip inside a strong trend. Buy the dip, exit on the bounce."),
}


def rsi(c: pd.Series, n: int = 3) -> pd.Series:
    d = c.diff()
    up, dn = rma(d.clip(lower=0), n), rma((-d).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Everything the setups and the board need. Row i uses bars ≤ i only."""
    x = df[["ts", "open", "high", "low", "close"]].reset_index(drop=True).copy()
    c = x["close"]
    r = np.log(c).diff()
    sig = r.rolling(60, min_periods=20).std()
    parts = [np.clip(np.log(c / c.shift(L)) / (sig * np.sqrt(L)), -2, 2) / 2 for L in LOOKBACKS]
    x["score"] = pd.concat(parts, axis=1).mean(axis=1, skipna=False)
    x["ema20"] = ema(c, 20)
    x["ema100"] = ema(c, 100)
    x["atr"] = rma(true_range(x), 20)
    x["rsi3"] = rsi(c, 3)
    x["hh20"] = c.rolling(20).max().shift(1)
    x["ll20"] = c.rolling(20).min().shift(1)
    x["vol_rank"] = (x["atr"] / c).rolling(250, min_periods=60).rank(pct=True)
    up = (x["score"] >= 0.3) & (c > x["ema100"])
    dn = (x["score"] <= -0.3) & (c < x["ema100"])
    x["trend"] = np.where(up, 1, np.where(dn, -1, 0))
    prev = x["trend"].shift(1).fillna(0)
    x["ride"] = np.where(up & (prev != 1), 1, np.where(dn & (prev != -1), -1, 0))
    x["breakout"] = np.where(up & (c > x["hh20"]) & (c.shift(1) <= x["hh20"].shift(1)), 1,
                             np.where(dn & (c < x["ll20"]) & (c.shift(1) >= x["ll20"].shift(1)), -1, 0))
    x["pullback"] = np.where(up & (x["rsi3"] < 20), 1, np.where(dn & (x["rsi3"] > 80), -1, 0))
    return x


# ------------------------------------------------------------------------------------------------ outcomes
def simulate(x: pd.DataFrame, setup: Setup, side: int, i: int, cost_pct: float, swap_pct_year: float, tf: str) -> dict | None:
    """The trade a signal on bar i would have made: enter at bar i+1's open, then stop / target / trail / time.
    Stops are checked before targets inside a bar (the cautious assumption)."""
    n = len(x)
    if i + 1 >= n:
        return None
    o, h, l, c = (x[k].values for k in ("open", "high", "low", "close"))
    atr, score = x["atr"].values, x["score"].values
    entry = o[i + 1]
    risk = setup.stop_atr * atr[i]
    if not (risk > 0 and entry > 0):
        return None
    stop = entry - side * risk
    target = entry + side * setup.target_atr * atr[i] if setup.target_atr else None
    best = entry
    exit_px, why, j = None, "time", i + 1
    for j in range(i + 1, min(n, i + 1 + setup.max_bars)):
        if (side == 1 and l[j] <= stop) or (side == -1 and h[j] >= stop):
            exit_px = min(o[j], stop) if side == 1 else max(o[j], stop)
            why = "stop"
            break
        if target is not None and ((side == 1 and h[j] >= target) or (side == -1 and l[j] <= target)):
            exit_px = max(o[j], target) if side == 1 else min(o[j], target)
            why = "target"
            break
        if setup.trail_atr:
            best = max(best, c[j]) if side == 1 else min(best, c[j])
            stop = max(stop, best - setup.trail_atr * atr[j]) if side == 1 else min(stop, best + setup.trail_atr * atr[j])
            if side * score[j] < 0:
                exit_px, why = c[j], "trend_faded"
                break
    else:
        if j + 1 >= n and j < i + setup.max_bars:          # ran out of data: still open
            return None
    if exit_px is None:
        exit_px = c[j]
    held = j - i
    days = held * TF_MS[tf] / 86_400_000
    cost = 2 * cost_pct / 100 * entry + swap_pct_year / 100 / 365 * days * entry
    return {"ts": int(x["ts"].iat[i]), "exit_ts": int(x["ts"].iat[j]), "side": side,
            "R": (side * (exit_px - entry) - cost) / risk, "cost_R": cost / risk, "bars": held, "why": why}


def outcomes(x: pd.DataFrame, setup: Setup, cost_pct: float, swap_pct_year: float, tf: str, allow_short: bool) -> list[dict]:
    """Every past occurrence of a setup, one trade at a time (no new signal while the last one is still open)."""
    sig = x[setup.key].values
    out, busy_until = [], -1
    for i in np.flatnonzero(sig != 0):
        if i <= busy_until or np.isnan(x["atr"].iat[i]) or np.isnan(x["score"].iat[i]):
            continue
        side = int(sig[i])
        if side == -1 and not allow_short:
            continue
        t = simulate(x, setup, side, i, cost_pct, swap_pct_year, tf)
        if t is None:
            continue
        out.append(t)
        busy_until = i + t["bars"]
    return out


# ------------------------------------------------------------------------------------------------ permission
@dataclass
class Rules:
    min_trades: int = 60          # past trades needed before a setup earns trust
    min_edge_R: float = 0.10      # average result per trade, after costs, to grant permission
    recent: int = 40              # shown for information: the average of the last N trades
    recent_gate: bool = False     # True: refuse when the last N lost. Tested: it reacts to noise and made results worse
    max_cost_R: float = 0.25      # costs above a quarter of the risk: AVOID (the spread eats the trade)
    risk_pct: float = 0.5         # % of the account at risk per trade
    daily_loss_pct: float = 1.5   # stop trading for the day after losing this much
    max_trades_day: int = 3
    cooldown_losses: int = 2      # this many losses in a row → pause until tomorrow
    max_open_risk_pct: float = 2.0
    max_position_pct: float = 35.0  # one market's position is worth at most this % of the account
    one_per_market: bool = True     # refuse a second trade on a market you already hold
    blocked: list = field(default_factory=list)   # markets you never want to trade, e.g. ["DOGEUSDT"]

    @classmethod
    def from_dict(cls, d: dict | None) -> "Rules":
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in (d or {}).items() if k in known})


def edge_stats(trades: list[dict], before_ts: int | None = None, recent: int = 40) -> dict:
    """Results of the trades that had finished before `before_ts` (all if None)."""
    rs = [t["R"] for t in trades if before_ts is None or t["exit_ts"] < before_ts]
    if not rs:
        return {"n": 0, "avg_R": None, "win_pct": None, "recent_R": None, "pf": None}
    a = np.array(rs)
    gains, losses = a[a > 0].sum(), -a[a < 0].sum()
    return {"n": len(a), "avg_R": float(a.mean()), "win_pct": float((a > 0).mean() * 100),
            "recent_R": float(a[-recent:].mean()), "pf": float(gains / losses) if losses > 0 else None}


def verdict(stats: dict, cost_R: float, rules: Rules) -> tuple[str, list[str]]:
    """TRADE / WAIT / AVOID for a live signal, given what that setup did before."""
    why = []
    if cost_R > rules.max_cost_R:
        return "AVOID", [f"Costs would eat {cost_R:.2f}R of every trade. The spread and fees are too big for this stop."]
    if stats["n"] < rules.min_trades:
        return "WAIT", [f"Only {stats['n']} past examples. Not enough to trust it yet (needs {rules.min_trades})."]
    if stats["avg_R"] < 0:
        if stats["avg_R"] > -0.03:
            return "AVOID", [f"This setup only broke even here ({stats['avg_R']:+.3f}R a trade over {stats['n']:,} trades): "
                             "all the risk for none of the reward."]
        return "AVOID", [f"This setup lost money here before: {stats['avg_R']:+.2f}R a trade over {stats['n']:,} trades."]
    if stats["avg_R"] < rules.min_edge_R:
        return "WAIT", [f"The edge is too thin: {stats['avg_R']:+.2f}R a trade after costs (needs {rules.min_edge_R:+.2f}R)."]
    if rules.recent_gate and stats["recent_R"] < 0:
        return "WAIT", [f"It used to work ({stats['avg_R']:+.2f}R) but the last {rules.recent} trades lost "
                        f"({stats['recent_R']:+.2f}R). Wait until it recovers."]
    why.append(f"Over {stats['n']} past trades it made {stats['avg_R']:+.2f}R a trade after costs, "
               f"winning {stats['win_pct']:.0f}% of the time.")
    return "TRADE", why


def family(group: str) -> str:
    return "india" if group.startswith("india") else ("crypto" if group == "crypto" else "global")


# ------------------------------------------------------------------------------------------------ research
def research(frames: dict, specs: dict, rules: Rules) -> dict:
    """Walk-forward test of the permission itself. frames: {(market, tf): candles}; specs: {market: dict}.
    For each past signal, decide TRADE/WAIT/AVOID from the trades that had ALREADY finished (pooled over the
    market's family), then look at what happened. Permission must beat taking every signal, or it's useless."""
    pool: dict = {}
    for (name, tf), df in frames.items():
        sp = specs[name]
        x = features(df)
        for key, st in SETUPS.items():
            for t in outcomes(x, st, sp["cost_pct"], sp["swap_pct_year"], tf, sp["allow_short"]):
                t["market"] = name
                pool.setdefault((family(sp["group"]), tf, key), []).append(t)
    report = {}
    for (fam, tf, key), ts in sorted(pool.items()):
        ts.sort(key=lambda t: t["exit_ts"])
        by_entry = sorted(ts, key=lambda t: t["ts"])
        allowed, exits = [], np.array([t["exit_ts"] for t in ts])
        rs = np.array([t["R"] for t in ts])
        for t in by_entry:
            k = int(np.searchsorted(exits, t["ts"]))           # trades finished before this signal
            if k < rules.min_trades:
                continue
            prior = rs[:k]
            st = {"n": k, "avg_R": float(prior.mean()), "recent_R": float(prior[-rules.recent:].mean()),
                  "win_pct": float((prior > 0).mean() * 100)}
            v, _ = verdict(st, t["cost_R"], rules)
            t["verdict"] = v
            allowed.append(t)
        judged = allowed
        taken = [t for t in judged if t["verdict"] == "TRADE"]
        skipped = [t for t in judged if t["verdict"] != "TRADE"]
        report[(fam, tf, key)] = {
            "all": edge_stats(ts), "judged": edge_stats(judged), "trade": edge_stats(taken), "skipped": edge_stats(skipped),
            "years": (max(exits) - min(exits)) / 86_400_000 / 365.25 if len(exits) else 0,
            "markets": len({t["market"] for t in ts})}
    return report


# ------------------------------------------------------------------------------------------------ config & data
@dataclass
class CopilotConfig:
    currency: str = "₹"                              # symbol shown with money
    account: float = 100_000.0                       # the money you trade with, in account_ccy
    account_ccy: str = "INR"
    fx: dict = field(default_factory=lambda: {"USD": 85.0})   # 1 unit of a price currency = this many account_ccy
    rules: dict = field(default_factory=dict)
    markets: list = field(default_factory=list)       # {name, group, source, symbol, timeframes, lot, allow_short}
    history_days: dict = field(default_factory=lambda: {"15m": 900, "1h": 1800, "4h": 2600, "1d": 7300})
    journal: str = "copilot_journal.json"
    brokers: dict = field(default_factory=dict)       # {"angel": {"live": false}, "delta": {...}, "manual": {"name": ...}}
    auto: dict = field(default_factory=dict)          # automatic mode, see autopilot.py
    phone: bool = False                               # let paired phones on your Wi-Fi open the Copilot

    @classmethod
    def load(cls, path: str) -> "CopilotConfig":
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls(**{k: v for k, v in raw.items() if not k.startswith("_")})

    def specs(self) -> dict:
        out = {}
        for m in self.markets:
            c, s = GROUP_COSTS.get(m.get("group", "fx"), (0.05, 4.0))
            out[m["name"]] = {"group": m.get("group", "fx"), "source": m.get("source", "yahoo"),
                              "symbol": m.get("symbol", m["name"]), "timeframes": m.get("timeframes", ["1d"]),
                              "cost_pct": m.get("cost_pct", c), "swap_pct_year": m.get("swap_pct_year", s),
                              "lot": m.get("lot"),
                              "quote": m.get("quote", "INR" if m.get("group", "").startswith("india") else "USD"),
                              "broker": m.get("broker", "manual"), "broker_symbol": m.get("broker_symbol"),
                              "broker_token": m.get("broker_token"), "news": m.get("news"), "allow_short": m.get("allow_short", not m.get("group", "").startswith("india"))}
        return out


def load_candles(spec: dict, tf: str, days: int) -> pd.DataFrame:
    """History for one market and timeframe. Crypto from Binance's public archive (topped up from the live API when
    reachable); everything else daily from Yahoo."""
    from . import sources, vision
    if spec["source"] == "binance":
        sym = spec["symbol"].replace("/", "")
        df = vision.klines(sym, tf, days, "spot")
        df = df[["ts", "open", "high", "low", "close", "volume"]] if len(df) else df
        try:                                            # the archive is a day behind; fill the gap from the API
            import ccxt
            ex = ccxt.binance({"enableRateLimit": True})
            since = int(df["ts"].iat[-1]) + 1 if len(df) else None
            rows = ex.fetch_ohlcv(spec["symbol"] if "/" in spec["symbol"] else sym[:-4] + "/USDT", tf, since=since, limit=1000)
            if rows:
                live = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
                df = pd.concat([df, live]).drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
        except Exception as e:
            log.debug("live top-up skipped for %s: %s", sym, e)
        if tf == "1d" and len(df):
            df = sources._daily_frame(df.copy())
        return df.reset_index(drop=True)
    if tf != "1d":
        raise ValueError(f"{spec['symbol']}: only daily candles from {spec['source']}")
    return sources.yahoo_daily(spec["symbol"], days / 365.25)


def load_all(cfg: CopilotConfig, only_tf: str | None = None) -> dict:
    specs, frames = cfg.specs(), {}
    for name, sp in specs.items():
        for tf in sp["timeframes"]:
            if only_tf and tf != only_tf:
                continue
            try:
                df = load_candles(sp, tf, cfg.history_days.get(tf, 2000))
            except Exception as e:
                log.warning("%s %s: no data (%s)", name, tf, e)
                continue
            if len(df) > 300:
                frames[(name, tf)] = df
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description="Trade Copilot engine")
    ap.add_argument("command", choices=["research"])
    ap.add_argument("--config", default="copilot.json")
    ap.add_argument("--tf", default=None, help="only this timeframe")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = CopilotConfig.load(a.config)
    rules = Rules.from_dict(cfg.rules)
    frames = load_all(cfg, a.tf)
    rep = research(frames, cfg.specs(), rules)
    f = lambda s: "   —   " if s["avg_R"] is None else f"{s['avg_R']:+.3f} ({s['n']:>5d})"
    print(f"{'family':8s} {'tf':4s} {'setup':9s} {'every signal':>15s} {'judged':>15s} {'PERMITTED':>15s} {'refused':>15s}  win%  yrs mkts")
    for (fam, tf, key), r in rep.items():
        w = r["trade"]["win_pct"]
        print(f"{fam:8s} {tf:4s} {key:9s} {f(r['all']):>15s} {f(r['judged']):>15s} {f(r['trade']):>15s} {f(r['skipped']):>15s}  "
              f"{'' if w is None else f'{w:4.0f}'}  {r['years']:4.1f} {r['markets']:3d}")


if __name__ == "__main__":
    main()
