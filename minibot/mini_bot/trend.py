"""Trend Portfolio — slow, daily trend following across many markets (gold, silver, forex, indices, crypto).

The idea is old and well studied ("time-series momentum"): markets that have been rising for weeks tend to keep
rising a little more often than not, and the big trends pay for the many small losses. It works best spread over
markets that don't move together, so a sideways market is covered by one that is trending.

Every day, after the daily candle closes:
  1. trend score per market, -1 … +1: how far price has moved over ~1, 3, 6 and 12 months, measured in that market's
     own daily volatility (so gold and BTC are judged on the same scale)
  2. a market may be bought when score ≥ entry and price is above its 100-day average (sold: the mirror image)
  3. the strongest trends get the free slots: at most `max_positions` at once and `max_per_group` per group
     (so the portfolio can't end up as 6 crypto coins that all fall together)
  4. size: every position risks the same `risk_pct` of the account at its stop → gold and BTC weigh the same
  5. exit: trailing stop `stop_atr` × ATR below the best close since entry (above, for sells), or the trend fades
     (score crosses zero)

No machine learning and no fitting: the numbers below are classic textbook values, fixed BEFORE testing. That's the
point — there is nothing to over-fit. The backtest also shows what happens if you change them (robustness).

    python -m mini_bot.trend --config trend.json                    # backtest the portfolio
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, fields

import numpy as np
import pandas as pd

from .indicators import ema, rma, true_range

GROUP_COSTS = {        # per-side cost (spread + commission) and yearly overnight swap, as % of position value
    "crypto": (0.10, 10.0), "metals": (0.03, 3.0), "fx": (0.01, 1.5), "index": (0.02, 4.0), "energy": (0.04, 4.0),
    "stock": (0.05, 4.0),
    # Indian cash market (ETFs bought with your own money): brokerage, STT, stamp duty, exchange fees + spread;
    # no overnight swap
    "india_index": (0.10, 0.0), "india_sector": (0.12, 0.0), "india_metals": (0.10, 0.0), "india_global": (0.15, 0.0),
}


@dataclass
class TrendSettings:
    lookbacks: tuple = (20, 60, 120, 250)     # ≈ 1, 3, 6, 12 months of trading days
    vol_days: int = 60
    trend_ema: int = 100
    entry: float = 0.30
    stop_atr: float = 3.0
    atr_days: int = 20
    risk_pct: float = 0.75                    # % of the account lost if a stop is hit
    max_positions: int = 6
    max_per_group: int = 2
    max_notional: float = 2.0                 # one position at most 2× the account (forex needs some leverage)
    max_total_notional: float | None = None   # all positions together at most this × the account (1.0 = cash only)
    allow_short: bool = True
    stop_on_close: bool = False               # True: a stop counts only if the DAILY CLOSE is beyond it (ignores bad ticks)
    fill_at: str = "open"                     # orders fill at the next day's "open" or its "close"
    trim_above: float | None = None           # a winner worth more than this share of the account is trimmed back to it
    trim_band: float = 0.05                   # ...but only once it is this far past the line (no tiny trades)

    @classmethod
    def from_dict(cls, d: dict | None) -> "TrendSettings":
        d = {k: v for k, v in (d or {}).items() if not k.startswith("_")}
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown trend settings: {sorted(unknown)}")
        if "lookbacks" in d:
            d["lookbacks"] = tuple(d["lookbacks"])
        return cls(**d)


@dataclass
class Market:
    name: str                                 # the symbol at your broker, e.g. XAUUSD
    group: str = "fx"
    cost_pct: float | None = None             # per side; default from GROUP_COSTS
    swap_pct_year: float | None = None
    sources: dict = field(default_factory=dict)   # other names: {"yahoo": "GC=F", "binance": "PAXG/USDT"}
    lot: float | None = None                  # smallest tradable amount (ETFs: 1 unit); None = any fraction

    def __post_init__(self):
        c, s = GROUP_COSTS.get(self.group, (0.05, 4.0))
        self.cost_pct = c if self.cost_pct is None else self.cost_pct
        self.swap_pct_year = s if self.swap_pct_year is None else self.swap_pct_year

    @classmethod
    def from_dict(cls, d: dict) -> "Market":
        d = dict(d)
        src = {k: d.pop(k) for k in list(d) if k in ("yahoo", "binance", "csv")}
        return cls(sources=src, **{k: v for k, v in d.items() if not k.startswith("_")})


# ------------------------------------------------------------------------------------------------ signals
def signals(df: pd.DataFrame, s: TrendSettings) -> pd.DataFrame:
    """Daily trend score, trend filter and ATR for one market (each row uses only that day and earlier)."""
    x = df[["ts", "open", "high", "low", "close"]].reset_index(drop=True).copy()
    c = x["close"]
    r = np.log(c).diff()
    sig = r.rolling(s.vol_days, min_periods=20).std()
    parts = [np.clip(np.log(c / c.shift(L)) / (sig * np.sqrt(L)), -2, 2) / 2 for L in s.lookbacks]
    x["score"] = pd.concat(parts, axis=1).mean(axis=1, skipna=False)
    x["trend_ma"] = ema(c, s.trend_ema)
    x["atr"] = rma(true_range(x), s.atr_days)
    x["long_ok"] = (x["score"] >= s.entry) & (c > x["trend_ma"])
    x["short_ok"] = (x["score"] <= -s.entry) & (c < x["trend_ma"])
    x["date"] = pd.to_datetime(x["ts"], unit="ms", utc=True).dt.normalize()
    return x


def plan(latest: dict, positions: dict, markets: dict, s: TrendSettings) -> list[tuple]:
    """Which new trades to open today. latest: {name: last signal row}; positions: {name: side}.
    Returns [(name, side, score)] ordered strongest first, respecting the slot and group limits."""
    free = s.max_positions - len(positions)
    if free <= 0:
        return []
    groups: dict = {}
    for n in positions:
        groups[markets[n].group] = groups.get(markets[n].group, 0) + 1
    cands = []
    for n, row in latest.items():
        if n in positions or not np.isfinite(row["score"]) or not np.isfinite(row["atr"]):
            continue
        if row["long_ok"]:
            cands.append((n, 1, float(row["score"])))
        elif row["short_ok"] and s.allow_short:
            cands.append((n, -1, float(row["score"])))
    cands.sort(key=lambda t: -abs(t[2]))
    out = []
    for n, side, sc in cands:
        g = markets[n].group
        if groups.get(g, 0) >= s.max_per_group:
            continue
        out.append((n, side, sc))
        groups[g] = groups.get(g, 0) + 1
        if len(out) >= free:
            break
    return out


def trail(pos: dict, row, s: TrendSettings) -> float:
    """Trailing stop after today's close: stop_atr × ATR from the best close since entry; it never moves back."""
    side = pos["side"]
    best = max(pos["best"], row["close"]) if side == 1 else min(pos["best"], row["close"])
    pos["best"] = best
    new = best - side * s.stop_atr * row["atr"]
    return max(pos["stop"], new) if side == 1 else min(pos["stop"], new)


def should_exit(pos: dict, row) -> bool:
    """The trend has faded: the score crossed to the other side of zero."""
    return (pos["side"] == 1 and row["score"] < 0) or (pos["side"] == -1 and row["score"] > 0)


def size(equity: float, price: float, atr: float, s: TrendSettings, in_use: float = 0.0, lot: float | None = None) -> float:
    """Units so that hitting the initial stop loses risk_pct of the account, capped at max_notional × account per
    position and — for cash accounts — by what is left of max_total_notional × account (`in_use` = value of the open
    positions). Rounded down to whole lots."""
    risk = s.stop_atr * atr
    if not (risk > 0 and price > 0):
        return 0.0
    q = min(equity * s.risk_pct / 100 / risk, equity * s.max_notional / price)
    if s.trim_above:                                   # a new position starts no bigger than the trim line
        q = min(q, equity * s.trim_above / price)
    if s.max_total_notional is not None:
        q = min(q, max(0.0, s.max_total_notional * equity - in_use) / price)
    if lot:
        q = int(q / lot + 1e-9) * lot
    return q


# ------------------------------------------------------------------------------------------------ backtest
def backtest(data: dict, markets: dict, s: TrendSettings, start_equity: float = 10_000.0, start: str | None = None) -> dict:
    """Day-by-day portfolio simulation. Signals at the daily close, orders at the NEXT day's open, stops checked
    against each day's high/low (a gap through the stop fills at the open), costs and overnight swaps included."""
    sig = {n: signals(df, s).set_index("date") for n, df in data.items() if len(df) > max(s.lookbacks) + 30}
    if not sig:
        return {"error": "not enough daily history"}
    dates = sorted(set().union(*[set(x.index) for x in sig.values()]))
    if start:
        dates = [d for d in dates if d >= pd.Timestamp(start, tz="UTC")]
    warm = {n: x.index[max(s.lookbacks) + 30] for n, x in sig.items()}
    cash, positions, trades, curve = start_equity, {}, [], []
    pending: list = []                      # (name, side) to open at the next open
    pending_exit: dict = {}                 # name -> reason, to close at the next fill
    pending_trim: dict = {}                 # name -> units to sell (or buy back) at the next fill
    last_close = {}

    def equity() -> float:
        return cash + sum(p["qty"] * p["side"] * (last_close[n] - p["entry"]) for n, p in positions.items())

    def execute(d, today, col):
        nonlocal cash
        for n, why in list(pending_exit.items()):
            if n in positions and n in today:
                cash += _close(positions.pop(n), n, float(today[n][col]), d, why, markets, trades)
                pending_exit.pop(n)
        for n, cut in list(pending_trim.items()):
            if n in today:
                pending_trim.pop(n)
                if n in positions:
                    cash += _trim(positions[n], n, cut, float(today[n][col]), markets)
        for n, side in list(pending):
            if n not in today:
                continue
            pending.remove((n, side))
            row, eq = today[n], equity()
            px = float(row[col])
            in_use = sum(p["qty"] * last_close.get(m, p["entry"]) for m, p in positions.items())
            qty = size(eq, px * (1 + markets[n].cost_pct / 100), float(row["atr"]), s, in_use)
            if qty <= 0 or n in positions:
                continue
            fee = qty * px * markets[n].cost_pct / 100
            cash -= fee
            stop = px - side * s.stop_atr * float(row["atr"])
            positions[n] = {"side": side, "qty": qty, "entry": px, "stop": stop, "best": px, "risk": abs(px - stop),
                            "opened": d, "costs": fee}

    for d in dates:
        today = {n: x.loc[d] for n, x in sig.items() if d in x.index}
        # 1) orders decided yesterday
        if s.fill_at == "open":
            execute(d, today, "open")
        # 2) stops during the day (a gap through the stop fills at the open)
        if not s.stop_on_close:
            for n in list(positions):
                if n not in today:
                    continue
                p, row = positions[n], today[n]
                hit = (p["side"] == 1 and row["low"] <= p["stop"]) or (p["side"] == -1 and row["high"] >= p["stop"])
                if hit:
                    fill = min(row["open"], p["stop"]) if p["side"] == 1 else max(row["open"], p["stop"])
                    cash += _close(positions.pop(n), n, float(fill), d, "stop", markets, trades)
        if s.fill_at == "close":
            execute(d, today, "close")
        # 3) end of day: swaps, marks, stops judged on the close, trailing stops, tomorrow's orders
        for n, p in positions.items():
            if n in today:
                gap_days = 1 if markets[n].group == "crypto" else (3 if d.weekday() == 4 else 1)   # fx/CFD: Fri x3
                swap = p["qty"] * float(today[n]["close"]) * markets[n].swap_pct_year / 100 / 365 * gap_days
                cash -= swap
                p["costs"] += swap
        for n, row in today.items():
            last_close[n] = float(row["close"])
        for n, p in positions.items():
            if n in today:
                c = float(today[n]["close"])
                if s.stop_on_close and ((p["side"] == 1 and c <= p["stop"]) or (p["side"] == -1 and c >= p["stop"])):
                    pending_exit[n] = "stop"
                    continue
                p["stop"] = trail(p, today[n], s)
                if should_exit(p, today[n]):
                    pending_exit[n] = "trend_faded"
        if s.trim_above:
            eq = equity()
            for n, p in positions.items():
                if n in today and n not in pending_exit:
                    cut = trim_units(p["qty"], float(today[n]["close"]), eq, s)
                    if cut:
                        pending_trim[n] = cut
        live = {n: r for n, r in today.items() if d >= warm[n]}
        held = {n: p["side"] for n, p in positions.items()}
        for n, side, _ in plan(live, {**held, **{m: 0 for m, _ in pending}}, markets, s):
            pending.append((n, side))
        curve.append((d, equity()))
    return _report(curve, trades, start_equity, data, sig, dates)


def trim_units(qty: float, price: float, equity: float, s: TrendSettings, lot: float | None = None) -> float:
    """Units to take off a position that grew past trim_above + trim_band of the account, back to trim_above."""
    if not s.trim_above or equity <= 0 or qty * price <= (s.trim_above + s.trim_band) * equity:
        return 0.0
    cut = qty - s.trim_above * equity / price
    if lot:
        cut = int(cut / lot + 1e-9) * lot
    return max(0.0, min(cut, qty))


def _trim(p: dict, n: str, cut: float, px: float, markets: dict) -> float:
    """Sell part of a position; its result counts in the trade's R when the rest closes."""
    fee = cut * px * markets[n].cost_pct / 100
    gain = p["side"] * cut * (px - p["entry"])
    p.setdefault("qty0", p["qty"])
    p["realized"] = p.get("realized", 0.0) + gain
    p["costs"] += fee
    p["qty"] -= cut
    return gain - fee


def _close(p: dict, n: str, px: float, d, why: str, markets: dict, trades: list) -> float:
    fee = p["qty"] * px * markets[n].cost_pct / 100
    pnl = p["side"] * p["qty"] * (px - p["entry"])
    costs = p["costs"] + fee
    total = pnl + p.get("realized", 0.0)
    trades.append({"market": n, "side": p["side"], "opened": str(p["opened"].date()), "closed": str(d.date()),
                   "entry": p["entry"], "exit": px, "R": (total - costs) / (p.get("qty0", p["qty"]) * p["risk"]),
                   "reason": why, "days": (d - p["opened"]).days, "trimmed": "qty0" in p})
    return pnl - fee


def _report(curve, trades, start_equity, data, sig, dates) -> dict:
    eq = pd.Series([e for _, e in curve], index=[d for d, _ in curve])
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    daily = eq.pct_change().dropna()
    peak = eq.cummax()
    rs = np.array([t["R"] for t in trades]) if trades else np.array([])
    wins, losses = rs[rs > 0], rs[rs <= 0]
    hold = []
    for n, x in sig.items():
        xx = x[x.index >= dates[0]]
        if len(xx) > 1:
            hold.append(xx["close"].iloc[-1] / xx["open"].iloc[0] - 1)
    by_market = {}
    for t in trades:
        b = by_market.setdefault(t["market"], [])
        b.append(t["R"])
    return {
        "from": str(eq.index[0].date()), "to": str(eq.index[-1].date()), "years": round(years, 1),
        "final_equity": round(float(eq.iloc[-1]), 2),
        "cagr_pct": round(100 * ((eq.iloc[-1] / start_equity) ** (1 / years) - 1), 1),
        "max_drawdown_pct": round(float(100 * (1 - (eq / peak).min())), 1),
        "sharpe": round(float(daily.mean() / daily.std() * np.sqrt(365)), 2) if daily.std() > 0 else None,
        "trades": len(rs), "win_rate_pct": round(100 * len(wins) / len(rs), 1) if len(rs) else None,
        "avg_R": round(float(rs.mean()), 3) if len(rs) else None,
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 2) if losses.sum() != 0 else None,
        "avg_days_held": round(float(np.mean([t["days"] for t in trades])), 1) if trades else None,
        "per_market_avg_R": {k: (len(v), round(float(np.mean(v)), 2)) for k, v in sorted(by_market.items())},
        "equal_weight_hold_pct": round(float(100 * np.mean(hold)), 1) if hold else None,
        "_curve": eq, "_trades": trades,
    }


def robustness(data: dict, markets: dict, s: TrendSettings) -> list[dict]:
    """Same test with the main numbers changed. A real effect survives this; a lucky fit doesn't."""
    rows = []
    for scale in (0.5, 1.0, 2.0):
        for stop in (2.0, 3.0, 4.0):
            for entry in (0.2, 0.3, 0.4):
                t = TrendSettings(**{**s.__dict__, "lookbacks": tuple(max(5, int(L * scale)) for L in s.lookbacks),
                                     "stop_atr": stop, "entry": entry})
                r = backtest(data, markets, t)
                rows.append({"lookbacks×": scale, "stop_atr": stop, "entry": entry, "cagr_pct": r.get("cagr_pct"),
                             "max_dd_pct": r.get("max_drawdown_pct"), "sharpe": r.get("sharpe"), "avg_R": r.get("avg_R")})
    return rows


# ------------------------------------------------------------------------------------------------ CLI
def load_config(path: str) -> tuple[dict, TrendSettings, dict]:
    with open(path) as fh:
        cfg = json.load(fh)
    markets = {m["name"]: Market.from_dict(m) for m in cfg["markets"]}
    return markets, TrendSettings.from_dict(cfg.get("trend", {})), cfg


def main() -> None:
    from . import sources
    ap = argparse.ArgumentParser(description="Backtest the Trend Portfolio")
    ap.add_argument("--config", default="trend.json")
    ap.add_argument("--source", choices=["mt5", "yahoo", "binance", "csv"], help="default: config 'backtest_source'")
    ap.add_argument("--years", type=float, default=10)
    ap.add_argument("--start", help="only count results from this date (YYYY-MM-DD)")
    ap.add_argument("--robustness", action="store_true", help="also rerun with the main numbers changed (27 runs)")
    a = ap.parse_args()
    markets, s, cfg = load_config(a.config)
    src = a.source or cfg.get("backtest_source", "yahoo")
    data = sources.load_daily(src, markets, a.years, cfg)
    print(f"loaded {len(data)} of {len(markets)} markets from {src}: "
          + ", ".join(f"{n} ({len(df)} days)" for n, df in data.items()))
    missing = [n for n in markets if n not in data]
    if missing:
        print("  no data for:", ", ".join(missing))
    r = backtest(data, {n: markets[n] for n in data}, s, start=a.start)
    for k, v in r.items():
        if not k.startswith("_"):
            print(f"  {k:24s} {v}")
    if a.robustness:
        print("\nrobustness (same test, main numbers changed):")
        rows = robustness(data, {n: markets[n] for n in data}, s)
        print(pd.DataFrame(rows).to_string(index=False))
    print("\nHow to read it: look at CAGR (yearly growth), max drawdown (worst fall from a peak) and Sharpe (above ~0.7 "
          "is decent for a portfolio). It should beat holding at lower drawdown, and stay positive when the numbers change.")


if __name__ == "__main__":
    main()
