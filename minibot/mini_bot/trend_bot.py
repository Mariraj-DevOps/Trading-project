"""Trend Portfolio bot — runs the daily trend strategy (trend.py) on your markets, once per new daily candle.

    python -m mini_bot.trend_bot --config trend.json                  # paper or MT5 demo
    python -m mini_bot.trend_bot --config trend.json --confirm-live   # MT5 real account (mode "live")

Modes
  paper  fake money, real prices from data_source (mt5, yahoo, binance or csv); stops checked on daily candles
  demo   your MT5 DEMO account: real orders, fake money (start here)
  live   your MT5 real account (needs --confirm-live)

Safety: every position has its stop loss ON the broker's server (it is moved up as the trend runs); each position
risks the same small % of the account; at most max_positions and max_per_group; if the account falls
max_drawdown_pct below its best level, no new trades; file STOP → no new trades; file CLOSEALL → close all and exit.
Only positions opened by this bot (its magic number) are touched.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone


from . import sources
from .notify import Notifier
from .trend import Market, TrendSettings, plan, should_exit, signals, trail

log = logging.getLogger("mini.trend_bot")
DAY = 86_400_000


@dataclass
class TrendConfig:
    mode: str = "paper"                       # paper | demo | live
    data_source: str = "mt5"                  # where daily candles come from (demo/live: always mt5)
    backtest_source: str = "yahoo"
    markets: list = field(default_factory=list)
    trend: dict = field(default_factory=dict)
    paper_start_equity: float = 10_000.0
    poll_minutes: float = 15
    max_drawdown_pct: float = 25.0
    history_years: float = 3
    mt5: dict = field(default_factory=dict)
    csv_folder: str = "data"

    @classmethod
    def load(cls, path: str) -> "TrendConfig":
        with open(path) as fh:
            raw = json.load(fh)
        c = cls(**{k: v for k, v in raw.items() if not k.startswith("_")})
        if c.mode not in ("paper", "demo", "live"):
            raise ValueError("mode must be paper, demo or live")
        if c.mode != "paper":
            c.data_source = "mt5"
        if not c.markets:
            raise ValueError("no markets in config")
        s = TrendSettings.from_dict(c.trend)
        if not 0 < s.risk_pct <= 3:
            raise ValueError("trend.risk_pct must be between 0 and 3")
        return c


class PaperTrend:
    """Simulated account for paper mode: fills at the given price ± cost, overnight swaps charged daily."""

    def __init__(self, start: float, markets: dict):
        self.cash, self.markets, self.pos, self.marks, self.n = start, markets, {}, {}, 0

    def equity(self) -> float:
        return self.cash + sum(p["side"] * p["lots"] * (self.marks.get(s, p["price"]) - p["price"]) for s, p in self.pos.items())

    def lots_for(self, symbol, risk_money, stop_distance, side, price=None, max_notional=2.0):
        if stop_distance <= 0 or not price:
            return 0.0
        return min(risk_money / stop_distance, self.equity() * max_notional / price)

    def open(self, symbol, side, lots, stop, price=None, comment=""):
        cost = self.markets[symbol].cost_pct / 100
        px = price * (1 + side * cost)
        self.n += 1
        self.pos[symbol] = {"side": side, "lots": lots, "price": px, "ticket": self.n}
        return {"price": px, "ticket": self.n, "lots": lots}

    def position(self, symbol, ticket):
        return self.pos.get(symbol)

    def move_stop(self, symbol, ticket, stop):
        pass

    def close(self, symbol, ticket, price=None):
        p = self.pos.pop(symbol)
        px = price * (1 - p["side"] * self.markets[symbol].cost_pct / 100)
        self.cash += p["side"] * p["lots"] * (px - p["price"])
        return px

    def swap(self, symbol, price, days):
        p = self.pos.get(symbol)
        if p:
            self.cash -= p["lots"] * price * self.markets[symbol].swap_pct_year / 100 / 365 * days

    def dump(self):
        return {"cash": self.cash, "pos": self.pos, "marks": self.marks, "n": self.n}

    def load(self, d):
        if d:
            self.cash, self.pos, self.marks, self.n = d["cash"], d["pos"], d["marks"], d["n"]


class TrendBot:
    def __init__(self, cfg: TrendConfig, folder: str = ".", broker=None, loader=None, notifier: Notifier | None = None):
        self.cfg, self.folder = cfg, folder
        self.s = TrendSettings.from_dict(cfg.trend)
        self.markets = {m["name"]: Market.from_dict(m) for m in cfg.markets}
        self.paper = cfg.mode == "paper"
        self.broker = broker or (PaperTrend(cfg.paper_start_equity, self.markets) if self.paper
                                 else __import__("mini_bot.mt5", fromlist=["MT5Broker"]).MT5Broker(cfg.mt5))
        self.loader = loader or (lambda: sources.load_daily(cfg.data_source, self.markets, cfg.history_years,
                                                            {"mt5": cfg.mt5, "csv_folder": cfg.csv_folder}))
        self.notify = notifier or Notifier()
        self.state_path = os.path.join(folder, "trend_state.json")
        self.journal_path = os.path.join(folder, "trend_trades.csv")
        self.state = {"positions": {}, "last_bar": {}, "peak": None, "halted": False}
        if os.path.exists(self.state_path):
            with open(self.state_path) as fh:
                self.state.update(json.load(fh))
            if self.paper:
                self.broker.load(self.state.get("paper"))

    # ------------------------------------------------------------------------------------------ persistence
    def save(self) -> None:
        if self.paper:
            self.state["paper"] = self.broker.dump()
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.state, fh, indent=2, default=float)
        os.replace(tmp, self.state_path)

    def _journal(self, name: str, pos: dict, exit_px: float, why: str) -> None:
        r = pos["side"] * (exit_px - pos["entry"]) / pos["risk"] if pos["risk"] else 0.0
        new = not os.path.exists(self.journal_path)
        with open(self.journal_path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["closed_utc", "market", "side", "lots", "entry", "exit", "R", "reason", "opened"])
            w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), name,
                        "buy" if pos["side"] == 1 else "sell", pos["lots"], pos["entry"], exit_px, round(r, 2), why,
                        pos["opened"]])
        self.notify.send(f"CLOSED {name} {'buy' if pos['side'] == 1 else 'sell'} @ {exit_px:.6g} · {r:+.2f}R · {why}")

    # ------------------------------------------------------------------------------------------ main loop
    def run_forever(self) -> None:
        self.notify.send(f"Trend Portfolio started · {self.cfg.mode} · {len(self.markets)} markets")
        while True:
            try:
                if self.cycle() == "exit":
                    return
            except Exception as e:
                log.exception("cycle failed: %s", e)
            time.sleep(self.cfg.poll_minutes * 60)

    def cycle(self, now_ms: int | None = None) -> str | None:
        P = self.state["positions"]
        data = self.loader()
        if os.path.exists(os.path.join(self.folder, "CLOSEALL")):
            for name in list(P):
                last = data.get(name)
                px = float(last["close"].iat[-1]) if last is not None and len(last) else P[name]["entry"]
                self._close(name, px, "manual_closeall")
            self.save()
            self.notify.send("CLOSEALL file found: all Trend Portfolio positions closed, bot stopped.")
            return "exit"
        now_ms = now_ms or int(time.time() * 1000)
        fresh, latest = [], {}
        for name, df in data.items():
            if name not in self.markets or len(df) < max(self.s.lookbacks) + 30:
                continue
            sig = signals(df, self.s)
            row = sig.iloc[-1]
            if now_ms - int(row["ts"]) > 5 * DAY:            # market closed / stale feed: no decisions on old data
                continue
            latest[name] = row
            if int(row["ts"]) > int(self.state["last_bar"].get(name, 0)):
                fresh.append(name)
                self._daily_update(name, row)
                self.state["last_bar"][name] = int(row["ts"])
        if self.paper:
            for name, row in latest.items():
                self.broker.marks[name] = float(row["close"])
        self._risk_check()
        if fresh and self._can_open():
            held = {n: p["side"] for n, p in P.items()}
            for name, side, score in plan({n: latest[n] for n in fresh}, held, self.markets, self.s):
                self._open(name, side, latest[name], score)
        self.save()
        return None

    # ------------------------------------------------------------------------------------------ steps
    def _daily_update(self, name: str, row) -> None:
        """A new daily candle for `name`: stop hit? trail the stop, or exit if the trend faded."""
        P = self.state["positions"]
        pos = P.get(name)
        if pos is None:
            return
        side = pos["side"]
        if self.paper:
            gap = 1 if self.markets[name].group == "crypto" else 7 / 5
            self.broker.swap(name, float(row["close"]), gap)
            hit = (side == 1 and row["low"] <= pos["stop"]) or (side == -1 and row["high"] >= pos["stop"])
            if hit:
                fill = min(row["open"], pos["stop"]) if side == 1 else max(row["open"], pos["stop"])
                self._close(name, float(fill), "stop")
                return
        elif self.broker.position(name, pos.get("ticket")) is None:             # the broker's stop filled
            px = self.broker.last_exit_price(name, pos.get("ticket")) or pos["stop"]
            self._journal(name, pos, px, "stop")
            P.pop(name)
            return
        if should_exit(pos, row):
            self._close(name, float(row["close"]), "trend_faded")
            return
        old = pos["stop"]
        pos["stop"] = float(trail(pos, row, self.s))
        if pos["stop"] != old:
            try:
                self.broker.move_stop(name, pos.get("ticket"), pos["stop"])
            except Exception as e:
                log.warning("%s: could not move the stop (%s); the old stop %.6g stays on the server", name, e, old)
                pos["stop"] = old

    def _open(self, name: str, side: int, row, score: float) -> None:
        price, atr = float(row["close"]), float(row["atr"])
        dist = self.s.stop_atr * atr
        stop = price - side * dist
        risk_money = self.broker.equity() * self.s.risk_pct / 100
        if self.paper:
            lots = self.broker.lots_for(name, risk_money, dist, side, price, self.s.max_notional)
        else:
            lots = self.broker.lots_for(name, risk_money, dist, side)
        if lots <= 0:
            self.notify.send(f"{name}: {'BUY' if side == 1 else 'SELL'} signal but the size is below the broker minimum.")
            return
        fill = self.broker.open(name, side, lots, stop, price) if self.paper else self.broker.open(name, side, lots, stop)
        px = fill["price"]
        stop = px - side * dist                                  # keep the planned distance from the real fill
        if not self.paper and abs(stop - (price - side * dist)) > 1e-12:
            try:
                self.broker.move_stop(name, fill["ticket"], stop)
            except Exception:
                stop = price - side * dist
        self.state["positions"][name] = {"side": side, "lots": fill["lots"], "entry": px, "stop": stop, "best": px,
                                         "risk": dist, "ticket": fill["ticket"], "opened": str(datetime.now(timezone.utc).date())}
        self.notify.send(f"{'BUY' if side == 1 else 'SELL'} {name} {fill['lots']:g} @ {px:.6g} · stop {stop:.6g} "
                         f"({self.s.stop_atr:g} ATR, trails) · trend score {score:+.2f}")

    def _close(self, name: str, price: float, why: str) -> None:
        pos = self.state["positions"].pop(name)
        px = self.broker.close(name, pos.get("ticket"), price) if self.paper else self.broker.close(name, pos.get("ticket"))
        self._journal(name, pos, float(px if px is not None else price), why)

    def _risk_check(self) -> None:
        eq = self.broker.equity()
        self.state["peak"] = max(self.state["peak"] or eq, eq)
        if not self.state["halted"] and eq < self.state["peak"] * (1 - self.cfg.max_drawdown_pct / 100):
            self.state["halted"] = True
            self.notify.send(f"Account is {self.cfg.max_drawdown_pct}% below its best ({eq:.2f} vs {self.state['peak']:.2f}). "
                             "No new trades until you delete 'halted' in trend_state.json. Open trades keep their stops.")

    def _can_open(self) -> bool:
        return not self.state["halted"] and not os.path.exists(os.path.join(self.folder, "STOP"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Trend Portfolio bot")
    ap.add_argument("--config", default="trend.json")
    ap.add_argument("--confirm-live", action="store_true", help="required when mode is live")
    a = ap.parse_args()
    folder = os.path.dirname(os.path.abspath(a.config))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(folder, "trend_bot.log"))])
    cfg = TrendConfig.load(a.config)
    if cfg.mode == "live" and not a.confirm_live:
        raise SystemExit("mode is 'live' (real money). Re-run with --confirm-live if you really mean it.")
    TrendBot(cfg, folder).run_forever()


if __name__ == "__main__":
    main()
