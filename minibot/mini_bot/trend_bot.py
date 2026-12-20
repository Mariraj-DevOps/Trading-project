"""Trend Portfolio bot — runs the daily trend strategy (trend.py) on your markets, once per new daily candle.

    python -m mini_bot.trend_bot --config trend.json                  # paper or MT5 demo
    python -m mini_bot.trend_bot --config trend.json --confirm-live   # MT5 real account (mode "live")

Modes
  paper  fake money, real prices from data_source (mt5, yahoo, binance or csv); stops checked on daily candles
  alerts like paper, but every action is sent to you as an ORDER TO PLACE in your own broker app (Zerodha, Upstox,
         any broker): buy/sell at the next open, and a GTT stop-loss to set or move. You stay in control; no API needed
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
from .trend import Market, TrendSettings, plan, should_exit, signals, trail, trim_units

log = logging.getLogger("mini.trend_bot")
DAY = 86_400_000


@dataclass
class TrendConfig:
    mode: str = "paper"                       # paper | alerts | demo | live
    currency: str = ""                        # shown in messages, e.g. "₹"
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
        if c.mode not in ("paper", "alerts", "demo", "live"):
            raise ValueError("mode must be paper, alerts, demo or live")
        if c.mode in ("demo", "live"):
            c.data_source = "mt5"
        if not c.markets:
            raise ValueError("no markets in config")
        s = TrendSettings.from_dict(c.trend)
        if s.stop_on_close and c.mode in ("demo", "live"):
            raise ValueError("stop_on_close is for paper/alerts mode; on MT5 the stop sits on the broker's server")
        if not 0 < s.risk_pct <= 3:
            raise ValueError("trend.risk_pct must be between 0 and 3")
        return c


class PaperTrend:
    """Simulated account for paper mode: fills at the given price ± cost, overnight swaps charged daily."""

    def __init__(self, start: float, markets: dict):
        self.cash, self.markets, self.pos, self.marks, self.n = start, markets, {}, {}, 0

    def equity(self) -> float:
        return self.cash + sum(p["side"] * p["lots"] * (self.marks.get(s, p["price"]) - p["price"]) for s, p in self.pos.items())

    def lots_for(self, symbol, risk_money, stop_distance, side, price=None, s: TrendSettings | None = None):
        if stop_distance <= 0 or not price:
            return 0.0
        s = s or TrendSettings()
        eq = self.equity()
        q = min(risk_money / stop_distance, eq * s.max_notional / price)
        if s.trim_above:
            q = min(q, eq * s.trim_above / price)
        if s.max_total_notional is not None:
            in_use = sum(p["lots"] * self.marks.get(n, p["price"]) for n, p in self.pos.items())
            q = min(q, max(0.0, s.max_total_notional * eq - in_use) / (price * (1 + self.markets[symbol].cost_pct / 100)))
        lot = self.markets[symbol].lot
        return int(q / lot + 1e-9) * lot if lot else q

    def open(self, symbol, side, lots, stop, price=None, comment=""):
        cost = self.markets[symbol].cost_pct / 100
        px = price * (1 + side * cost)
        self.n += 1
        self.pos[symbol] = {"side": side, "lots": lots, "price": px, "ticket": self.n}
        return {"price": px, "ticket": self.n, "lots": lots}

    def position(self, symbol, ticket):
        return self.pos.get(symbol)

    def reduce(self, symbol, ticket, lots, price=None):
        """Sell part of a position (a trim). Returns (lots closed, fill price)."""
        p = self.pos[symbol]
        lots = min(lots, p["lots"])
        px = price * (1 - p["side"] * self.markets[symbol].cost_pct / 100)
        self.cash += p["side"] * lots * (px - p["price"])
        p["lots"] -= lots
        return lots, px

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
        self.paper = cfg.mode in ("paper", "alerts")        # alerts: our own bookkeeping, you place the orders
        self.alerts = cfg.mode == "alerts"
        self.orders_path = os.path.join(folder, "trend_orders.txt")
        self.broker = broker or (PaperTrend(cfg.paper_start_equity, self.markets) if self.paper
                                 else __import__("mini_bot.mt5", fromlist=["MT5Broker"]).MT5Broker(cfg.mt5))
        self.loader = loader or (lambda: sources.load_daily(cfg.data_source, self.markets, cfg.history_years,
                                                            {"mt5": cfg.mt5, "csv_folder": cfg.csv_folder}))
        self.notify = notifier or Notifier()
        self.state_path = os.path.join(folder, "trend_state.json")
        self.view_path = os.path.join(folder, "trend_view.json")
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
        lots0 = pos.get("lots0", pos["lots"])               # after a trim, the trimmed part still counts toward R
        gain = pos["side"] * (exit_px - pos["entry"]) * pos["lots"] + pos.get("realized", 0.0)
        r = gain / (pos["risk"] * lots0) if pos["risk"] and lots0 else 0.0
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
                if self.alerts:
                    self._order(f"CLOSE {name}: {'sell' if P[name]['side'] == 1 else 'buy back'} {P[name]['lots']:g} "
                                f"and delete its GTT stop-loss.")
                last = data.get(name)
                px = float(last["close"].iat[-1]) if last is not None and len(last) else P[name]["entry"]
                self._close(name, px, "manual_closeall")
            self.save()
            self.notify.send("CLOSEALL file found: all Trend Portfolio positions closed, bot stopped.")
            return "exit"
        now_ms = now_ms or int(time.time() * 1000)
        fresh, latest, sigs = [], {}, {}
        for name, df in data.items():
            if name not in self.markets or len(df) < max(self.s.lookbacks) + 30:
                continue
            sig = signals(df, self.s)
            sigs[name] = sig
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
        if self.s.trim_above:
            for name in fresh:
                if name in P and name in latest:
                    self._trim(name, latest[name])
        self._risk_check()
        if fresh and self._can_open():
            held = {n: p["side"] for n, p in P.items()}
            for name, side, score in plan({n: latest[n] for n in fresh}, held, self.markets, self.s):
                self._open(name, side, latest[name], score)
        self._log_equity(now_ms)
        self.save()
        self.write_view(sigs)
        return None

    # ------------------------------------------------------------------------------------------ dashboard
    def _log_equity(self, now_ms: int) -> None:
        day = str(datetime.fromtimestamp(now_ms / 1000, timezone.utc).date())
        log_ = self.state.setdefault("equity_log", {})
        log_[day] = round(float(self.broker.equity()), 2)
        for k in sorted(log_)[:-2000]:
            log_.pop(k)

    def write_view(self, sigs: dict, days: int = 260) -> None:
        """Snapshot for the dashboard (python -m mini_bot.dashboard): account, positions, every market's trend."""
        P = self.state["positions"]
        markets = []
        for name, sig in sigs.items():
            t = sig.tail(days)
            last = t.iloc[-1]
            m = self.markets[name]
            markets.append({
                "name": name, "group": m.group, "score": round(float(last["score"]), 3),
                "long_ok": bool(last["long_ok"]), "short_ok": bool(last["short_ok"] and self.s.allow_short),
                "close": float(last["close"]), "trend_ma": float(last["trend_ma"]), "atr": float(last["atr"]),
                "date": str(last["date"].date()),
                "closes": [round(float(v), 4) for v in t["close"]],
                "ma": [round(float(v), 4) for v in t["trend_ma"]],
                "dates": [str(d.date()) for d in t["date"]],
            })
        positions = []
        for n, p in P.items():
            mark = float(sigs[n]["close"].iat[-1]) if n in sigs else p["entry"]
            positions.append({**{k: p[k] for k in ("side", "lots", "entry", "stop", "risk", "opened")}, "name": n,
                              "mark": mark, "pnl": p["side"] * (mark - p["entry"]) * p["lots"] if self.paper else None,
                              "R": p["side"] * (mark - p["entry"]) / p["risk"] if p["risk"] else 0.0})
        view = {
            "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": self.cfg.mode, "currency": self.cfg.currency, "equity": float(self.broker.equity()),
            "start_equity": self.cfg.paper_start_equity if self.paper else None,
            "peak": self.state["peak"], "halted": self.state["halted"],
            "paused": os.path.exists(os.path.join(self.folder, "STOP")),
            "settings": {"entry": self.s.entry, "allow_short": self.s.allow_short, "max_positions": self.s.max_positions,
                         "risk_pct": self.s.risk_pct, "stop_atr": self.s.stop_atr, "stop_on_close": self.s.stop_on_close},
            "markets": markets, "positions": positions,
            "equity_log": sorted(self.state.get("equity_log", {}).items()),
        }
        tmp = self.view_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(view, fh, default=float)
        os.replace(tmp, self.view_path)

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
            if self.s.stop_on_close:
                c = float(row["close"])
                if (side == 1 and c <= pos["stop"]) or (side == -1 and c >= pos["stop"]):
                    if self.alerts:
                        self._order(f"{'SELL' if side == 1 else 'BUY back'} {pos['lots']:g} {name} in the next session — "
                                    f"it closed at {self._px(c)}, beyond its stop {self._px(pos['stop'])}.")
                    self._close(name, c, "stop")
                    return
                hit = False
            else:
                hit = (side == 1 and row["low"] <= pos["stop"]) or (side == -1 and row["high"] >= pos["stop"])
            if hit:
                fill = min(row["open"], pos["stop"]) if side == 1 else max(row["open"], pos["stop"])
                if self.alerts:
                    self._order(f"CHECK {name}: the price went through your stop {self._px(pos['stop'])} — your GTT "
                                f"stop-loss should have {'sold' if side == 1 else 'bought back'} {pos['lots']:g}. Make sure it filled.")
                self._close(name, float(fill), "stop")
                return
        elif self.broker.position(name, pos.get("ticket")) is None:             # the broker's stop filled
            px = self.broker.last_exit_price(name, pos.get("ticket")) or pos["stop"]
            self._journal(name, pos, px, "stop")
            P.pop(name)
            return
        if should_exit(pos, row):
            if self.alerts:
                self._order(f"{'SELL' if side == 1 else 'BUY back'} {pos['lots']:g} {name} at the next open — the trend has "
                            f"faded. Then delete its GTT stop-loss.")
            self._close(name, float(row["close"]), "trend_faded")
            return
        old = pos["stop"]
        pos["stop"] = float(trail(pos, row, self.s))
        if pos["stop"] != old and self.alerts and not self.s.stop_on_close:
            self._order(f"MOVE the GTT stop-loss of {name} ({pos['lots']:g}) up to trigger {self._px(pos['stop'])} "
                        f"(was {self._px(old)}).")
        elif pos["stop"] != old and self.alerts:
            log.info("%s: stop now %s (judged on the daily close)", name, self._px(pos["stop"]))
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
            lots = self.broker.lots_for(name, risk_money, dist, side, price, self.s)
        else:
            cap = self.broker.equity() * self.s.trim_above if self.s.trim_above else None
            lots = self.broker.lots_for(name, risk_money, dist, side, max_value=cap) if cap else \
                self.broker.lots_for(name, risk_money, dist, side)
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
        if self.alerts and self.s.stop_on_close:
            self._order(f"{'BUY' if side == 1 else 'SELL'} {fill['lots']:g} {name} in the next session (≈ "
                        f"{self.cfg.currency}{fill['lots'] * price:,.0f}). Stop {self._px(stop)} is judged on the daily "
                        f"close — the bot tells you when to sell. Optional safety net: a GTT stop-loss at "
                        f"{self._px(stop - side * 0.05 * price)}. Trend score {score:+.2f}.")
        elif self.alerts:
            self._order(f"{'BUY' if side == 1 else 'SELL'} {fill['lots']:g} {name} at the next open (≈ "
                        f"{self.cfg.currency}{fill['lots'] * price:,.0f}). Then set a GTT stop-loss: "
                        f"{'SELL' if side == 1 else 'BUY'} {fill['lots']:g} at trigger {self._px(stop)}. Trend score {score:+.2f}.")
        else:
            self.notify.send(f"{'BUY' if side == 1 else 'SELL'} {name} {fill['lots']:g} @ {px:.6g} · stop {stop:.6g} "
                             f"({self.s.stop_atr:g} ATR, trails) · trend score {score:+.2f}")

    def _px(self, v: float) -> str:
        return f"{self.cfg.currency}{v:,.2f}"

    def _order(self, text: str) -> None:
        """alerts mode: an order for YOU to place, saved to trend_orders.txt and sent to Telegram."""
        line = f"{datetime.now(timezone.utc).date()}  {text}"
        with open(self.orders_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        self.notify.send("ORDER · " + text)
        log.info("ORDER · %s", text)

    def status(self) -> str:
        """Positions, stops and every market's trend score right now."""
        data = self.loader()
        lines = [f"Trend Portfolio · {self.cfg.mode} · equity {self.cfg.currency}{self.broker.equity():,.2f}"
                 + ("  · HALTED (drawdown limit)" if self.state["halted"] else "")]
        P = self.state["positions"]
        lines.append(f"\nOpen positions ({len(P)}):" if P else "\nNo open positions.")
        for n, p in P.items():
            last = float(data[n]["close"].iat[-1]) if n in data and len(data[n]) else p["entry"]
            r = p["side"] * (last - p["entry"]) / p["risk"] if p["risk"] else 0
            lines.append(f"  {n:14s} {'buy ' if p['side'] == 1 else 'sell'} {p['lots']:g} @ {self._px(p['entry'])}  "
                         f"now {self._px(last)} ({r:+.2f}R)  stop {self._px(p['stop'])}  since {p['opened']}")
        lines.append("\nTrend scores (buy ≥ +{0:.2f} and above the 100-day average):".format(self.s.entry))
        rows = []
        for n, df in data.items():
            if n in self.markets and len(df) > max(self.s.lookbacks) + 30:
                x = signals(df, self.s).iloc[-1]
                rows.append((float(x["score"]), n, bool(x["long_ok"]), bool(x["short_ok"])))
        for sc, n, lo, sh in sorted(rows, reverse=True):
            tag = "BUY zone" if lo else ("SELL zone" if sh and self.s.allow_short else "")
            lines.append(f"  {n:14s} {sc:+.2f}  {tag}")
        return "\n".join(lines)

    def _trim(self, name: str, row) -> None:
        """A winner grew past trim_above + trim_band of the account: sell the part above trim_above."""
        pos, price = self.state["positions"][name], float(row["close"])
        eq = self.broker.equity()
        cut = trim_units(pos["lots"], price, eq, self.s, self.markets[name].lot if self.paper else None)
        if cut <= 0:
            return
        share = pos["lots"] * price / eq * 100
        if self.paper:
            done, px = self.broker.reduce(name, pos.get("ticket"), cut, price)
        else:
            done, px = self.broker.reduce(name, pos.get("ticket"), cut)
        if done <= 0:
            return
        pos.setdefault("lots0", pos["lots"])
        pos["lots"] = round(pos["lots"] - done, 8)
        pos["realized"] = pos.get("realized", 0.0) + pos["side"] * done * (px - pos["entry"])
        msg = (f"TRIM {name}: {'sell' if pos['side'] == 1 else 'buy back'} {done:g} of it ({share:.0f}% of the account, "
               f"your cap is {self.s.trim_above * 100:.0f}%). Keep the other {pos['lots']:g} and its stop.")
        if self.alerts:
            self._order(msg + f" Then change the GTT stop-loss quantity to {pos['lots']:g}.")
        else:
            self.notify.send(msg)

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
    ap.add_argument("--status", action="store_true", help="show positions, stops and trend scores, then exit")
    a = ap.parse_args()
    folder = os.path.dirname(os.path.abspath(a.config))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(folder, "trend_bot.log"))])
    cfg = TrendConfig.load(a.config)
    if a.status:
        print(TrendBot(cfg, folder).status())
        return
    if cfg.mode == "live" and not a.confirm_live:
        raise SystemExit("mode is 'live' (real money). Re-run with --confirm-live if you really mean it.")
    TrendBot(cfg, folder).run_forever()


if __name__ == "__main__":
    main()
