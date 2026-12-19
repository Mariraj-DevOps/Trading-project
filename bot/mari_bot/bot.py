"""Mari Bot — runs the Pilot rules on closed 15m / 1h / 4h candles and trades them.

    python -m mari_bot.bot --config config.json                 # paper or testnet
    python -m mari_bot.bot --config config.json --confirm-live  # real money (mode "live" in config)

Safety rules built in:
  * one position per coin; max_open_positions overall
  * risk_pct of the account per trade, sized from the stop distance
  * daily loss limit -> no new trades until the next UTC day
  * a file named STOP in the bot folder  -> no new trades (open ones are still managed)
  * a file named CLOSEALL in the bot folder -> closes everything and exits
  * signals older than a quarter candle are ignored (e.g. after a restart)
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

from . import data
from .broker import LiveBroker, PaperBroker
from .notify import Notifier
from .strategy import HTF_FOR, TF_MS, Params, Trade, htf_bias, manage, prepare, run

log = logging.getLogger("mari.bot")

ALLOWED_TF = {"15m", "30m", "1h", "2h", "4h"}   # day trading (15m-1h) and swing (4h); nothing faster


@dataclass
class Config:
    mode: str = "paper"                      # paper | testnet | live
    exchange: str = "binance"
    market_type: str = "spot"                # spot (long only) | future (long + short)
    quote: str = "USDT"
    symbols: list = field(default_factory=lambda: ["BTC/USDT", "ETH/USDT"])
    timeframes: list = field(default_factory=lambda: ["1h", "4h"])
    risk_pct: float = 1.0
    max_open_positions: int = 2
    max_daily_loss_pct: float = 3.0
    max_position_pct: float = 100.0          # cap on position value as % of account (x leverage)
    leverage: int = 1
    paper_start_equity: float = 1000.0
    fee_pct: float = 0.05
    poll_seconds: int = 20
    history_candles: int = 600
    strategy: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path) as f:
            raw = json.load(f)
        raw = {k: v for k, v in raw.items() if not k.startswith("_")}   # "_comment" keys are notes
        cfg = cls(**raw)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.mode not in ("paper", "testnet", "live"):
            raise ValueError("mode must be paper, testnet or live")
        if self.market_type not in ("spot", "future"):
            raise ValueError("market_type must be spot or future")
        bad = [tf for tf in self.timeframes if tf not in ALLOWED_TF]
        if bad:
            raise ValueError(f"timeframes {bad} not allowed; use {sorted(ALLOWED_TF)}")
        if not 0 < self.risk_pct <= 5:
            raise ValueError("risk_pct must be between 0 and 5")
        Params.from_dict(self.strategy)


class Bot:
    def __init__(self, cfg: Config, exchange, broker, folder: str = ".", notifier: Notifier | None = None, clock=None):
        self.cfg = cfg
        self.ex = exchange
        self.broker = broker
        self.folder = folder
        self.notify = notifier or Notifier()
        self.clock = clock or (lambda: exchange.milliseconds())
        self.p = Params.from_dict(cfg.strategy)
        if cfg.market_type == "spot" and cfg.mode != "paper":
            self.p.allow_short = False
        self.state_path = os.path.join(folder, "state.json")
        self.journal_path = os.path.join(folder, "trades.csv")
        self.state = {"positions": {}, "last_seen": {}, "day": None, "day_start_equity": None, "halted": False}
        self._load()

    # ------------------------------------------------------------------------------------------------ state
    def _load(self) -> None:
        if os.path.exists(self.state_path):
            with open(self.state_path) as f:
                self.state.update(json.load(f))
            self.broker.load(self.state.get("broker"))

    def save(self) -> None:
        self.state["broker"] = self.broker.dump()
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp, self.state_path)

    def _journal(self, sym: str, tf: str, pos: dict, t: Trade, fill: float) -> None:
        new = not os.path.exists(self.journal_path)
        with open(self.journal_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["closed_utc", "symbol", "tf", "side", "qty", "entry", "exit", "initial_risk", "R", "reason"])
            r = (fill - pos["fill"]) * t.side / t.risk
            w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), sym, tf, "long" if t.side == 1 else "short",
                        pos["qty"], pos["fill"], fill, t.risk, round(r, 2), t.reason])

    # ------------------------------------------------------------------------------------------------ main loop
    def run_forever(self) -> None:
        self.notify.send(f"Mari bot started · mode {self.cfg.mode} · {', '.join(self.cfg.symbols)} · {', '.join(self.cfg.timeframes)}")
        while True:
            try:
                if self.cycle() == "exit":
                    return
            except Exception as e:
                log.exception("cycle failed: %s", e)
            time.sleep(self.cfg.poll_seconds)

    def cycle(self) -> str | None:
        if os.path.exists(os.path.join(self.folder, "CLOSEALL")):
            for sym in list(self.state["positions"]):
                self._exit(sym, None, "manual_closeall")
            self.save()
            self.notify.send("CLOSEALL file found: all positions closed, bot stopped.")
            return "exit"
        self._roll_day()
        for sym in self.cfg.symbols:
            for tf in self.cfg.timeframes:
                self.process(sym, tf)
        self._watch_stops()
        self.save()
        return None

    def _roll_day(self) -> None:
        today = datetime.fromtimestamp(self.clock() / 1000, timezone.utc).date().isoformat()
        eq = self.broker.equity()
        if self.state["day"] != today:
            self.state.update(day=today, day_start_equity=eq, halted=False)
        start = self.state["day_start_equity"] or eq
        if not self.state["halted"] and eq <= start * (1 - self.cfg.max_daily_loss_pct / 100):
            self.state["halted"] = True
            self.notify.send(f"Daily loss limit hit ({eq:.2f} vs {start:.2f} at day start). No new trades until tomorrow (UTC).")

    def can_open(self) -> bool:
        return (not self.state["halted"]
                and not os.path.exists(os.path.join(self.folder, "STOP"))
                and len(self.state["positions"]) < self.cfg.max_open_positions)

    # ------------------------------------------------------------------------------------------------ per candle
    def process(self, sym: str, tf: str) -> None:
        key = f"{sym}|{tf}"
        ltf = data.fetch_recent(self.ex, sym, tf, self.cfg.history_candles)
        if len(ltf) < self.p.slow + 2:
            log.warning("%s: only %d closed candles, need more history", key, len(ltf))
            return
        last_ts = int(ltf["ts"].iloc[-1])
        if self.state["last_seen"].get(key) == last_ts:
            return                                    # no new closed candle yet
        self.state["last_seen"][key] = last_ts

        htf = data.fetch_recent(self.ex, sym, HTF_FOR[tf], 300)
        prepared = prepare(ltf, self.p, htf_bias(ltf, tf, htf, HTF_FOR[tf], self.p.htf_ema))
        pilot = run(prepared, self.p)
        bar = prepared.iloc[-1].to_dict()

        pos = self.state["positions"].get(sym)
        if pos and pos["tf"] == tf:
            self._manage(sym, pos, bar)
        elif not pos and pilot.last_signal is not None:
            age = self.clock() - (last_ts + TF_MS[tf])
            if age > TF_MS[tf] / 4:
                log.info("%s: signal on a candle that closed %.0f min ago, too old, skipped", key, age / 60000)
            elif self.can_open():
                self._enter(sym, tf, pilot.last_signal)
            else:
                log.info("%s: signal skipped (limit, STOP file or daily loss halt)", key)

    def _enter(self, sym: str, tf: str, sig: Trade) -> None:
        if sig.side == -1 and not self.p.allow_short:
            return
        equity = self.broker.equity()
        price = self.broker.price(sym)
        qty = equity * self.cfg.risk_pct / 100 / sig.risk
        lev = self.cfg.leverage if self.cfg.market_type == "future" else 1
        qty = min(qty, equity * lev * self.cfg.max_position_pct / 100 / price)
        qty = self.broker.round_qty(sym, qty)
        if qty <= 0 or qty < self.broker.min_qty(sym):
            self.notify.send(f"{sym} {tf}: signal but size {qty} is below the exchange minimum; account too small for this risk.")
            return
        fill, stop_id = self.broker.open(sym, sig.side, qty, sig.stop)
        self.state["positions"][sym] = {"tf": tf, "qty": qty, "fill": fill, "stop_id": stop_id, "trade": sig.to_dict()}
        self.save()
        self.notify.send(f"{'BUY' if sig.side == 1 else 'SELL'} {sym} {tf} · qty {qty} @ {fill:.6g}\n"
                         f"Stop {sig.stop:.6g} · TP {sig.t1:.6g} / {sig.t2:.6g} / {sig.t3:.6g}")

    def _manage(self, sym: str, pos: dict, bar: dict) -> None:
        t = Trade.from_dict(pos["trade"])
        if not self.broker.is_open(sym):
            t.reason = "exchange_stop"
            self._finish(sym, pos, t, t.stop)
            return
        old_stop = t.stop
        px, reason, events = manage(t, bar, self.p)
        for e in events:
            self.notify.send(f"{sym}: {e.upper()} reached ✓")
        if px is not None:
            t.reason = reason
            pos["trade"] = t.to_dict()
            self._exit(sym, t, reason)
            return
        if t.stop != old_stop:
            pos["stop_id"] = self.broker.move_stop(sym, t.side, pos["qty"], t.stop, pos.get("stop_id"))
            log.info("%s: stop moved %.6g -> %.6g", sym, old_stop, t.stop)
        pos["trade"] = t.to_dict()

    def _watch_stops(self) -> None:
        """Between candles: if price is through the stop, close now (covers spot, where there is no exchange stop)."""
        for sym, pos in list(self.state["positions"].items()):
            t = Trade.from_dict(pos["trade"])
            if not self.broker.is_open(sym):
                t.reason = "exchange_stop"
                self._finish(sym, pos, t, t.stop)
                continue
            price = self.broker.price(sym)
            if (t.side == 1 and price <= t.stop) or (t.side == -1 and price >= t.stop):
                self._exit(sym, t, "stop")

    def _exit(self, sym: str, t: Trade | None, reason: str) -> None:
        pos = self.state["positions"][sym]
        t = t or Trade.from_dict(pos["trade"])
        t.reason = reason
        fill = self.broker.close(sym, t.side, pos["qty"], pos.get("stop_id"))
        self._finish(sym, pos, t, fill)

    def _finish(self, sym: str, pos: dict, t: Trade, fill: float) -> None:
        self._journal(sym, pos["tf"], pos, t, fill)
        r = (fill - pos["fill"]) * t.side / t.risk
        self.state["positions"].pop(sym, None)
        self.save()
        self.notify.send(f"CLOSED {sym} {pos['tf']} @ {fill:.6g} · {r:+.2f}R · {t.reason}")


# ---------------------------------------------------------------------------------------------------- startup
def make_exchange(cfg: Config):
    import ccxt
    opts = {"enableRateLimit": True, "options": {"defaultType": "future" if cfg.market_type == "future" else "spot"}}
    if cfg.mode in ("testnet", "live"):
        key, secret = os.environ.get("MARI_API_KEY"), os.environ.get("MARI_API_SECRET")
        if not (key and secret):
            raise SystemExit("Set MARI_API_KEY and MARI_API_SECRET (see README). Never put keys in config.json.")
        opts.update(apiKey=key, secret=secret)
        if os.environ.get("MARI_API_PASSWORD"):
            opts["password"] = os.environ["MARI_API_PASSWORD"]
    ex = getattr(ccxt, cfg.exchange)(opts)
    if cfg.mode == "testnet":
        ex.set_sandbox_mode(True)
    ex.load_markets()
    return ex


def main() -> None:
    ap = argparse.ArgumentParser(description="Mari trading bot")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--confirm-live", action="store_true", help="required when mode is live")
    a = ap.parse_args()

    folder = os.path.dirname(os.path.abspath(a.config))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(folder, "bot.log"))])
    cfg = Config.load(a.config)
    if cfg.mode == "live" and not a.confirm_live:
        raise SystemExit("mode is 'live' (real money). Re-run with --confirm-live if you really mean it.")

    ex = make_exchange(cfg)
    if cfg.mode == "paper":
        broker = PaperBroker(ex, cfg.paper_start_equity, cfg.fee_pct)
    else:
        broker = LiveBroker(ex, cfg.market_type, cfg.quote, cfg.leverage)
    Bot(cfg, ex, broker, folder).run_forever()


if __name__ == "__main__":
    main()
