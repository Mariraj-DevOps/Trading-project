"""Mini Bot — trades on closed 15m / 1h / 4h candles using the full brain:
indicators + futures market intel (funding, open interest, positioning, taker flow) + BTC as market leader
+ six expert strategies + regime detection + one prediction model per timeframe that learns from many coins
+ daily news mood.

    python -m mini_bot.bot --config config.json                 # paper or testnet
    python -m mini_bot.bot --config config.json --confirm-live  # real money (mode "live" in config)

Every trade has a stop, a target and a time limit. Safety rules:
  * risk_pct of the account per trade, sized from the stop distance; one position per coin; max_open_positions
  * daily loss limit -> no new trades until the next UTC day
  * file STOP in the bot folder -> no new trades;  file CLOSEALL -> close everything and exit
  * signals older than a quarter candle are ignored (e.g. after a restart)
  * the model is retrained every `retrain_hours` on fresh history of your coins + `train_coins`
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import data
from .backtest import DEFAULT_DAYS
from .brain import Settings, decide
from .broker import LiveBroker, PaperBroker
from .engine import train_pooled
from .indicators import TF_MS, WARMUP
from .market import Market, symbol_for
from .news import Mood, fear_greed_history, fetch_headlines, mood_for
from .notify import Notifier

warnings.filterwarnings("ignore")
log = logging.getLogger("mini.bot")

ALLOWED_TF = {"15m", "30m", "1h", "2h", "4h"}   # day trading and swing only; nothing faster


@dataclass
class Config:
    mode: str = "paper"                      # paper | testnet | live
    exchange: str = "binance"
    market_type: str = "spot"                # spot (buys only) | future (buys + sells)
    quote: str = "USDT"
    symbols: list = field(default_factory=lambda: ["BTC/USDT", "ETH/USDT"])
    timeframes: list = field(default_factory=lambda: ["1h", "4h"])
    risk_pct: float = 1.0
    max_open_positions: int = 2
    max_daily_loss_pct: float = 3.0
    max_position_pct: float = 100.0
    leverage: int = 1
    paper_start_equity: float = 1000.0
    poll_seconds: int = 20
    retrain_hours: float = 24.0
    use_news: bool = True
    use_fear_greed: bool = True
    use_futures_intel: bool = False          # funding, open interest, positioning, taker flow + BTC as leader
    use_archive: bool = True                 # Binance only: years of history from data.binance.vision
    train_coins: list = field(default_factory=list)    # extra coins the model learns from, e.g. ["SOL", "XRP"]
    history_days: dict = field(default_factory=dict)   # e.g. {"15m": 180}; defaults per timeframe otherwise
    settings: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path) as fh:
            raw = json.load(fh)
        cfg = cls(**{k: v for k, v in raw.items() if not k.startswith("_")})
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
        Settings.from_dict(self.settings)


class Bot:
    def __init__(self, cfg: Config, exchange, broker, folder: str = ".", notifier: Notifier | None = None,
                 headline_source=fetch_headlines, fng_source=fear_greed_history, market: Market | None = None):
        self.cfg, self.ex, self.broker, self.folder = cfg, exchange, broker, folder
        self.market = market or Market(exchange, cfg.exchange, cfg.market_type, cfg.quote,
                                       cfg.use_futures_intel, cfg.use_archive)
        self.notify = notifier or Notifier()
        self.s = Settings.from_dict(cfg.settings)
        if cfg.market_type == "spot" and cfg.mode != "paper":
            self.s.allow_short = False
        self.headline_source, self.fng_source = headline_source, fng_source
        self.models: dict[str, tuple] = {}            # timeframe -> (predictor, trained_at_ms, {coin: skill})
        self._news = (0, [])
        self._fng = (0, None)
        self.state_path = os.path.join(folder, "state.json")
        self.journal_path = os.path.join(folder, "trades.csv")
        self.state = {"positions": {}, "last_seen": {}, "day": None, "day_start_equity": None, "halted": False}
        if os.path.exists(self.state_path):
            with open(self.state_path) as fh:
                self.state.update(json.load(fh))
            self.broker.load(self.state.get("broker"))

    def now(self) -> int:
        return int(self.ex.milliseconds())

    # ------------------------------------------------------------------------------------------- persistence
    def save(self) -> None:
        self.state["broker"] = self.broker.dump()
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.state, fh, indent=2)
        os.replace(tmp, self.state_path)

    def _journal(self, sym: str, pos: dict, fill: float, reason: str, r: float) -> None:
        new = not os.path.exists(self.journal_path)
        with open(self.journal_path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["closed_utc", "symbol", "tf", "side", "qty", "entry", "exit", "stop", "target", "R",
                            "reason", "p_win", "vote", "regime"])
            w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), sym, pos["tf"],
                        "buy" if pos["side"] == 1 else "sell", pos["qty"], pos["fill"], fill, pos["stop"],
                        pos["target"], round(r, 2), reason, pos.get("p_win"), pos.get("vote"), pos.get("regime")])

    # ------------------------------------------------------------------------------------------- data caches
    def fear_greed(self):
        if self.cfg.use_fear_greed and self.now() - self._fng[0] > 6 * 3_600_000:
            self._fng = (self.now(), self.fng_source())
        return self._fng[1]

    def mood(self, sym: str) -> Mood | None:
        if not self.cfg.use_news:
            return None
        if self.now() - self._news[0] > 15 * 60_000:
            self._news = (self.now(), self.headline_source())
        return mood_for(sym, self._news[1], now=self.now() / 1000)

    def training_coins(self) -> list:
        extra = [symbol_for(c, self.cfg.quote, self.cfg.market_type) for c in self.cfg.train_coins]
        return list(dict.fromkeys(self.cfg.symbols + extra))

    def model(self, tf: str):
        """(predictor, trained_at, {coin: (buy AUC, sell AUC)}) for a timeframe — one model learns from every
        training coin; retrained every retrain_hours."""
        m = self.models.get(tf)
        if m and self.now() - m[1] < self.cfg.retrain_hours * 3_600_000:
            return m
        days = self.cfg.history_days.get(tf, DEFAULT_DAYS[tf])
        frames = self.market.history_frames(self.training_coins(), tf, days, self.fear_greed())
        frames = {k: f for k, f in frames.items() if len(f) >= WARMUP + 500}
        targets = [s for s in self.cfg.symbols if s in frames]
        if not targets:
            log.warning("%s: not enough history to train", tf)
            return None
        pred, skill = train_pooled(frames, self.s, targets)
        self.models[tf] = (pred, self.now(), skill)
        log.info("%s: model trained on %d rows from %d coins · %s", tf, pred.trained_rows, len(frames),
                 " · ".join(f"{k} skill buy {a:.2f} sell {b:.2f}" for k, (a, b) in skill.items()))
        return self.models[tf]

    # ------------------------------------------------------------------------------------------- main loop
    def run_forever(self) -> None:
        self.notify.send(f"Mini Bot started · {self.cfg.mode} · {', '.join(self.cfg.symbols)} · {', '.join(self.cfg.timeframes)}")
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
                self._close(sym, "manual_closeall")
            self.save()
            self.notify.send("CLOSEALL file found: all positions closed, Mini Bot stopped.")
            return "exit"
        self._roll_day()
        self._watch()
        for sym in self.cfg.symbols:
            for tf in self.cfg.timeframes:
                self.process(sym, tf)
        self.save()
        return None

    def _roll_day(self) -> None:
        today = datetime.fromtimestamp(self.now() / 1000, timezone.utc).date().isoformat()
        eq = self.broker.equity()
        if self.state["day"] != today:
            self.state.update(day=today, day_start_equity=eq, halted=False)
        start = self.state["day_start_equity"] or eq
        if not self.state["halted"] and eq <= start * (1 - self.cfg.max_daily_loss_pct / 100):
            self.state["halted"] = True
            self.notify.send(f"Daily loss limit hit ({eq:.2f} vs {start:.2f}). No new trades until tomorrow (UTC).")

    def can_open(self) -> bool:
        return (not self.state["halted"] and not os.path.exists(os.path.join(self.folder, "STOP"))
                and len(self.state["positions"]) < self.cfg.max_open_positions)

    def process(self, sym: str, tf: str) -> None:
        key = f"{sym}|{tf}"
        recent = self.market.recent(sym, tf, 600)
        if len(recent) < WARMUP + 2:
            return
        last_ts = int(recent["ts"].iat[-1])
        if self.state["last_seen"].get(key) == last_ts:
            return
        self.state["last_seen"][key] = last_ts
        if sym in self.state["positions"]:
            return                                             # one position per coin; exits handled in _watch
        age = self.now() - (last_ts + TF_MS[tf])
        if age > TF_MS[tf] / 4:
            return                                             # stale candle (e.g. just restarted)
        m = self.model(tf)
        if m is None or sym not in m[2]:
            return
        pred, (sk_l, sk_s) = m[0], m[2][sym]
        f = self.market.live_frame(sym, tf, self.fear_greed(), candles=recent)
        pl, ps = pred.predict(f.iloc[[-1]])
        d = decide(f.iloc[-1], float(pl[0]), float(ps[0]), self.s, self.mood(sym), sk_l, sk_s)
        log.info("%s: %s · p(buy) %.2f p(sell) %.2f vote %+.2f %s · %s", key, d.action, d.p_long, d.p_short,
                 d.vote, d.regime, "; ".join(d.reasons))
        if d.action != "WAIT" and self.can_open():
            self._open(sym, tf, d, last_ts)

    def _open(self, sym: str, tf: str, d, candle_ts: int) -> None:
        equity, price = self.broker.equity(), self.broker.price(sym)
        risk = abs(d.price - d.stop)
        lev = self.cfg.leverage if self.cfg.market_type == "future" else 1
        qty = min(equity * self.cfg.risk_pct / 100 / risk, equity * lev * self.cfg.max_position_pct / 100 / price)
        qty = self.broker.round_qty(sym, qty)
        if qty <= 0 or qty < self.broker.min_qty(sym):
            self.notify.send(f"{sym} {tf}: {d.action} signal but size {qty} is below the exchange minimum.")
            return
        fill, ids = self.broker.open(sym, d.side, qty, d.stop, d.target)
        self.state["positions"][sym] = {
            "tf": tf, "side": d.side, "qty": qty, "fill": fill, "stop": d.stop, "target": d.target, "risk": risk,
            "order_ids": ids, "deadline": candle_ts + TF_MS[tf] * (1 + self.s.horizon),
            "p_win": round(d.p_long if d.side == 1 else d.p_short, 3), "vote": round(d.vote, 2), "regime": d.regime,
        }
        self.save()
        self.notify.send(f"{d.action} {sym} {tf} · qty {qty} @ {fill:.6g}\nstop {d.stop:.6g} · target {d.target:.6g}\n{d.reasons[0]}")

    def _watch(self) -> None:
        """Every cycle: stop, target and time limit for each open position."""
        for sym, pos in list(self.state["positions"].items()):
            side = pos["side"]
            if not self.broker.is_open(sym):                 # an exchange-side stop or target already filled
                price = self.broker.price(sym)
                hit_target = abs(price - pos["target"]) < abs(price - pos["stop"])
                self.broker.cancel(sym, pos.get("order_ids"))
                self._finish(sym, pos, pos["target"] if hit_target else pos["stop"], "exchange_" + ("target" if hit_target else "stop"))
                continue
            price = self.broker.price(sym)
            if (side == 1 and price <= pos["stop"]) or (side == -1 and price >= pos["stop"]):
                self._close(sym, "stop")
            elif (side == 1 and price >= pos["target"]) or (side == -1 and price <= pos["target"]):
                self._close(sym, "target")
            elif self.now() >= pos["deadline"]:
                self._close(sym, "time_limit")

    def _close(self, sym: str, reason: str) -> None:
        pos = self.state["positions"][sym]
        fill = self.broker.close(sym, pos["side"], pos["qty"], pos.get("order_ids"))
        self._finish(sym, pos, fill, reason)

    def _finish(self, sym: str, pos: dict, fill: float, reason: str) -> None:
        r = (fill - pos["fill"]) * pos["side"] / pos["risk"]
        self._journal(sym, pos, fill, reason, r)
        self.state["positions"].pop(sym, None)
        self.save()
        self.notify.send(f"CLOSED {sym} {pos['tf']} @ {fill:.6g} · {r:+.2f}R · {reason}")


# ------------------------------------------------------------------------------------------------- startup
def make_exchange(cfg: Config):
    import ccxt
    opts = {"enableRateLimit": True, "options": {"defaultType": "future" if cfg.market_type == "future" else "spot"}}
    if cfg.mode in ("testnet", "live"):
        key, secret = os.environ.get("MINI_API_KEY"), os.environ.get("MINI_API_SECRET")
        if not (key and secret):
            raise SystemExit("Set MINI_API_KEY and MINI_API_SECRET (see README). Never put keys in config.json.")
        opts.update(apiKey=key, secret=secret)
        if os.environ.get("MINI_API_PASSWORD"):
            opts["password"] = os.environ["MINI_API_PASSWORD"]
    ex = getattr(ccxt, cfg.exchange)(opts)
    if cfg.mode == "testnet":
        ex.set_sandbox_mode(True)
    ex.load_markets()
    return ex


def main() -> None:
    ap = argparse.ArgumentParser(description="Mini Bot")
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
    s = Settings.from_dict(cfg.settings)
    broker = (PaperBroker(ex, cfg.paper_start_equity, s.fee_pct, s.slippage_pct) if cfg.mode == "paper"
              else LiveBroker(ex, cfg.market_type, cfg.quote, cfg.leverage))
    Bot(cfg, ex, broker, folder).run_forever()


if __name__ == "__main__":
    main()
