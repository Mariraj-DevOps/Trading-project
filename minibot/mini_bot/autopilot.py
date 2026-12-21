"""Automatic mode: the Copilot places and manages the trades it grants, by the same tested rules.

    "auto": {"enabled": true, "mode": "practice"}             in copilot.json

Practice (the default): paper trades at real prices, recorded in your journal, stops and targets checked on every
finished candle. Run it for weeks before anything else; it is the forward test of the edge.

Live: real orders through your broker. It needs all three: "mode": "live" here, "live": true for that broker, and
starting the app with --auto-live. Then, for each granted trade it:
  * checks your rules on the exact order (position cap, one per market, blocked list, risk, today's guardrails);
  * enters only when the backtest did: in the candle right after the signal (NSE: market hours only);
  * places the entry AND the stop-loss at the broker, so the stop works even if your PC is off;
  * moves the stop up when the plan says so, and closes when the plan says so;
  * before closing, asks the broker whether the position is still open. If its stop already filled, it only
    records that. If it can't tell, it sells nothing and asks you. It never sells what you don't hold.
Anything unexpected on a live order pauses automatic mode and messages you. A file named STOP_AUTO in the folder, or
the Pause button, stops new entries at once (open trades keep their stops at the broker).
Trades you placed yourself are never touched.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime

from .copilot import TF_MS, family
from .desk import DAILY_CLOSE_H, IST

log = logging.getLogger("mini.autopilot")

DEFAULTS = {"enabled": False, "mode": "practice", "max_trades_day": 2, "markets": [], "timeframes": ["1d", "4h"]}


class AutoPilot:
    def __init__(self, app, cfg: dict | None = None, allow_live: bool = False):
        self.app, self.desk = app, app.desk
        c = {**DEFAULTS, **{k: v for k, v in (cfg or {}).items() if not k.startswith("_")}}
        if c["mode"] not in ("practice", "live"):
            raise ValueError('auto.mode must be "practice" or "live"')
        self.enabled = bool(c["enabled"])
        self.wants_live = c["mode"] == "live"
        self.live = self.enabled and self.wants_live and allow_live
        self.max_day = int(c["max_trades_day"])
        self.markets = set(c["markets"] or [])
        self.tfs = set(c["timeframes"] or [])
        self.path = os.path.join(self.desk.folder, "copilot_auto.json")
        self.state = {"paused": False, "acted": {}, "warned": {}, "log": []}
        if os.path.exists(self.path):
            self.state.update(json.load(open(self.path)))

    # ------------------------------------------------------------------------------------------ status
    @property
    def paused(self) -> bool:
        return bool(self.state["paused"]) or os.path.exists(os.path.join(self.desk.folder, "STOP_AUTO"))

    def summary(self) -> dict:
        note = None
        if self.enabled and self.wants_live and not self.live:
            note = "Set to live, but the app wasn't started with --auto-live, so it is trading in practice."
        return {"enabled": self.enabled, "mode": "live" if self.live else "practice", "paused": self.paused,
                "stop_file": os.path.exists(os.path.join(self.desk.folder, "STOP_AUTO")), "note": note,
                "max_trades_day": self.max_day, "log": self.state["log"][-12:][::-1]}

    def set_paused(self, paused: bool) -> None:
        self.state["paused"] = bool(paused)
        self._say("Paused automatic mode. Open trades keep their stops." if paused else "Resumed automatic mode.")
        self._save()

    # ------------------------------------------------------------------------------------------ the loop
    def run(self) -> None:
        """Once after every price update: manage the trades it owns, then (unless paused) enter new ones."""
        if not self.enabled or self.desk.updated is None:
            return
        with self.app.lock:
            for t in [t for t in self.desk.journal() if t["status"] == "open" and t.get("auto")]:
                try:
                    (self._manage_live if t["auto"] == "live" else self._manage_practice)(t)
                except Exception as e:
                    log.exception("managing %s failed", t["market"])
                    self._trouble(f"Couldn't manage {t['market']}: {e}. Check it in your broker app.")
            if not self.paused:
                self._enter()
        self._save()

    def _enter(self) -> None:
        g = self.desk.guard()
        if not g["allowed"]:
            return
        today = g["date"]
        mine_today = sum(1 for t in self.desk.journal() if t.get("auto") and t["opened"][:10] == today)
        room = min(self.max_day - mine_today, self.desk.rules.max_trades_day - g["trades_today"])
        if room <= 0:
            return
        board = self.desk.board()
        held = {t["market"] for t in board["open"]}
        fams, now = set(), self.desk.clock()
        for r in board["rows"]:
            if room <= 0:
                break
            if r["permission"] != "TRADE" or not r["plan"] or r["market"] in held:
                continue
            if (self.markets and r["market"] not in self.markets) or (self.tfs and r["tf"] not in self.tfs):
                continue
            fam = family(r["group"])
            p = r["plan"]
            key = f"{r['market']}|{r['tf']}|{p['setup']}|{r['bar_time']}"
            if fam in fams or key in self.state["acted"] or not self.entry_window(r, now):
                continue
            self.state["acted"][key] = now
            if self._open(r, p):
                room -= 1
                fams.add(fam)
                held.add(r["market"])
        cutoff = now - 30 * 86_400_000
        self.state["acted"] = {k: v for k, v in self.state["acted"].items() if v >= cutoff}

    def entry_window(self, r: dict, now: int) -> bool:
        """Enter only when the backtest did: in the candle right after the signal. NSE: during market hours."""
        fam = family(r["group"])
        close = r["bar_time"] + (DAILY_CLOSE_H[fam] * 3_600_000 if r["tf"] == "1d" else TF_MS[r["tf"]])
        if fam == "india":
            t = datetime.fromtimestamp(now / 1000, IST)
            return t.weekday() < 5 and (9, 20) <= (t.hour, t.minute) <= (15, 15) and now > close
        return 0 <= now - close <= TF_MS[r["tf"]] / 2

    def _open(self, r: dict, p: dict) -> bool:
        b = self.desk.broker_for(r["market"])
        base = {"market": r["market"], "tf": r["tf"], "setup": p["setup"], "side": p["side"], "qty": p["qty"],
                "entry": p["entry"], "stop": p["stop"], "target": p.get("target"), "permission": "TRADE"}
        name = f"{'Buy' if p['side'] == 1 else 'Sell short'} {p['qty']:g} {r['market']}"
        if self.live and b.live:
            t = self.desk.order_ticket(base)
            checks = self.desk.order_checks(t)
            if checks:
                self._say(f"Skipped {name}: " + " ".join(checks))
                return False
            try:
                out = self.app.place({**base, "confirm": True, "record": True, "auto": "live",
                                      "fingerprint": self.desk.fingerprint(t, b.key)})
            except Exception as e:
                self._trouble(f"{name} at {b.title} was not placed: {e}. Automatic mode is paused; check {b.title} "
                              "for any part that did go through.")
                return False
            if not out.get("trade"):
                self._trouble(f"{name} at {b.title} didn't fully go through: "
                              + "; ".join(f"{x['what']}: {'done' if x['ok'] else x.get('error')}"
                                          for x in out["placed"].get("results", []))
                              + ". Automatic mode is paused. Check the position and its stop in the app now.")
                return False
            tr = out["trade"]
            self._say(f"LIVE {name} at {b.title}, filled near {tr['entry']:g}, stop {tr['stop']:g} placed at the broker"
                      + (f", target {tr['target']:g}" if tr.get("target") else "") + ".")
            return True
        if self.live:
            return False                     # this market's broker can't send orders: the TRADE alert asks you
        lp = self.desk.last_price(r["market"])
        price = lp[0] if lp else p["entry"]
        shift = price - p["entry"]                       # keep the plan's distances from today's price
        px = self.desk._px
        rec = {**base, "entry": px(price), "stop": px(p["stop"] + shift),
               "target": px(p["target"] + shift) if p.get("target") else None}
        checks = self.desk.order_checks(self.desk.order_ticket(rec))
        if checks:
            self._say(f"Skipped (practice) {name}: " + " ".join(checks))
            return False
        tr = self.desk.open_trade({**rec, "auto": "practice", "broker": "practice"})
        self.desk.update_trade(tr["id"], checked_ts=lp[1] if lp else self.desk.clock())
        self._say(f"Practice: {name} at {price:g}, stop {rec['stop']:g}"
                  + (f", target {rec['target']:g}" if rec["target"] else "") + ".")
        return True

    # ------------------------------------------------------------------------------------------ managing
    def _manage_practice(self, t: dict) -> None:
        key = (t["market"], t["tf"])
        if key not in self.desk.feats:
            return
        x = self.desk.feats[key]
        side, since = t["side"], int(t.get("checked_ts") or 0)
        new = x[x["ts"] + TF_MS[t["tf"]] > since] if since else x.iloc[0:0]
        for _, bar in new.iterrows():                       # each finished candle since the last look
            if (side == 1 and bar["low"] <= t["stop"]) or (side == -1 and bar["high"] >= t["stop"]):
                fill = min(bar["open"], t["stop"]) if side == 1 else max(bar["open"], t["stop"])
                return self._close_practice(t, float(fill), "stop")
            if t.get("target") and ((side == 1 and bar["high"] >= t["target"]) or (side == -1 and bar["low"] <= t["target"])):
                fill = max(bar["open"], t["target"]) if side == 1 else min(bar["open"], t["target"])
                return self._close_practice(t, float(fill), "target")
        if len(new):
            self.desk.update_trade(t["id"], checked_ts=int(new["ts"].iat[-1]) + TF_MS[t["tf"]])
        m = self.desk.manage(t)
        if m["action"] in ("EXIT", "TAKE PROFIT"):
            self._close_practice(t, float(m["price"]), m["advice"][0])
        elif m["action"] == "TIGHTEN":
            self.desk.move_stop(t["id"], float(m["new_stop"]))
            self._say(f"Practice: moved the stop of {t['market']} to {m['new_stop']:g}.")

    def _close_practice(self, t: dict, price: float, why: str) -> None:
        c = self.desk.close_trade(t["id"], price, f"auto practice: {why}")
        self._say(f"Practice: closed {t['market']} at {price:g} ({c.get('R', 0):+.2f}R). {why}")

    def _manage_live(self, t: dict) -> None:
        b = self.desk.brokers.get(t.get("broker") or "manual")
        if not b:
            return
        held = b.still_open(t)
        m = self.desk.manage(t)
        if held is False:                                    # the broker's stop (or target) already filled
            px = t["target"] if t.get("target") and t["side"] * (float(m.get("price", t["stop"])) - t["target"]) >= 0 \
                else t["stop"]
            self.desk.close_trade(t["id"], float(px), "filled at the broker")
            self._say(f"{t['market']}: your {'target' if px == t.get('target') else 'stop'} filled at {b.title}. "
                      f"Recorded at {px:g}; check the exact fill price in the {b.title} app.")
            return
        if not self.live:
            return                                           # started without --auto-live: watch, but send nothing
        if m["action"] in ("EXIT", "TAKE PROFIT"):
            if held is not True:
                return self._warn_once(t, f"{t['market']} should be closed ({m['advice'][0]}) but {b.title} couldn't "
                                          "confirm the position is still open, so nothing was sold. Close it yourself.")
            res = b.close(t)
            c = self.desk.close_trade(t["id"], float(m["price"]), f"auto: {m['advice'][0]}")
            self._say(f"LIVE closed {t['market']} at {b.title} near {m['price']:g} ({c.get('R', 0):+.2f}R). "
                      f"{res.get('what', '')}")
        elif m["action"] == "TIGHTEN" and held is True:
            new = float(m["new_stop"])
            if t["side"] * (new - t["stop"]) <= 0:
                return                                       # stops only tighten
            sent = b.move_stop(t, new)
            self.desk.move_stop(t["id"], new)
            if sent.get("stop_id"):
                self.desk.update_ids(t["id"], {"stop_id": sent["stop_id"]})
            self._say(f"LIVE moved the stop of {t['market']} at {b.title} to {new:g}.")

    # ------------------------------------------------------------------------------------------ messages
    def _say(self, text: str) -> None:
        log.info("auto: %s", text)
        self.state["log"] = (self.state["log"] + [{"time": self.desk.clock(), "text": text}])[-200:]
        self.app.notify.send("AUTO · " + text)

    def _warn_once(self, t: dict, text: str) -> None:
        k = f"{t['id']}|{text[:40]}"
        if k not in self.state["warned"]:
            self.state["warned"][k] = self.desk.clock()
            self._say(text)

    def _trouble(self, text: str) -> None:
        if self.live:
            self.state["paused"] = True
        self._say(text)

    def _save(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.state, fh)
        os.replace(tmp, self.path)
