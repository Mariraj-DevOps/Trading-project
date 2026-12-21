"""Trade Copilot — the desk: today's board, trade plans, managing open trades, guardrails, journal and coach.

Nothing here places orders. It grants or refuses PERMISSION and tells you exactly what to do; you act in your broker.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .brokers import make_brokers
from .copilot import (SETUPS, TF_MS, CopilotConfig, Rules, edge_stats, family, features, load_all, outcomes, verdict)

IST = timezone(timedelta(hours=5, minutes=30))
# when a daily candle is complete, hours after its 00:00 UTC stamp (NSE closes 10:00 UTC, US/EU CFDs ≈ 21:00 UTC)
DAILY_CLOSE_H = {"india": 10.25, "global": 22.0, "crypto": 24.0}
TF_WORDS = {"15m": "15-minute", "1h": "1-hour", "4h": "4-hour", "1d": "daily"}


def now_ms() -> int:
    return int(time.time() * 1000)


class Desk:
    def __init__(self, cfg: CopilotConfig, folder: str = ".", loader=None, clock=now_ms):
        self.cfg, self.folder, self.clock = cfg, folder, clock
        self.rules = Rules.from_dict(cfg.rules)
        self.specs = cfg.specs()
        self.loader = loader or (lambda: load_all(cfg))
        self.journal_path = os.path.join(folder, cfg.journal)
        self.brokers = make_brokers(cfg.brokers)
        self.frames: dict = {}
        self.feats: dict = {}
        self.pools: dict = {}
        self.updated: int | None = None

    # ------------------------------------------------------------------------------------------ data
    def refresh(self) -> None:
        """Reload candles, drop unfinished ones, and re-measure every setup on all history."""
        frames = self.loader()
        now = self.clock()
        self.frames, self.feats, pools = {}, {}, {}
        for (name, tf), df in frames.items():
            sp = self.specs[name]
            close_after = DAILY_CLOSE_H[family(sp["group"])] * 3_600_000 if tf == "1d" else TF_MS[tf]
            df = df[df["ts"] + close_after <= now].reset_index(drop=True)      # only finished candles
            if len(df) < 300:
                continue
            x = features(df)
            self.frames[(name, tf)], self.feats[(name, tf)] = df, x
            for key, st in SETUPS.items():
                for t in outcomes(x, st, sp["cost_pct"], sp["swap_pct_year"], tf, sp["allow_short"]):
                    t["market"] = name
                    pools.setdefault((family(sp["group"]), tf, key), []).append(t)
        for v in pools.values():
            v.sort(key=lambda t: t["exit_ts"])
        self.pools = pools
        self.updated = now

    # ------------------------------------------------------------------------------------------ helpers
    def _px(self, v: float) -> float:
        a = abs(v)
        return round(v, 2) if a >= 100 else (round(v, 4) if a >= 1 else float(f"{v:.4g}"))

    def rate(self, name: str) -> float:
        """Account currency per 1 unit of the market's price currency (₹ account, BTC priced in USD → about 85)."""
        q = self.specs[name]["quote"]
        if q == self.cfg.account_ccy:
            return 1.0
        if q not in self.cfg.fx:
            raise ValueError(f"{name} is priced in {q}: add \"{q}\" to fx in your config (1 {q} = how many {self.cfg.account_ccy})")
        return float(self.cfg.fx[q])

    def _size(self, name: str, price: float, risk_per_unit: float) -> tuple[float, float]:
        """Units to buy so a stop-out loses risk_pct of the account; never more than the account (cash markets).
        Returns (units, money at risk in the ACCOUNT currency)."""
        sp, fx = self.specs[name], self.rate(name)
        money = self.cfg.account * self.rules.risk_pct / 100
        units = money / (risk_per_unit * fx)
        cap = self.cfg.account * self.rules.max_position_pct / 100
        units = min(units, cap / (price * fx))                                  # one idea ≤ max_position_pct
        lot = sp["lot"]
        if lot:
            units = math.floor(units / lot) * lot
        elif units > 0:
            step = 10 ** (math.floor(math.log10(units)) - 2)                    # round down to 3 significant figures
            units = round(math.floor(units / step) * step, 10)
        return units, units * risk_per_unit * fx

    def stats_for(self, name: str, tf: str, key: str, before: int | None = None) -> dict:
        pool = self.pools.get((family(self.specs[name]["group"]), tf, key), [])
        st = edge_stats(pool, before, self.rules.recent)
        own = [t for t in pool if t["market"] == name]
        st["own"] = edge_stats(own, before, self.rules.recent)
        return st

    # ------------------------------------------------------------------------------------------ guardrails
    def journal(self) -> list[dict]:
        if not os.path.exists(self.journal_path):
            return []
        with open(self.journal_path, encoding="utf-8") as fh:
            return json.load(fh)

    def _save_journal(self, j: list[dict]) -> None:
        tmp = self.journal_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(j, fh, indent=1, ensure_ascii=False)
        os.replace(tmp, self.journal_path)

    def guard(self) -> dict:
        """Your permission to open NEW trades today, from your own journal."""
        j, r = self.journal(), self.rules
        today = datetime.fromtimestamp(self.clock() / 1000, IST).date().isoformat()
        closed = [t for t in j if t["status"] == "closed"]
        opened_today = [t for t in j if t["opened"][:10] == today]
        pnl_today = sum(t.get("pnl") or 0 for t in closed if (t.get("closed") or "")[:10] == today)
        streak = 0
        for t in reversed(sorted(closed, key=lambda t: t["closed"])):
            if (t.get("pnl") or 0) < 0:
                streak += 1
            else:
                break
        last_loss_today = bool(closed) and sorted(closed, key=lambda t: t["closed"])[-1]["closed"][:10] == today
        open_risk = sum(max(0.0, t["side"] * (t["entry"] - t["stop"]) * t["qty"] * t.get("fx", 1.0))
                        for t in j if t["status"] == "open")
        limit = self.cfg.account * r.daily_loss_pct / 100
        reasons = []
        if pnl_today <= -limit:
            reasons.append(f"You lost {self.cfg.currency}{-pnl_today:,.0f} today, past your daily limit of "
                           f"{self.cfg.currency}{limit:,.0f}. The best trade now is no trade.")
        if len(opened_today) >= r.max_trades_day:
            reasons.append(f"{len(opened_today)} trades opened today, your maximum is {r.max_trades_day}. More trades "
                           "rarely mean more profit.")
        if streak >= r.cooldown_losses and last_loss_today:
            reasons.append(f"{streak} losses in a row. Take a break until tomorrow; this is when revenge trades happen.")
        room = self.cfg.account * r.max_open_risk_pct / 100 - open_risk
        if room < self.cfg.account * r.risk_pct / 100 * 0.5:
            reasons.append(f"Your open trades already risk {self.cfg.currency}{open_risk:,.0f}, the most you allowed. "
                           "Let one of them finish first.")
        return {"allowed": not reasons, "reasons": reasons, "pnl_today": pnl_today, "trades_today": len(opened_today),
                "loss_streak": streak, "open_risk": open_risk, "daily_limit": limit, "date": today}

    # ------------------------------------------------------------------------------------------ the board
    def board(self) -> dict:
        g = self.guard()
        rows = []
        for (name, tf), x in sorted(self.feats.items(), key=lambda kv: (kv[0][1] != "1d", kv[0][0])):
            rows.append(self.read_market(name, tf, x, g))
        order = {"TRADE": 0, "PAUSED": 1, "WAIT": 2, "AVOID": 3}
        rows.sort(key=lambda r: (order[r["permission"]], -(r["plan"]["stats"]["avg_R"] or 0) if r["plan"] else 0,
                                 -abs(r["score"])))
        return {"updated": self.updated, "currency": self.cfg.currency, "account": self.cfg.account,
                "rules": self.rules.__dict__, "guard": g, "rows": rows,
                "open": [self.manage(t) for t in self.journal() if t["status"] == "open"]}

    def read_market(self, name: str, tf: str, x: pd.DataFrame | None = None, g: dict | None = None) -> dict:
        x = self.feats[(name, tf)] if x is None else x
        g = g or self.guard()
        sp, last = self.specs[name], x.iloc[-1]
        price, atr = float(last["close"]), float(last["atr"])
        trend = int(last["trend"])
        mood = {1: "Uptrend", -1: "Downtrend", 0: "No clear trend"}[trend]
        vol = float(last["vol_rank"]) if not np.isnan(last["vol_rank"]) else 0.5
        calm = "very quiet" if vol < 0.15 else ("very wild" if vol > 0.9 else ("busy" if vol > 0.7 else "normal"))
        plans = []
        for key, st in SETUPS.items():
            side = int(last[key])
            if side == 0 or (side == -1 and not sp["allow_short"]):
                continue
            plans.append(self.plan(name, tf, key, side, x))
        rank = {"TRADE": 0, "WAIT": 1, "AVOID": 2}
        plans.sort(key=lambda p: (rank[p["verdict"]], -(p["stats"]["avg_R"] or -9)))
        best = plans[0] if plans else None
        dead = self._dead_timeframe(name, tf)
        if name in self.rules.blocked:
            perm, why, best, plans = "AVOID", ["You put this market on your blocked list."], None, []
        elif dead:
            perm, why, best, plans = "AVOID", [dead], None, []
        elif best is None:
            perm, why = "WAIT", [self._no_setup_reason(x, sp)]
        else:
            perm, why = best["verdict"], best["reasons"]
            if perm == "TRADE" and not g["allowed"]:
                perm, why = "PAUSED", ["A good setup, but your guardrails say stop for today: " + g["reasons"][0]]
        return {"market": name, "tf": tf, "tf_words": TF_WORDS.get(tf, tf), "group": sp["group"], "price": self._px(price),
                "score": round(float(last["score"]), 2), "trend": trend, "mood": mood, "volatility": calm,
                "rsi3": round(float(last["rsi3"]), 0) if not np.isnan(last["rsi3"]) else None,
                "ema100": self._px(float(last["ema100"])), "atr": self._px(atr),
                "bar_time": int(last["ts"]), "permission": perm, "why": why, "plan": best, "other_plans": plans[1:],
                "closes": [self._px(v) for v in x["close"].tail(120)],
                "ema_line": [self._px(v) for v in x["ema100"].tail(120)]}

    def _dead_timeframe(self, name: str, tf: str) -> str | None:
        """Every setup on this family + timeframe lost money after costs: say so, and keep people off it."""
        fam = family(self.specs[name]["group"])
        res = [(edge_stats(self.pools.get((fam, tf, k), []))) for k in SETUPS]
        res = [r for r in res if r["n"] >= self.rules.min_trades]
        if res and all(r["avg_R"] < 0 for r in res):
            best = max(res, key=lambda r: r["avg_R"])
            n = sum(r["n"] for r in res)
            return (f"Every setup on the {TF_WORDS.get(tf, tf)} chart lost money here after costs: the best made "
                    f"{best['avg_R']:+.2f}R a trade, over {n:,} past trades. Fees and noise beat the moves. Use a slower chart.")
        return None

    def _no_setup_reason(self, x: pd.DataFrame, sp: dict) -> str:
        last = x.iloc[-1]
        if last["trend"] == 1:
            if last["close"] > last["hh20"]:
                return (f"Uptrend, and it already broke out; buying this late means a far stop. Wait for a dip "
                        f"(3-bar RSI under 20, now {last['rsi3']:.0f}).")
            return (f"Uptrend, but no entry point. Wait for a dip (3-bar RSI under 20, now {last['rsi3']:.0f}) "
                    f"or a close above {self._px(last['hh20'])} (the 20-bar high).")
        if last["trend"] == -1 and sp["allow_short"]:
            if last["close"] < last["ll20"]:
                return (f"Downtrend, and it already broke down. Wait for a bounce (RSI over 80, now {last['rsi3']:.0f}).")
            return (f"Downtrend, but no entry point. Wait for a bounce (RSI over 80, now {last['rsi3']:.0f}) "
                    f"or a close below {self._px(last['ll20'])}.")
        if last["trend"] == -1:
            return "Downtrend. Buying against it is how accounts shrink; this market is long-only, so stay out."
        return (f"No clear trend (score {last['score']:+.2f}; a trade needs ±0.30 and the right side of the 100-bar "
                "average). Sideways markets eat stops.")

    # ------------------------------------------------------------------------------------------ a trade plan
    def plan(self, name: str, tf: str, key: str, side: int, x: pd.DataFrame | None = None) -> dict:
        x = self.feats[(name, tf)] if x is None else x
        sp, st, last = self.specs[name], SETUPS[key], x.iloc[-1]
        price, atr = float(last["close"]), float(last["atr"])
        risk_unit = st.stop_atr * atr
        stop = price - side * risk_unit
        target = price + side * st.target_atr * atr if st.target_atr else None
        cost_R = (2 * sp["cost_pct"] / 100 * price) / risk_unit
        stats = self.stats_for(name, tf, key)
        v, reasons = verdict(stats, cost_R, self.rules)
        qty, risk_money = self._size(name, price, risk_unit)
        if v == "TRADE" and qty <= 0:
            v, reasons = "WAIT", [f"Your account is too small for one unit at this stop ({self.cfg.currency}"
                                  f"{risk_unit * self.rate(name):,.2f} risk per unit vs {self.cfg.currency}"
                                  f"{self.cfg.account * self.rules.risk_pct / 100:,.0f} allowed)."]
        own = stats["own"]
        if v == "TRADE" and own["n"] >= 20 and own["avg_R"] is not None and own["avg_R"] < -0.05:
            v, reasons = "WAIT", [f"The setup works on similar markets ({stats['avg_R']:+.2f}R) but not on {name} itself "
                                  f"({own['avg_R']:+.2f}R over {own['n']} trades)."]
        bars = st.max_bars
        hold = bars * TF_MS[tf] / 3_600_000
        hold_txt = f"up to {hold:.0f} hours" if hold < 48 else f"up to {hold / 24:.0f} days"
        verb = "Buy" if side == 1 else "Sell short"
        steps = [f"{verb} {qty:g} {name} near {self._px(price)} at the next {TF_WORDS.get(tf, tf)} candle's open."]
        steps.append(f"Stop-loss at {self._px(stop)} ({st.stop_atr:g}× the average range). If it's hit, the trade is over; "
                     f"you lose about {self.cfg.currency}{risk_money:,.0f}.")
        if target:
            steps.append(f"Take profit at {self._px(target)} (about {self.cfg.currency}{qty * abs(target - price) * self.rate(name):,.0f}). "
                         f"If neither is hit, close after {bars} candles ({hold_txt}).")
        else:
            steps.append(f"No fixed target. Each candle, move the stop {'up to the best close minus' if side == 1 else 'down to the lowest close plus'} "
                         f"{st.trail_atr:g}× the range, and exit if the trend turns. The Copilot shows you the new level. "
                         "Big wins come from letting this run.")
        b = self.broker_for(name)
        return {"market": name, "tf": tf, "setup": key, "setup_name": st.name, "idea": st.idea, "side": side,
                "broker": b.key, "broker_title": b.title, "broker_live": b.live,
                "entry": self._px(price), "stop": self._px(stop), "target": self._px(target) if target else None,
                "qty": qty, "risk_money": round(risk_money, 2), "cost_R": round(cost_R, 3), "max_bars": bars,
                "verdict": v, "reasons": reasons, "stats": stats, "steps": steps}

    def broker_for(self, name: str):
        return self.brokers.get(self.specs.get(name, {}).get("broker", "manual"), self.brokers["manual"])

    def order_ticket(self, d: dict) -> dict:
        """What the broker gets for this trade: the plan's numbers, your edits, and the market's broker symbol."""
        sp = self.specs[d["market"]]
        t = {"market": d["market"], "side": int(d["side"]), "qty": float(d["qty"]), "entry": float(d["entry"]),
             "stop": float(d["stop"]), "target": float(d["target"]) if d.get("target") not in (None, "") else None,
             "broker_symbol": sp.get("broker_symbol"), "broker_token": sp.get("broker_token")}
        if t["qty"] <= 0 or t["side"] * (t["entry"] - t["stop"]) <= 0:
            raise ValueError("the stop must be below the entry for a buy and above it for a short, and units above 0")
        return t

    def order_checks(self, t: dict) -> list[str]:
        """Your rules, checked on this exact order before anything is sent. Empty = all clear."""
        r, cur, out = self.rules, self.cfg.currency, []
        name = t["market"]
        fx = self.rate(name) if name in self.specs else 1.0
        if name in r.blocked:
            out.append(f"{name} is on your blocked list.")
        if r.one_per_market and any(j["market"] == name and j["status"] == "open" for j in self.journal()):
            out.append(f"You already have an open trade on {name}. One at a time per market.")
        value = t["qty"] * t["entry"] * fx
        cap = self.cfg.account * r.max_position_pct / 100
        if value > cap * 1.01:
            out.append(f"This position is worth {cur}{value:,.0f}, over your limit of {cur}{cap:,.0f} "
                       f"({r.max_position_pct:g}% of the account) for one market.")
        risk = t["qty"] * abs(t["entry"] - t["stop"]) * fx
        allowed = self.cfg.account * r.risk_pct / 100
        if risk > allowed * 1.1:
            out.append(f"This trade risks {cur}{risk:,.0f} if the stop is hit; your rule is {cur}{allowed:,.0f} a trade. "
                       "Use fewer units or a closer stop.")
        out += self.guard()["reasons"]
        return out

    def fingerprint(self, t: dict, broker: str) -> str:
        """Ties your confirmation to this exact order: any change of market, side, size, prices or broker, or a new
        day, gives a different fingerprint."""
        day = datetime.fromtimestamp(self.clock() / 1000, IST).date().isoformat()
        key = [t["market"], t["side"], round(t["qty"], 10), round(t["entry"], 10), round(t["stop"], 10),
               None if t["target"] is None else round(t["target"], 10), broker, day]
        return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]

    # ------------------------------------------------------------------------------------------ open trades
    def manage(self, t: dict) -> dict:
        """What to do with a trade you hold: HOLD, TIGHTEN, TAKE PROFIT or EXIT — with the reason."""
        key = (t["market"], t["tf"])
        out = dict(t)
        if key not in self.feats:
            out.update(action="HOLD", advice=["No fresh prices for this market right now. Your stop stays where it is."])
            return out
        x, side = self.feats[key], t["side"]
        last = x.iloc[-1]
        price, atr, score = float(last["close"]), float(last["atr"]), float(last["score"])
        opened_ms = int(pd.Timestamp(t["opened"]).tz_convert("UTC").value // 1_000_000) if "+" in t["opened"] else \
            int(pd.Timestamp(t["opened"], tz="UTC").value // 1_000_000)
        bars = int((x["ts"] > opened_ms).sum())
        R = side * (price - t["entry"]) / abs(t["entry"] - t["stop"]) if t["entry"] != t["stop"] else 0.0
        st = SETUPS.get(t.get("setup") or "ride", SETUPS["ride"])
        out.update(price=self._px(price), R=round(R, 2), bars=bars,
                   pnl=round(side * (price - t["entry"]) * t["qty"] * t.get("fx", 1.0), 2))
        if side * (price - t["stop"]) <= 0:
            out.update(action="EXIT", advice=[f"The price closed at {self._px(price)}, beyond your stop {self._px(t['stop'])}. "
                                              "Close it now. Taking the planned loss is what keeps the account alive."])
            return out
        if t.get("target") and side * (price - t["target"]) >= 0:
            out.update(action="TAKE PROFIT", advice=[f"Target {self._px(t['target'])} reached. Take the profit; this setup's "
                                                     "edge is in the bounce, not in hoping for more."])
            return out
        if st.target_atr and bars >= st.max_bars:
            out.update(action="EXIT", advice=[f"{bars} candles and it hasn't worked. This setup normally plays out within "
                                              f"{st.max_bars}; close it and free the money."])
            return out
        if side * score < 0:
            out.update(action="EXIT", advice=["The trend has turned against this trade (score "
                                              f"{score:+.2f}). Close it at the next open."])
            return out
        trail_atr = st.trail_atr or (st.stop_atr if R >= 1.5 else None)
        if trail_atr:
            closes = x["close"][x["ts"] > opened_ms]
            best = (closes.max() if side == 1 else closes.min()) if len(closes) else price
            new = best - side * trail_atr * atr
            if side * (new - t["stop"]) > 0.1 * atr:
                out.update(action="TIGHTEN", new_stop=self._px(new),
                           advice=[f"Move your stop to {self._px(new)} (was {self._px(t['stop'])}). The trend is "
                                   f"working ({R:+.1f}R); lock part of it in, keep the rest running."])
                return out
        room = abs(price - t["stop"]) / price * 100
        msg = [f"Hold. The trend is intact and your stop {self._px(t['stop'])} is {room:.1f}% away."]
        if R < 0:
            msg.append("It's a little red. That's normal; the stop was placed so that noise doesn't touch it. "
                       "Closing early turns small dips into certain losses.")
        elif R > 0 and not st.trail_atr and t.get("target"):
            msg.append(f"Your target {self._px(t['target'])} is still ahead. Let the plan finish.")
        out.update(action="HOLD", advice=msg)
        return out

    # ------------------------------------------------------------------------------------------ journal actions
    def open_trade(self, d: dict) -> dict:
        """Record a trade you placed. From a plan (market, tf, setup, side, entry, stop, target, qty) or by hand."""
        need = ("market", "side", "entry", "stop", "qty")
        if any(d.get(k) in (None, "") for k in need):
            raise ValueError("market, side, entry, stop and qty are needed")
        side = int(d["side"])
        entry, stop, qty = float(d["entry"]), float(d["stop"]), float(d["qty"])
        if side not in (1, -1) or qty <= 0 or side * (entry - stop) <= 0:
            raise ValueError("the stop must be below the entry for a buy and above it for a short")
        g = self.guard()
        tf = d.get("tf") or "1d"
        perm = d.get("permission")
        if perm is None and d.get("setup") and (d["market"], tf) in self.feats:
            perm = self.plan(d["market"], tf, d["setup"], side)["verdict"]
        t = {"id": uuid.uuid4().hex[:8], "market": d["market"], "tf": tf, "setup": d.get("setup"),
             "side": side, "qty": qty, "entry": entry, "stop": stop,
             "target": float(d["target"]) if d.get("target") not in (None, "") else None,
             "opened": datetime.fromtimestamp(self.clock() / 1000, IST).isoformat(timespec="minutes"),
             "permission": perm or "OWN IDEA", "guard_ok": g["allowed"], "initial_stop": stop,
             "fx": self.rate(d["market"]) if d["market"] in self.specs else 1.0,
             "broker": d.get("broker") or (self.broker_for(d["market"]).key if d["market"] in self.specs else "manual"),
             "broker_ids": d.get("broker_ids") or {}, "broker_symbol": d.get("broker_symbol"),
             "broker_token": d.get("broker_token"), "note": d.get("note", ""), "status": "open"}
        if d.get("auto"):
            t["auto"] = d["auto"]                       # "practice" or "live": automatic mode manages this trade
        j = self.journal()
        j.append(t)
        self._save_journal(j)
        return t

    def move_stop(self, tid: str, stop: float) -> dict:
        j = self.journal()
        t = next(t for t in j if t["id"] == tid and t["status"] == "open")
        if t["side"] * (stop - t["stop"]) < 0:
            raise ValueError("a stop only moves in the trade's favour; widening it turns a small loss into a big one")
        t["stop"] = float(stop)
        self._save_journal(j)
        return t

    def close_trade(self, tid: str, price: float, reason: str = "") -> dict:
        j = self.journal()
        t = next(t for t in j if t["id"] == tid and t["status"] == "open")
        risk = abs(t["entry"] - t["initial_stop"]) * t["qty"] * t.get("fx", 1.0)
        pnl = t["side"] * (float(price) - t["entry"]) * t["qty"] * t.get("fx", 1.0)
        t.update(status="closed", exit=float(price), reason=reason,
                 closed=datetime.fromtimestamp(self.clock() / 1000, IST).isoformat(timespec="minutes"),
                 pnl=round(pnl, 2), R=round(pnl / risk, 2) if risk else 0.0)
        self._save_journal(j)
        return t

    # ------------------------------------------------------------------------------------------ coach
    def coach(self) -> dict:
        closed = [t for t in self.journal() if t["status"] == "closed"]
        if len(closed) < 5:
            return {"n": len(closed), "lines": [f"{len(closed)} closed trades so far. The coach starts after 5; "
                                                 "real patterns need 20 or more."], "groups": {}}

        def summary(ts):
            rs = np.array([t["R"] for t in ts])
            return {"n": len(ts), "avg_R": round(float(rs.mean()), 2), "win_pct": round(float((rs > 0).mean() * 100)),
                    "pnl": round(sum(t["pnl"] for t in ts), 2)}

        def by(f):
            g: dict = {}
            for t in closed:
                g.setdefault(f(t), []).append(t)
            return {k: summary(v) for k, v in g.items()}

        groups = {
            "Permission when you entered": by(lambda t: {"TRADE": "With permission", "OWN IDEA": "Your own idea"}
                                               .get(t["permission"], "Against the Copilot (" + t["permission"].lower() + ")")),
            "Timeframe": by(lambda t: TF_WORDS.get(t["tf"], t["tf"])),
            "Setup": by(lambda t: SETUPS[t["setup"]].name if t.get("setup") in SETUPS else "No setup"),
            "How it ended": by(lambda t: {"stop": "Stop hit", "target": "Target hit", "early": "Closed early",
                                          "trend": "Trend turned", "time": "Time ran out"}.get(t.get("reason"), "Other")),
            "Hour you entered (India time)": by(lambda t: f"{t['opened'][11:13]}:00"),
        }
        all_ = summary(closed)
        lines = [f"{all_['n']} trades: {all_['avg_R']:+.2f}R on average, {all_['win_pct']}% winners, "
                 f"{self.cfg.currency}{all_['pnl']:,.0f} in total."]
        for title, g in groups.items():
            real = {k: v for k, v in g.items() if v["n"] >= 3}
            if len(real) < 2:
                continue
            worst = min(real.items(), key=lambda kv: kv[1]["avg_R"])
            best = max(real.items(), key=lambda kv: kv[1]["avg_R"])
            if worst[1]["avg_R"] < 0 and best[1]["avg_R"] - worst[1]["avg_R"] > 0.3:
                lines.append(f"{title}: “{worst[0]}” costs you {worst[1]['avg_R']:+.2f}R a trade over {worst[1]['n']} "
                             f"trades, while “{best[0]}” makes {best[1]['avg_R']:+.2f}R. Do less of the first.")
        early = groups["How it ended"].get("Closed early")
        if early and early["n"] >= 3:
            lines.append(f"You closed {early['n']} trades early by hand ({early['avg_R']:+.2f}R on average). "
                         "Let the stop and target do that job.")
        return {"n": len(closed), "lines": lines, "groups": groups, "all": all_}

    # ------------------------------------------------------------------------------------------ check your own idea
    def check_idea(self, name: str, tf: str, side: int) -> dict:
        """You want to buy (1) or sell (-1) this market now. Should you?"""
        if (name, tf) not in self.feats:
            raise ValueError(f"no {tf} data for {name}")
        x, sp = self.feats[(name, tf)], self.specs[name]
        last = x.iloc[-1]
        if side == -1 and not sp["allow_short"]:
            return {"verdict": "AVOID", "reasons": [f"{name} is set up as buy-only (no short selling in a cash account)."],
                    "plan": None}
        same = [self.plan(name, tf, k, side, x) for k in SETUPS if int(last[k]) == side]
        if same:
            rank = {"TRADE": 0, "WAIT": 1, "AVOID": 2}
            best = sorted(same, key=lambda p: rank[p["verdict"]])[0]
            g = self.guard()
            v, why = best["verdict"], list(best["reasons"])
            if v == "TRADE" and not g["allowed"]:
                v, why = "PAUSED", g["reasons"]
            return {"verdict": v, "reasons": [f"Your idea matches a {best['setup_name'].lower()} setup."] + why, "plan": best}
        trend = int(last["trend"])
        word = "buy" if side == 1 else "sell"
        if trend == -side:
            why = [f"You want to {word} into a {'down' if side == 1 else 'up'}trend (score {last['score']:+.2f}). "
                   "That's fighting the market; most such trades lose."]
            v = "AVOID"
        elif trend == 0:
            why = ["There's no clear trend. Without one, any entry is a coin toss that costs you fees."]
            v = "WAIT"
        else:
            why = [f"Right direction, wrong moment. {self._no_setup_reason(x, sp)}"]
            v = "WAIT"
        return {"verdict": v, "reasons": why, "plan": None}

    # ------------------------------------------------------------------------------------------ chart data
    def candles(self, name: str, tf: str, n: int = 300) -> dict:
        """Candles, the 100-bar average and this setup family's past trades on this market, for the chart."""
        if (name, tf) not in self.feats:
            raise ValueError(f"no {tf} data for {name}")
        x = self.feats[(name, tf)].tail(n)
        t0 = int(x["ts"].iat[0])
        sec = (x["ts"] // 1000).astype(int)
        bars = [{"time": int(s), "open": self._px(o), "high": self._px(h), "low": self._px(lo), "close": self._px(c)}
                for s, o, h, lo, c in zip(sec, x["open"], x["high"], x["low"], x["close"])]
        ema = [{"time": int(s), "value": self._px(v)} for s, v in zip(sec, x["ema100"]) if not np.isnan(v)]
        fam = family(self.specs[name]["group"])
        past = []
        for key, st in SETUPS.items():
            for t in self.pools.get((fam, tf, key), []):
                if t["market"] == name and t["ts"] >= t0:
                    past.append({"time": t["ts"] // 1000, "exit": t["exit_ts"] // 1000, "side": t["side"],
                                 "R": round(t["R"], 2), "setup": st.name})
        past.sort(key=lambda p: p["time"])
        return {"market": name, "tf": tf, "candles": bars, "ema": ema, "past": past}

    def update_trade(self, tid: str, **fields) -> None:
        j = self.journal()
        for t in j:
            if t["id"] == tid:
                t.update(fields)
        self._save_journal(j)

    def last_price(self, name: str) -> tuple[float, int] | None:
        """The newest finished close for a market across its timeframes: (price, candle time)."""
        best = None
        for (m, tf), x in self.feats.items():
            if m == name and len(x):
                ts = int(x["ts"].iat[-1]) + TF_MS[tf]
                if best is None or ts > best[1]:
                    best = (float(x["close"].iat[-1]), ts)
        return best

    def update_ids(self, tid: str, ids: dict) -> None:
        j = self.journal()
        for t in j:
            if t["id"] == tid:
                t.setdefault("broker_ids", {}).update(ids)
        self._save_journal(j)
