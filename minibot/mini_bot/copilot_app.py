"""Trade Copilot — the app. A page in your browser: permission board, trade plans, your open trades, guardrails, coach.

    python -m mini_bot.copilot_app --config copilot.json --open

It never places orders. When you act on a plan in your broker, press "I placed this trade" so the Copilot can
manage it with you and keep your guardrails and coach honest. Your journal is copilot_journal.json in this folder.
Listens on this computer only (127.0.0.1) unless you pass --host.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import urllib.parse
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .brokers import ids_from
from .copilot import CopilotConfig
from .desk import Desk
from .notify import Notifier

log = logging.getLogger("mini.copilot_app")
PAGE = os.path.join(os.path.dirname(__file__), "copilot.html")
STATIC = os.path.join(os.path.dirname(__file__), "static")


class App:
    def __init__(self, desk: Desk, refresh_minutes: float = 5.0, notifier: Notifier | None = None):
        self.desk, self.every = desk, refresh_minutes * 60
        self.notify = notifier or Notifier()
        self.alerts_path = os.path.join(desk.folder, "copilot_alerts.json")
        self.alerted = set(json.load(open(self.alerts_path))) if os.path.exists(self.alerts_path) else set()
        self.lock = threading.Lock()
        self.error: str | None = None
        self.loading = False

    def refresh(self) -> None:
        self.loading = True
        try:
            self.desk.refresh()
            self.error = None
            self.send_alerts()
        except Exception as e:                       # keep serving the last good board
            log.exception("refresh failed")
            self.error = f"Couldn't update prices: {e}"
        finally:
            self.loading = False

    def loop(self) -> None:
        while True:
            self.refresh()
            time.sleep(self.every)

    def send_alerts(self) -> None:
        """Phone messages (Telegram) for new permissions and for open trades that need you. Each one once."""
        with self.lock:
            b = self.desk.board()
        new = []
        for r in b["rows"]:
            if r["permission"] == "TRADE":
                k = f"trade|{r['market']}|{r['tf']}|{r['plan']['setup']}|{r['bar_time']}"
                if k not in self.alerted:
                    p = r["plan"]
                    new.append((k, f"TRADE · {r['market']} ({r['tf_words']}) · {p['setup_name']}\n" + "\n".join(p["steps"])))
        for t in b["open"]:
            if t.get("action") in ("EXIT", "TIGHTEN", "TAKE PROFIT"):
                k = f"manage|{t['id']}|{t['action']}|{t.get('new_stop')}|{t.get('price')}"
                if k not in self.alerted:
                    new.append((k, f"{t['action']} · {t['market']}\n" + " ".join(t.get("advice", []))))
        for k, text in new:
            self.notify.send(text)
            self.alerted.add(k)
        if new:
            with open(self.alerts_path, "w") as fh:
                json.dump(sorted(self.alerted)[-2000:], fh)

    def state(self) -> dict:
        if self.desk.updated is None:
            return {"ready": False, "loading": self.loading, "error": self.error}
        with self.lock:
            b = self.desk.board()
        b.update(ready=True, loading=self.loading, error=self.error, coach=self.desk.coach(),
                 journal=self.desk.journal()[-200:],
                 markets=sorted({(m, tf) for m, tf in self.desk.feats}),
                 brokers={k: {"title": v.title, "live": v.live, "sends": v.sends_orders} for k, v in self.desk.brokers.items()})
        return b

    def action(self, route: str, d: dict) -> dict:
        with self.lock:
            if route == "/api/open":
                return {"trade": self.desk.open_trade(d)}
            if route == "/api/preview":
                t = self.desk.order_ticket(d)
                return self.desk.broker_for(d["market"]).preview(t)
            if route == "/api/place":
                return self.place(d)
            if route == "/api/close":
                tr = self.find_open(d["id"])
                b = self.desk.brokers.get(tr.get("broker") or "manual", self.desk.brokers["manual"])
                sent = b.close(tr) if tr.get("broker_ids") else {"sent": False}
                return {"trade": self.desk.close_trade(d["id"], float(d["price"]), d.get("reason", "")), "broker": sent}
            if route == "/api/stop":
                tr = self.find_open(d["id"])
                new = float(d["stop"])
                self.desk.move_stop(d["id"], new)                   # validates first: stops only tighten
                b = self.desk.brokers.get(tr.get("broker") or "manual", self.desk.brokers["manual"])
                sent = b.move_stop(tr, new) if tr.get("broker_ids") else {"sent": False}
                if sent.get("stop_id"):
                    self.desk.update_ids(d["id"], {"stop_id": sent["stop_id"]})
                return {"trade": tr, "broker": sent}
            if route == "/api/check":
                return self.desk.check_idea(d["market"], d["tf"], int(d["side"]))
        raise KeyError(route)

    def find_open(self, tid: str) -> dict:
        for t in self.desk.journal():
            if t["id"] == tid and t["status"] == "open":
                return t
        raise ValueError("no such open trade")

    def place(self, d: dict) -> dict:
        """Send a confirmed trade to its broker (live) or show the practice orders, then record it in the journal."""
        b = self.desk.broker_for(d["market"])
        t = self.desk.order_ticket(d)
        if b.live and d.get("confirm") is not True:
            raise ValueError("confirmation missing: real orders need your confirmation on screen")
        if not b.live and not d.get("record"):
            return b.preview(t)
        res = b.place(t)
        if res.get("sent") and not res.get("ok"):
            return {"placed": res, "trade": None}           # nothing recorded: check the broker and fix by hand
        ids = ids_from(b, res)
        entry = ids.pop("fill", None) or t["entry"]
        rec = {**d, "entry": entry, "broker": b.key, "broker_ids": ids, "broker_symbol": t.get("broker_symbol")}
        if ids and entry != t["entry"]:                     # keep the planned risk distance from the real fill
            rec["stop"] = entry - t["side"] * abs(t["entry"] - t["stop"])
        return {"placed": res, "trade": self.desk.open_trade(rec)}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body, kind: str = "application/json") -> None:
            if not isinstance(body, bytes):
                body = json.dumps(body, default=float).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            route = self.path.split("?")[0]
            if route in ("/", "/index.html"):
                with open(PAGE, "rb") as fh:
                    self._send(200, fh.read(), "text/html; charset=utf-8")
            elif route == "/api/state":
                self._send(200, app.state())
            elif route == "/api/candles":
                q = dict(urllib.parse.parse_qsl(self.path.partition("?")[2]))
                try:
                    with app.lock:
                        self._send(200, app.desk.candles(q.get("market", ""), q.get("tf", "")))
                except ValueError as e:
                    self._send(404, {"error": str(e)})
            elif route.startswith("/static/") and "/.." not in route:
                path = os.path.join(STATIC, os.path.basename(route))
                if os.path.isfile(path):
                    with open(path, "rb") as fh:
                        self._send(200, fh.read(), "application/javascript" if path.endswith(".js") else "text/plain")
                else:
                    self._send(404, {"error": "not found"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                return self._send(403, {"error": "other websites may not write to your journal"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                d = json.loads(self.rfile.read(n) or b"{}")
                self._send(200, app.action(self.path.split("?")[0], d))
            except KeyError as e:
                self._send(404 if str(e).strip("'").startswith("/") else 400, {"error": f"missing {e}"})
            except (ValueError, StopIteration) as e:
                self._send(400, {"error": str(e) or "no such open trade"})
            except RuntimeError as e:                       # broker login/keys/refusal: say exactly what happened
                self._send(502, {"error": str(e)})

        def log_message(self, *args):
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Trade Copilot app")
    ap.add_argument("--config", default="copilot.json")
    ap.add_argument("--folder", default=".", help="where your journal is kept")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--refresh", type=float, default=5.0, help="minutes between price updates")
    ap.add_argument("--open", action="store_true", help="open the browser")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    app = App(Desk(CopilotConfig.load(a.config), a.folder), a.refresh)
    threading.Thread(target=app.loop, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(app))
    url = f"http://localhost:{a.port}"
    print(f"Trade Copilot: {url}   (first load downloads history and can take a few minutes; Ctrl+C to stop)")
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
