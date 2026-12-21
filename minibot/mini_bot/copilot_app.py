"""Trade Copilot — the app: permission board, trade plans with charts, your open trades, guardrails, coach.

    python -m mini_bot.copilot_app --config copilot.json --app      # its own app window (Edge or Chrome)
    python -m mini_bot.copilot_app --config copilot.json --open     # a normal browser tab

In practice mode it never sends orders: it shows them, and records the trade when you say you placed it. A broker
set to "live" in the config sends orders only after you confirm on screen. Your journal is copilot_journal.json in
the folder. Listens on this computer only, unless "phone": true in the config (or --phone): then phones on your
Wi-Fi that you paired by scanning the code on the computer can open it too. Real orders are sent only from the
computer. With "auto": {"enabled": true} it takes granted trades by itself (see autopilot.py): on paper unless the
config says "mode": "live", the broker is live, and the app is started with --auto-live.
"""
from __future__ import annotations

import argparse
import hmac
import ipaddress
import secrets
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import urllib.parse
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .brokers import ids_from
from .copilot import CopilotConfig
from .autopilot import AutoPilot
from .desk import IST, Desk
from .headlines import NewsWatch, query_for
from .notify import Notifier

log = logging.getLogger("mini.copilot_app")
PAGE = os.path.join(os.path.dirname(__file__), "copilot.html")
STATIC = os.path.join(os.path.dirname(__file__), "static")
KINDS = {".js": "application/javascript", ".png": "image/png", ".svg": "image/svg+xml", ".ico": "image/x-icon",
         ".txt": "text/plain; charset=utf-8"}
MANIFEST = {
    "name": "Trade Copilot", "short_name": "Copilot", "start_url": "/", "scope": "/", "display": "standalone",
    "background_color": "#F5F6F3", "theme_color": "#7B1F24",
    "description": "Grants or refuses permission to trade, with the plan, the chart and your broker's orders.",
    "icons": [{"src": "/static/icon-192.png", "sizes": "192x192", "type": "image/png"},
              {"src": "/static/icon-512.png", "sizes": "512x512", "type": "image/png"},
              {"src": "/static/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"}],
}
# Installable-app worker: always asks the app first; shows the last page it saw if the app isn't running.
WORKER = b"""
const SHELL = "copilot-v1";
self.addEventListener("install", e => self.skipWaiting());
self.addEventListener("activate", e => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", e => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin || url.pathname.startsWith("/api/")) return;
  e.respondWith(fetch(e.request).then(r => {
    if (r.ok) { const c = r.clone(); caches.open(SHELL).then(k => k.put(e.request, c)); }
    return r;
  }).catch(() => caches.match(e.request)));
});
"""


LOCAL = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
COOKIE = "copilot_phone"


def lan_ip() -> str | None:
    """This computer's address on your Wi-Fi (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.168.0.1", 9))
            ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None


def _ms(iso: str) -> int:
    from datetime import datetime
    d = datetime.fromisoformat(iso)
    return int((d if d.tzinfo else d.replace(tzinfo=IST)).timestamp() * 1000)


class Phone:
    """Pairing for phones on your Wi-Fi: one secret, given to a phone once (by QR code) and kept as a cookie."""

    def __init__(self, folder: str, enabled: bool = False, port: int = 8770):
        self.enabled, self.port = enabled, port
        self.path = os.path.join(folder, "copilot_phone.json")
        self.token = json.load(open(self.path)).get("token") if os.path.exists(self.path) else None
        if not self.token:
            self.reset()

    def reset(self) -> None:
        """A new secret: every paired phone has to scan again."""
        self.token = secrets.token_urlsafe(24)
        with open(self.path, "w") as fh:
            json.dump({"token": self.token}, fh)

    def ok(self, value: str | None) -> bool:
        return bool(value) and hmac.compare_digest(value, self.token)

    def info(self) -> dict:
        ip = lan_ip() if self.enabled else None
        return {"enabled": self.enabled, "ip": ip,
                "url": f"http://{ip}:{self.port}/pair?code={self.token}" if ip else None}


class App:
    def __init__(self, desk: Desk, refresh_minutes: float = 5.0, notifier: Notifier | None = None,
                 phone: Phone | None = None, news: NewsWatch | None = None, auto_live: bool = False):
        self.desk, self.every = desk, refresh_minutes * 60
        self.news = news or NewsWatch(desk.folder)
        self.phone = phone or Phone(desk.folder)
        self.notify = notifier or Notifier()
        self.alerts_path = os.path.join(desk.folder, "copilot_alerts.json")
        self.alerted = set(json.load(open(self.alerts_path))) if os.path.exists(self.alerts_path) else set()
        self.lock = threading.Lock()
        self.error: str | None = None
        self.loading = False
        self.auto = AutoPilot(self, desk.cfg.auto, allow_live=auto_live)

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
        if self.error is None:
            try:
                self.auto.run()                      # only on fresh prices
            except Exception as e:
                log.exception("automatic mode failed")
                self.notify.send(f"AUTO · something went wrong: {e}. Check your open trades.")
        try:
            self.update_news()
        except Exception:                            # news is a nice-to-have: never let it stop the Copilot
            log.exception("news update failed")

    def news_markets(self) -> dict:
        """Markets worth watching the news for: your open trades and today's granted trades."""
        with self.lock:
            b = self.desk.board()
        names = [t["market"] for t in b["open"]] + [r["market"] for r in b["rows"] if r["permission"] == "TRADE"]
        return {n: query_for(n, self.desk.specs.get(n, {})) for n in dict.fromkeys(names)}

    def update_news(self) -> None:
        if self.desk.updated is None:
            return
        fresh = self.news.update(self.news_markets(), self.desk.clock())       # network: outside the lock
        with self.lock:
            open_trades = [t for t in self.desk.journal() if t["status"] == "open"]
        for t in open_trades:
            since = _ms(t["opened"])
            new = [it for it in fresh.get(t["market"], []) if it["time"] >= since][:3]
            if new:
                self.notify.send(f"NEWS · {t['market']} (your open trade)\n"
                                 + "\n".join(f"• {it['title']} ({it['source']})" for it in new)
                                 + "\nFor awareness: your stop and plan still decide.")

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

    def state(self, remote: bool = False) -> dict:
        if self.desk.updated is None:
            return {"ready": False, "loading": self.loading, "error": self.error}
        with self.lock:
            b = self.desk.board()
        for t in b["open"]:
            since = _ms(t["opened"])
            t["news"] = [{**it, "new": it["time"] >= since} for it in self.news.latest(t["market"])]
        for r in b["rows"]:
            if r["permission"] == "TRADE":
                r["news"] = self.news.latest(r["market"], 3)
        b.update(ready=True, loading=self.loading, error=self.error, coach=self.desk.coach(),
                 journal=self.desk.journal()[-200:],
                 markets=sorted({(m, tf) for m, tf in self.desk.feats}),
                 brokers={k: {"title": v.title, "live": v.live and not remote, "sends": v.sends_orders,
                              "computer_only": v.live and remote} for k, v in self.desk.brokers.items()},
                 viewer="phone" if remote else "computer", phone_on=self.phone.enabled, auto=self.auto.summary())
        return b

    def action(self, route: str, d: dict, remote: bool = False) -> dict:
        with self.lock:
            if route == "/api/open":
                return {"trade": self.desk.open_trade(d)}
            if route == "/api/preview":
                t = self.desk.order_ticket(d)
                b = self.desk.broker_for(d["market"])
                pv = b.preview(t)
                pv.update(checks=self.desk.order_checks(t), fingerprint=self.desk.fingerprint(t, b.key))
                if remote and pv["live"]:
                    pv.update(live=False, computer_only=True)
                return pv
            if route == "/api/place":
                return self.place(d, remote)
            if route in ("/api/close", "/api/stop") and remote:
                tr = self.find_open(d["id"])
                b = self.desk.brokers.get(tr.get("broker") or "manual")
                if b and b.live and tr.get("broker_ids"):
                    raise ValueError(f"This trade has real orders at {b.title}. Change them from the computer, "
                                     f"or in the {b.title} app (then record it here from the computer).")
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
            if route == "/api/auto":
                if not d.get("paused") and remote:
                    raise ValueError("Automatic mode can be paused from the phone, but only resumed on the computer.")
                self.auto.set_paused(bool(d.get("paused")))
                return self.auto.summary()
            if route == "/api/check":
                return self.desk.check_idea(d["market"], d["tf"], int(d["side"]))
        raise KeyError(route)

    def find_open(self, tid: str) -> dict:
        for t in self.desk.journal():
            if t["id"] == tid and t["status"] == "open":
                return t
        raise ValueError("no such open trade")

    def place(self, d: dict, remote: bool = False) -> dict:
        """Send a confirmed trade to its broker (live) or show the practice orders, then record it in the journal.
        From a phone nothing is ever sent: the phone shows the orders and records the trade you placed yourself."""
        b = self.desk.broker_for(d["market"])
        t = self.desk.order_ticket(d)
        send = b.live and not remote
        if send and d.get("confirm") is not True:
            raise ValueError("confirmation missing: real orders need your confirmation on screen")
        if send:
            if d.get("fingerprint") != self.desk.fingerprint(t, b.key):
                raise ValueError("This order isn't the one you reviewed (or it was reviewed on another day). "
                                 "Open it again and check it before sending.")
            checks = self.desk.order_checks(t)
            if checks:
                raise ValueError("Not sent. Your rules say no: " + " ".join(checks))
        if not send and not d.get("record"):
            return b.preview(t)
        if not send:
            pv = b.preview(t)
            if pv["problem"]:
                raise ValueError(pv["problem"])
            rec = {**d, "broker": b.key, "broker_ids": {}, "broker_symbol": t.get("broker_symbol"),
                   "broker_token": t.get("broker_token")}
            return {"placed": {**pv, "sent": False}, "trade": self.desk.open_trade(rec)}
        res = b.place(t)
        if res.get("sent") and not res.get("ok"):
            return {"placed": res, "trade": None}           # nothing recorded: check the broker and fix by hand
        ids = ids_from(b, res)
        entry = ids.pop("fill", None) or t["entry"]
        rec = {**d, "entry": entry, "broker": b.key, "broker_ids": ids, "broker_symbol": t.get("broker_symbol"),
                   "broker_token": t.get("broker_token")}
        if ids and entry != t["entry"]:                     # keep the planned risk distance from the real fill
            rec["stop"] = entry - t["side"] * abs(t["entry"] - t["stop"])
        return {"placed": res, "trade": self.desk.open_trade(rec)}


PAIR_PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Trade Copilot</title>
<style>body{margin:0;font:16px/1.5 system-ui,sans-serif;background:#F5F6F3;color:#1E2B3A}
header{background:#7B1F24;color:#F6EFE6;padding:22px 20px;border-bottom:3px solid #B8912F}
h1{margin:0;font:600 22px Georgia,serif}main{padding:20px;max-width:520px}</style></head>
<body><header><h1>Trade Copilot</h1></header><main><h2>Pair this phone first</h2>
<p>On your computer, open the Copilot and press <b>On your phone</b>. Scan the code it shows with this phone's camera.</p>
<p>Only phones you pair can see your trades.</p></main></body></html>"""


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body, kind: str = "application/json", headers: dict | None = None) -> None:
            if not isinstance(body, bytes):
                body = json.dumps(body, default=float).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _remote(self) -> bool:
            return self.client_address[0] not in LOCAL

        def _cookie(self) -> str | None:
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == COOKIE:
                    return v
            return None

        def _gate(self, route: str) -> bool:
            """True when the request may go on. The computer always may; a phone only once paired."""
            host = (self.headers.get("Host") or "").strip()
            host = host[1:host.find("]")] if host.startswith("[") else host.rsplit(":", 1)[0]
            try:
                ipaddress.ip_address(host)
            except ValueError:
                if host != "localhost":                             # a web page that renamed itself to reach us
                    self._send(403, {"error": "unknown host"})
                    return False
            if not self._remote():
                return True
            if not app.phone.enabled:
                self._send(403, {"error": "phone access is off"})
                return False
            if app.phone.ok(self._cookie()) or route == "/manifest.webmanifest" or route.startswith("/static/icon"):
                return True
            if route == "/pair":
                code = dict(urllib.parse.parse_qsl(self.path.partition("?")[2])).get("code")
                if app.phone.ok(code):
                    self._send(303, b"", "text/plain", {"Location": "/", "Set-Cookie":
                               f"{COOKIE}={code}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Strict"})
                    return False
            if route.startswith("/api/"):
                self._send(401, {"error": "pair this phone first"})
            else:
                self._send(401, PAIR_PAGE.encode(), "text/html; charset=utf-8")
            return False

        def do_GET(self):  # noqa: N802
            route = self.path.split("?")[0]
            if not self._gate(route):
                return
            if route == "/pair":
                self._send(303, b"", "text/plain", {"Location": "/"})
            elif route == "/api/phone":
                self._send(403, {"error": "only on the computer"}) if self._remote() else self._send(200, app.phone.info())
            elif route in ("/", "/index.html"):
                with open(PAGE, "rb") as fh:
                    self._send(200, fh.read(), "text/html; charset=utf-8")
            elif route == "/api/state":
                self._send(200, app.state(self._remote()))
            elif route == "/api/candles":
                q = dict(urllib.parse.parse_qsl(self.path.partition("?")[2]))
                try:
                    with app.lock:
                        self._send(200, app.desk.candles(q.get("market", ""), q.get("tf", "")))
                except ValueError as e:
                    self._send(404, {"error": str(e)})
            elif route == "/manifest.webmanifest":
                self._send(200, json.dumps(MANIFEST).encode(), "application/manifest+json")
            elif route == "/sw.js":
                self._send(200, WORKER, "application/javascript")
            elif route == "/favicon.ico":
                with open(os.path.join(STATIC, "icon.ico"), "rb") as fh:
                    self._send(200, fh.read(), "image/x-icon")
            elif route.startswith("/static/") and "/.." not in route:
                path = os.path.join(STATIC, os.path.basename(route))
                if os.path.isfile(path):
                    with open(path, "rb") as fh:
                        self._send(200, fh.read(), KINDS.get(os.path.splitext(path)[1], "application/octet-stream"))
                else:
                    self._send(404, {"error": "not found"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            route = self.path.split("?")[0]
            if not self._gate(route):
                return
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                return self._send(403, {"error": "other websites may not write to your journal"})
            if route == "/api/phone/reset":
                if self._remote():
                    return self._send(403, {"error": "only on the computer"})
                app.phone.reset()
                return self._send(200, app.phone.info())
            try:
                n = int(self.headers.get("Content-Length") or 0)
                d = json.loads(self.rfile.read(n) or b"{}")
                self._send(200, app.action(route, d, self._remote()))
            except KeyError as e:
                self._send(404 if str(e).strip("'").startswith("/") else 400, {"error": f"missing {e}"})
            except (ValueError, StopIteration) as e:
                self._send(400, {"error": str(e) or "no such open trade"})
            except RuntimeError as e:                       # broker login/keys/refusal: say exactly what happened
                self._send(502, {"error": str(e)})

        def log_message(self, *args):
            pass

    return Handler


def browser_for_app() -> str | None:
    """Edge or Chrome, which can open a page as its own app window (no tabs, no address bar)."""
    names = ["msedge", "microsoft-edge", "google-chrome", "chrome", "chromium", "chromium-browser"]
    found = [shutil.which(n) for n in names]
    if sys.platform == "win32":
        for root in filter(None, [os.environ.get(k) for k in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA")]):
            found += [os.path.join(root, "Microsoft", "Edge", "Application", "msedge.exe"),
                      os.path.join(root, "Google", "Chrome", "Application", "chrome.exe")]
    elif sys.platform == "darwin":
        found += ["/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    return next((f for f in found if f and os.path.isfile(f)), None)


def open_window(url: str, app_window: bool) -> None:
    exe = browser_for_app() if app_window else None
    if exe:
        subprocess.Popen([exe, f"--app={url}", "--window-size=1280,900"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        webbrowser.open(url)


def already_running(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Trade Copilot app")
    ap.add_argument("--config", default="copilot.json")
    ap.add_argument("--folder", default=".", help="where your journal is kept")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--refresh", type=float, default=5.0, help="minutes between price updates")
    ap.add_argument("--open", action="store_true", help="open it in a browser tab")
    ap.add_argument("--app", action="store_true", help="open it as its own app window (Edge or Chrome)")
    ap.add_argument("--phone", action="store_true", help='let paired phones on your Wi-Fi open it (same as "phone": true)')
    ap.add_argument("--auto-live", action="store_true",
                    help='let automatic mode send real orders (also needs "auto": {"mode": "live"} and a live broker)')
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    url = f"http://localhost:{a.port}"
    if (a.app or a.open) and already_running(a.port):
        print(f"Trade Copilot is already running: opening {url}")
        return open_window(url, a.app)
    cfg = CopilotConfig.load(a.config)
    phone_on = a.phone or cfg.phone
    app = App(Desk(cfg, a.folder), a.refresh, phone=Phone(a.folder, phone_on, a.port), auto_live=a.auto_live)
    au = app.auto.summary()
    if au["enabled"]:
        print(f"Automatic mode is ON ({au['mode']}). Pause it with the button, or create a file named STOP_AUTO in "
              f"{os.path.abspath(a.folder)}." + (" " + au["note"] if au["note"] else ""))
    threading.Thread(target=app.loop, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0" if phone_on and a.host == "127.0.0.1" else a.host, a.port), make_handler(app))
    if phone_on:
        ip = lan_ip()
        print(f"Phone access is on{' at http://' + ip + ':' + str(a.port) if ip else ' (no Wi-Fi address found)'}: "
              "press 'On your phone' in the Copilot and scan the code. If Windows asks, allow Private networks only.")
    print(f"Trade Copilot: {url}   (first load downloads history and can take a few minutes)")
    print("Keep this window open while you use it; close it (or Ctrl+C) to stop the Copilot and its alerts.")
    if a.app or a.open:
        open_window(url, a.app)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
