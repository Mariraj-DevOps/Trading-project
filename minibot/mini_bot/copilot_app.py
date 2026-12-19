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
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .copilot import CopilotConfig
from .desk import Desk

log = logging.getLogger("mini.copilot_app")
PAGE = os.path.join(os.path.dirname(__file__), "copilot.html")


class App:
    def __init__(self, desk: Desk, refresh_minutes: float = 5.0):
        self.desk, self.every = desk, refresh_minutes * 60
        self.lock = threading.Lock()
        self.error: str | None = None
        self.loading = False

    def refresh(self) -> None:
        self.loading = True
        try:
            self.desk.refresh()
            self.error = None
        except Exception as e:                       # keep serving the last good board
            log.exception("refresh failed")
            self.error = f"Couldn't update prices: {e}"
        finally:
            self.loading = False

    def loop(self) -> None:
        while True:
            self.refresh()
            time.sleep(self.every)

    def state(self) -> dict:
        if self.desk.updated is None:
            return {"ready": False, "loading": self.loading, "error": self.error}
        with self.lock:
            b = self.desk.board()
        b.update(ready=True, loading=self.loading, error=self.error, coach=self.desk.coach(),
                 journal=self.desk.journal()[-200:],
                 markets=sorted({(m, tf) for m, tf in self.desk.feats}))
        return b

    def action(self, route: str, d: dict) -> dict:
        with self.lock:
            if route == "/api/open":
                return {"trade": self.desk.open_trade(d)}
            if route == "/api/close":
                return {"trade": self.desk.close_trade(d["id"], float(d["price"]), d.get("reason", ""))}
            if route == "/api/stop":
                return {"trade": self.desk.move_stop(d["id"], float(d["stop"]))}
            if route == "/api/check":
                return self.desk.check_idea(d["market"], d["tf"], int(d["side"]))
        raise KeyError(route)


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
