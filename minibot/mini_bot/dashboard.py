"""Trend Portfolio dashboard — a page in your browser showing what the bot is doing.

    python -m mini_bot.dashboard                 # then open http://localhost:8765
    python -m mini_bot.dashboard --open          # opens the browser for you
    python -m mini_bot.dashboard --folder D:\\bot --port 9000

It only READS the bot's files (trend_view.json, trend_orders.txt, trend_trades.csv) in the folder where the bot
runs; it never places or changes orders. Run the bot as usual in another window: the page refreshes every minute.
Listens on this computer only (127.0.0.1) unless you pass --host.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = os.path.join(os.path.dirname(__file__), "dashboard.html")


def read_orders(path: str, limit: int = 60) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            date, _, text = line.partition("  ")
            out.append({"date": date.strip(), "text": text.strip() or date.strip()})
    return out[-limit:]


def read_trades(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("lots", "entry", "exit", "R"):
            try:
                r[k] = float(r[k])
            except (KeyError, TypeError, ValueError):
                r[k] = None
        if r.get("lots") is not None and r.get("entry") is not None and r.get("exit") is not None:
            side = 1 if r.get("side") == "buy" else -1
            r["pnl"] = side * (r["exit"] - r["entry"]) * r["lots"]
    return rows


def snapshot(folder: str) -> dict:
    view = None
    path = os.path.join(folder, "trend_view.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            view = json.load(fh)
    return {"view": view,
            "orders": read_orders(os.path.join(folder, "trend_orders.txt")),
            "trades": read_trades(os.path.join(folder, "trend_trades.csv"))}


def make_handler(folder: str):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str) -> None:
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
            elif route == "/api/view":
                try:
                    body = json.dumps(snapshot(folder), default=float).encode()
                    self._send(200, body, "application/json")
                except Exception as e:                     # half-written file etc.: the page retries next minute
                    self._send(503, json.dumps({"error": str(e)}).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *args):                      # keep the console quiet
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Trend Portfolio dashboard")
    ap.add_argument("--folder", default=".", help="the folder the bot runs in")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--open", action="store_true", help="open the browser")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(os.path.abspath(a.folder)))
    url = f"http://localhost:{a.port}"
    print(f"Dashboard: {url}   (reading {os.path.abspath(a.folder)}; Ctrl+C to stop)")
    if not os.path.exists(os.path.join(a.folder, "trend_view.json")):
        print("No trend_view.json yet — run the bot once (python -m mini_bot.trend_bot --config ...) to fill the page.")
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
