"""News watch for the Copilot: recent headlines for the markets you hold or are about to trade.

Two free sources, no keys:
  * Google News RSS, set to India (covers NSE sectors such as "Bank Nifty" well)
  * Yahoo Finance news search (global markets, forex, commodities, crypto)

Each market is searched with plain words (its "news" setting in copilot.json, or a sensible default such as
"Bitcoin" for BTCUSDT). Headlines are for awareness only: they were not part of the tested edge, and the Copilot
never changes a permission because of one.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

log = logging.getLogger("mini.headlines")

COINS = {"BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana", "BNB": "BNB crypto", "XRP": "XRP", "ADA": "Cardano",
         "DOGE": "Dogecoin", "LINK": "Chainlink", "AVAX": "Avalanche AVAX", "LTC": "Litecoin"}
AGENT = "Mozilla/5.0 (compatible; trade-copilot)"


def query_for(name: str, spec: dict) -> str:
    """The words to search for a market: its "news" setting, else a coin's name, else the market's name."""
    if spec.get("news"):
        return spec["news"]
    if spec.get("group") == "crypto":
        base = re.sub(r"(USDT|USDC|USD|BUSD)$", "", name)
        return COINS.get(base, base)
    return name


def _get(url: str, timeout: int = 12) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _item(title: str, source: str, link: str, ts_ms: int) -> dict:
    title = re.sub(r"\s+", " ", title or "").strip()
    return {"id": hashlib.sha1(re.sub(r"\W+", "", title.lower()).encode()).hexdigest()[:12],
            "title": title, "source": (source or "").strip(), "link": link if str(link).startswith("http") else "",
            "time": int(ts_ms)}


def google(query: str, get=_get) -> list[dict]:
    url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(query + " when:3d")
           + "&hl=en-IN&gl=IN&ceid=IN:en")
    out = []
    for it in ET.fromstring(get(url)).iter("item"):
        title, src = it.findtext("title") or "", it.findtext("source") or ""
        if src and title.endswith(" - " + src):                  # Google puts " - Publisher" after the title
            title = title[: -len(src) - 3]
        try:
            ts = int(parsedate_to_datetime(it.findtext("pubDate")).timestamp() * 1000)
        except (TypeError, ValueError):
            continue
        out.append(_item(title, src, it.findtext("link") or "", ts))
    return out


def yahoo(query: str, get=_get) -> list[dict]:
    url = ("https://query1.finance.yahoo.com/v1/finance/search?quotesCount=0&newsCount=8&q="
           + urllib.parse.quote(query))
    d = json.loads(get(url))
    return [_item(n.get("title", ""), n.get("publisher", ""), n.get("link", ""), int(n["providerPublishTime"]) * 1000)
            for n in d.get("news", []) if n.get("providerPublishTime")]


class NewsWatch:
    """Keeps the latest headlines per market and remembers which ones you were already told about."""

    def __init__(self, folder: str, sources=(google, yahoo), every_minutes: float = 20, keep_hours: float = 72):
        self.path = os.path.join(folder, "copilot_news.json")
        self.sources, self.every, self.keep = sources, every_minutes * 60_000, keep_hours * 3_600_000
        saved = json.load(open(self.path)) if os.path.exists(self.path) else {}
        self.seen: dict = saved.get("seen", {})               # id -> when first seen (ms)
        self.items: dict = saved.get("items", {})             # market -> [items], newest first
        self.last: dict = saved.get("last", {})               # market -> when last fetched (ms)

    def due(self, market: str, now: int) -> bool:
        return now - self.last.get(market, 0) >= self.every

    def update(self, queries: dict, now: int) -> dict:
        """Fetch markets that are due. Returns {market: [items not seen before]}, newest first."""
        fresh = {}
        for market, q in queries.items():
            if not self.due(market, now):
                continue
            got, ok = {}, False
            for src in self.sources:
                try:
                    for it in src(q):
                        if it["title"] and now - it["time"] <= self.keep and it["time"] <= now + 3_600_000:
                            got.setdefault(it["id"], it)
                    ok = True
                except Exception as e:                       # one source down is fine; say so in the log only
                    log.info("news for %s from %s failed: %s", market, getattr(src, "__name__", src), e)
            if not ok:
                continue
            self.last[market] = now
            items = sorted(got.values(), key=lambda x: -x["time"])[:12]
            fresh[market] = [it for it in items if it["id"] not in self.seen]
            for it in items:
                self.seen.setdefault(it["id"], now)
            self.items[market] = items
        cutoff = now - 14 * 86_400_000
        self.seen = {k: v for k, v in self.seen.items() if v >= cutoff}
        if fresh:
            self._save()
        return fresh

    def latest(self, market: str, n: int = 4) -> list[dict]:
        return self.items.get(market, [])[:n]

    def _save(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"seen": self.seen, "items": self.items, "last": self.last}, fh)
        os.replace(tmp, self.path)
