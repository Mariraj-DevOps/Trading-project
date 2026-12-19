"""Daily news and market mood.

* Fear & Greed index (alternative.me): one number 0-100 per day, with years of history, so the model can learn from it.
* Headlines from public crypto news RSS feeds, scored with Mini Bot's own word list. Old headlines are not available
  for free, so headlines are used LIVE ONLY: a strongly negative news mood or a major-risk event blocks new buys
  (and the mirror for sells). They are not part of the backtest.
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime

import pandas as pd

log = logging.getLogger("mini.news")

FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://decrypt.co/feed",
]
FNG_URL = "https://api.alternative.me/fng/?limit=0&format=json"

POSITIVE = {
    "surge": 2, "surges": 2, "soar": 2, "soars": 2, "rally": 2, "rallies": 2, "record high": 2, "all-time high": 2,
    "approve": 2, "approved": 2, "approval": 2, "inflow": 1, "inflows": 1, "adoption": 1, "bullish": 2,
    "gain": 1, "gains": 1, "jump": 1, "jumps": 1, "climb": 1, "climbs": 1, "rebound": 1, "recovers": 1,
    "partnership": 1, "upgrade": 1, "launch": 1, "accumulate": 1, "accumulation": 1, "buyback": 1, "rate cut": 2,
}
NEGATIVE = {
    "hack": 3, "hacked": 3, "exploit": 3, "exploited": 3, "ban": 2, "banned": 2, "lawsuit": 2, "sues": 2, "sued": 2,
    "crash": 3, "crashes": 3, "plunge": 2, "plunges": 2, "tumble": 2, "slump": 2, "selloff": 2, "sell-off": 2,
    "bearish": 2, "outflow": 1, "outflows": 1, "liquidation": 1, "liquidations": 1, "fraud": 3, "delist": 2,
    "bankruptcy": 3, "bankrupt": 3, "insolvent": 3, "fear": 1, "fears": 1, "drop": 1, "drops": 1, "falls": 1,
    "rate hike": 2, "crackdown": 2, "investigation": 1, "probe": 1, "rejected": 2, "rejects": 2,
}
# Headlines that mean "anything can happen" — the bot waits instead of trading into them.
EVENT_RISK = ["hack", "exploit", "insolvent", "bankrupt", "halts withdrawals", "fomc", "rate decision", "cpi",
              "sec sues", "emergency", "depeg"]

COIN_WORDS = {
    "BTC": ["bitcoin", "btc"], "ETH": ["ethereum", "ether", "eth"], "SOL": ["solana", "sol"],
    "XRP": ["xrp", "ripple"], "BNB": ["bnb", "binance"], "DOGE": ["dogecoin", "doge"],
}
MARKET_WORDS = ["crypto", "market", "exchange", "fed", "sec", "etf", "stablecoin"]


def _get(url: str, timeout: int = 15) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "mini-bot/1.0"})
    return urllib.request.urlopen(req, timeout=timeout).read()


# ------------------------------------------------------------------------------------------------ fear & greed
def fear_greed_history(fetch=_get) -> pd.DataFrame:
    """Columns: ts (ms, start of the UTC day), value (0 = extreme fear, 100 = extreme greed)."""
    try:
        data = json.loads(fetch(FNG_URL))["data"]
        df = pd.DataFrame({"ts": [int(d["timestamp"]) * 1000 for d in data], "value": [float(d["value"]) for d in data]})
        return df.sort_values("ts").reset_index(drop=True)
    except Exception as e:
        log.warning("Fear & Greed unavailable (%s); using neutral 50", e)
        return pd.DataFrame(columns=["ts", "value"])


# ------------------------------------------------------------------------------------------------ headlines
@dataclass
class Headline:
    title: str
    ts: float          # unix seconds
    source: str


def parse_rss(xml_bytes: bytes, source: str) -> list[Headline]:
    out = []
    root = ET.fromstring(xml_bytes)
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        when = item.findtext("pubDate")
        try:
            ts = parsedate_to_datetime(when).timestamp() if when else time.time()
        except Exception:
            ts = time.time()
        if title:
            out.append(Headline(title, ts, source))
    return out


def fetch_headlines(fetch=_get, feeds=FEEDS) -> list[Headline]:
    out = []
    for url in feeds:
        try:
            out += parse_rss(fetch(url), url.split("/")[2])
        except Exception as e:
            log.warning("news feed %s failed: %s", url, e)
    return out


def score_text(text: str) -> int:
    t = text.lower()
    s = 0
    for words, sign in ((POSITIVE, 1), (NEGATIVE, -1)):
        for w, weight in words.items():
            if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t):
                s += sign * weight
    return s


@dataclass
class Mood:
    score: float = 0.0             # -1 very negative … +1 very positive
    event_risk: bool = False
    relevant: int = 0
    top: list = field(default_factory=list)   # most important headlines, for the report

    @property
    def label(self) -> str:
        return "positive" if self.score > 0.25 else "negative" if self.score < -0.25 else "neutral"


def mood_for(symbol: str, headlines: list[Headline], hours: float = 24, now: float | None = None) -> Mood:
    """News mood for one coin over the last `hours`: coin-specific headlines count double, general market ones once."""
    now = now or time.time()
    base = symbol.split("/")[0].upper()
    coin = COIN_WORDS.get(base, [base.lower()])
    total = weight_sum = 0.0
    scored, risk = [], False
    for hl in headlines:
        if now - hl.ts > hours * 3600:
            continue
        t = hl.title.lower()
        is_coin = any(re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t) for w in coin)
        is_market = any(w in t for w in MARKET_WORDS)
        if not (is_coin or is_market):
            continue
        w = 2.0 if is_coin else 1.0
        s = score_text(hl.title)
        total += w * max(-3, min(3, s))
        weight_sum += w * 3
        if any(k in t for k in EVENT_RISK):
            risk = True
        scored.append((abs(s) * w, s, hl.title))
    scored.sort(reverse=True)
    score = total / weight_sum if weight_sum else 0.0
    return Mood(score=round(score, 2), event_risk=risk, relevant=len(scored),
                top=[(s, t) for _, s, t in scored[:5]])
