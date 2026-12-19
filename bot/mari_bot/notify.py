"""Optional Telegram messages. Set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID to turn them on."""
from __future__ import annotations

import json
import logging
import os
import urllib.request

log = logging.getLogger("mari.notify")


class Notifier:
    def __init__(self):
        self.token = os.environ.get("TELEGRAM_TOKEN")
        self.chat = os.environ.get("TELEGRAM_CHAT_ID")

    def send(self, text: str) -> None:
        log.info(text)
        if not (self.token and self.chat):
            return
        try:
            body = json.dumps({"chat_id": self.chat, "text": text}).encode()
            req = urllib.request.Request(f"https://api.telegram.org/bot{self.token}/sendMessage", body,
                                         {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()
        except Exception as e:
            log.warning("telegram failed: %s", e)
