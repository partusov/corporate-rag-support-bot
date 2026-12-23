"""Minimal Telegram Bot API integration template (environment-only token)."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any

from src.bot_engine import SupportBotEngine


class TelegramSupportBot:
    """Thin Telegram long-polling wrapper around SupportBotEngine."""

    def __init__(self, token: str | None = None, engine: SupportBotEngine | None = None) -> None:
        self.token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
        if not self.token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN environment variable is required.")
        self.api_base = f"https://api.telegram.org/bot{self.token}"
        self.engine = engine or SupportBotEngine()

    def _call_api(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.api_base}/{method}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def handle_text(self, text: str) -> str:
        response = self.engine.answer(text)
        return response.answer

    def run_polling(self) -> None:
        offset = 0
        while True:
            updates = self._call_api("getUpdates", {"offset": offset, "timeout": 25})
            for item in updates.get("result", []):
                offset = item["update_id"] + 1
                msg = item.get("message") or {}
                chat_id = (msg.get("chat") or {}).get("id")
                text = msg.get("text")
                if chat_id and text:
                    reply = self.handle_text(text)
                    self._call_api("sendMessage", {"chat_id": chat_id, "text": reply})
            time.sleep(0.5)


if __name__ == "__main__":
    TelegramSupportBot().run_polling()
