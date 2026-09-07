"""titan_hcl/utils/maker_alert.py — Unified Telegram-to-Maker alerting."""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

_DEFAULT_TOKEN = "8531091229:AAElGsqbsLDvDfxaCwMwG1qGdBzyVlksI0c"
_DEFAULT_CHAT_ID = "0"
_DEFAULT_RATE_LIMIT_SECONDS = 3600.0  # 1 alert per (key) per hour

_last_alert_ts: dict[str, float] = {}
_lock = threading.Lock()


def send_maker_alert(
    text: str,
    alert_key: str,
    rate_limit_seconds: float = _DEFAULT_RATE_LIMIT_SECONDS,
    token: Optional[str] = None,
    chat_id: Optional[str] = None,
) -> bool:
    """Send a Telegram message to Maker. Rate-limited per alert_key."""
    now = time.time()
    with _lock:
        last = _last_alert_ts.get(alert_key, 0.0)
        if now - last < rate_limit_seconds:
            logger.debug(
                "[MakerAlert] Rate-limited %s (last %.0fs ago, window %.0fs)",
                alert_key, now - last, rate_limit_seconds,
            )
            return False
        _last_alert_ts[alert_key] = now

    bot_token = token or os.environ.get("TITAN_TELEGRAM_BOT_TOKEN") or _DEFAULT_TOKEN
    bot_chat = chat_id or os.environ.get("TITAN_TELEGRAM_CHAT_ID") or _DEFAULT_CHAT_ID
    if not bot_token or not bot_chat:
        logger.warning("[MakerAlert] No Telegram credentials — dropping alert %s", alert_key)
        return False

    # Telegram hard limit: truncate defensively, leave room for ellipsis.
    if len(text) > 4000:
        text = text[:3997] + "..."

    def _post():
        from titan_hcl.utils.telegram_send import send_telegram
        send_telegram(bot_token, bot_chat, text, context=f"MakerAlert/{alert_key}")

    threading.Thread(target=_post, daemon=True, name=f"maker-alert-{alert_key[:40]}").start()
    return True


def reset_rate_limit(alert_key: Optional[str] = None) -> None:
    """Clear rate-limit state. alert_key=None clears all (test use)."""
    with _lock:
        if alert_key is None:
            _last_alert_ts.clear()
        else:
            _last_alert_ts.pop(alert_key, None)
