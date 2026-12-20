"""titan_hcl/utils/maker_telegram.py — which Telegram bot carries Titan's alerts to the Maker."""
from __future__ import annotations

import os
import sys
from typing import Optional

from titan_hcl.params import get_params


def _pick(section: str, *keys: str) -> Optional[str]:
    sec = get_params(section)
    if isinstance(sec, dict):
        for k in keys:
            v = sec.get(k)
            if v:
                return str(v)
    return None


def resolve_maker_telegram_creds(token: Optional[str] = None,
                                 chat_id: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
    """(bot_token, chat_id) for an alert to the Maker, or None for whichever is not configured."""
    bot_token = (token
                 or os.environ.get("TITAN_TELEGRAM_BOT_TOKEN")
                 or _pick("console", "telegram_bot_token", "bot_token")
                 or _pick("channels", "telegram_bot_token", "bot_token"))
    bot_chat = (chat_id
                or os.environ.get("TITAN_TELEGRAM_CHAT_ID")
                or _pick("console", "alert_chat_id", "maker_telegram_id")
                or _pick("maker_relationship", "maker_telegram_id"))
    return (bot_token or None), (str(bot_chat) if bot_chat else None)


def main(argv: Optional[list[str]] = None) -> int:
    """`python -m titan_hcl.utils.maker_telegram "<message>"` — send one alert, for the shell watchdogs."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or not args[0].strip():
        print('usage: python -m titan_hcl.utils.maker_telegram "<message>"', file=sys.stderr)
        return 2
    bot_token, bot_chat = resolve_maker_telegram_creds()
    if not bot_token or not bot_chat:
        print("maker_telegram: no Telegram bot or chat id is configured (~/.titan/secrets.toml [console] or [channels]) — "
              "the alert was NOT sent", file=sys.stderr)
        return 2
    from titan_hcl.utils.telegram_send import send_telegram
    return 0 if send_telegram(bot_token, bot_chat, args[0], context="MakerTelegram/cli") else 1


if __name__ == "__main__":
    raise SystemExit(main())
