"""Comms phase — may people reach him on Telegram?"""
from __future__ import annotations

import re
from pathlib import Path

from .config_model import set_by_dotted
from .inference import upsert_secret
from .preflight import Result
from .prompts import Prompter, StdinPrompter
from .ui import cprint

# BotFather emits tokens shaped like `<8-10 digit bot id>:<35-character secret>`
# (numeric chat id : alphanumeric secret). Strict enough to catch fat-fingered keys.
TELEGRAM_TOKEN_RE = re.compile(r"^\d{8,}:[A-Za-z0-9_-]{30,}$")


def run_comms_phase(*, install_root: Path, default: bool = False, prompter: Prompter | None = None) -> list[Result]:
    """Ask whether he should answer on Telegram, and for the bot's token. `default` asks nothing: he is reached in
    the console.
    """
    prompter = prompter or StdinPrompter()
    config = install_root / "titan_hcl" / "config.toml"

    if not default:
        cprint("  You can always talk to him in his console. He can also answer on Telegram.", role="text_strong")
        cprint("  For that he needs a bot of his own: @BotFather (https://t.me/BotFather) → /newbot gives you its token.",
               role="text_muted")
        cprint("  Whoever finds the bot can write to it, and every answer uses your model account.", role="text_muted")
    if default or not prompter.confirm("enable_telegram", "Should he answer on Telegram?", default_yes=False):
        set_by_dotted(config, "channels.telegram_enabled", "false")
        return [Result("telegram", "ok", "not used — add it later: docs/comm-channels.md")]

    token = prompter.until(
        "telegram_bot_token", "Telegram bot token",
        validate=lambda s: bool(TELEGRAM_TOKEN_RE.match(s)),
        hint="expected format: '<numeric_id>:<alphanumeric>' (≥30 char secret)",
        secret=True)
    upsert_secret("channels", "telegram_bot_token", token)
    if not set_by_dotted(config, "channels.telegram_enabled", "true"):
        return [Result("telegram", "warn", f"the token is saved, but {config} could not be changed",
                       "Set telegram_enabled = true under [channels], then: python3 -m scripts.setup_titan repair")]
    return [Result("telegram", "ok", "bot token → ~/.titan/secrets.toml [channels]; switched on")]
