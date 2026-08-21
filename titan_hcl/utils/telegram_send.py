"""One Telegram sender, whose contract is: **the message gets delivered.**

**The defect this closes (T1, 2026-08-21).** Titan's backups had been halted
since at least 05:06 — `restore_full status=halted halt=apply_failed`, "chain
DATA corrupt" — and §24.12 was correctly refusing to ship a staged event. The
Maker never learned any of it, because the alert carrying the news was rejected
on delivery::

    [MakerAlert] Telegram POST non-200: 400 {"ok":false,"error_code":400,
      "description":"Bad Request: can't parse entities: Can't find end of the
      entity starting at byte offset 135"}

Byte 135 of that alert lands exactly on ``apply_failed``. Both senders posted
``parse_mode="Markdown"`` with no escaping, and a lone ``_`` opens an italic
entity that is never closed.

**Why this is severe out of proportion to its size.** The channel failed
*selectively*, and in the worst possible direction: snake_case is how this
codebase names every diagnostic — ``apply_failed``, ``shm_pid_dead``,
``restore_full`` — so the alerts carrying real technical detail are exactly the
ones Telegram refuses, while cosmetic ones ("Titan disk — T1 at 90%") arrive
perfectly. The Maker therefore saw disk warnings all day and never saw
"backups HALTED". An alerting channel that drops the important messages and
delivers the trivial ones is worse than one that is simply down, because it
looks like it is working.

**The rule: formatting is best-effort, delivery is mandatory.** When Telegram
rejects a message *for how it is formatted*, we resend it unformatted. The
Maker gets slightly uglier text instead of silence.

**Escaping was considered and rejected.** Several callers format deliberately
(``observatory_watchdog.sh`` sends ``*Observatory Issue*``), so a blanket
escaper would break them; and an escaper has to enumerate every character
Telegram may treat as an entity — a list that is version-dependent and has
already changed between Markdown and MarkdownV2. Falling back on rejection
needs no such list, and covers entity rules that do not exist yet.

Failures that are *not* about formatting (401, 429, network) are returned
as-is: retrying those unformatted would duplicate load and hide the real cause.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional, Tuple

logger = logging.getLogger(__name__)

#: Substrings that identify a Telegram rejection caused by message FORMATTING.
#: Matched case-insensitively against the response body.
ENTITY_ERROR_MARKERS: Tuple[str, ...] = (
    "can't parse entities",
    "cant parse entities",
    "can't find end of the entity",
    "unsupported start tag",
    "reserved and must be escaped",
    "character '_' is reserved",
)

#: Telegram's hard cap is 4096; leave room for the ellipsis.
MAX_TEXT = 4000

PostFn = Callable[[dict], Tuple[int, str]]


def _is_formatting_rejection(status: int, body: str) -> bool:
    if status != 400:
        return False
    low = (body or "").lower()
    return any(m in low for m in ENTITY_ERROR_MARKERS)


def _default_post(token: str, timeout: float) -> PostFn:
    def _post(payload: dict) -> Tuple[int, str]:
        import httpx
        r = httpx.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json=payload, timeout=timeout,
        )
        return r.status_code, r.text
    return _post


def send_telegram(
    token: str,
    chat_id: str,
    text: str,
    *,
    parse_mode: Optional[str] = "Markdown",
    disable_web_page_preview: bool = True,
    timeout: float = 10.0,
    post: Optional[PostFn] = None,
    context: str = "",
) -> bool:
    """Send `text`, falling back to unformatted if Telegram rejects the entities.

    Returns True iff Telegram accepted the message. `post` is injectable so the
    fallback can be tested without a network.
    """
    if not token or not chat_id:
        logger.warning("[telegram] no credentials — dropping message %s", context)
        return False

    if len(text) > MAX_TEXT:
        text = text[: MAX_TEXT - 3] + "..."

    poster = post or _default_post(token, timeout)

    payload = {
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": disable_web_page_preview,
    }
    if parse_mode:
        payload["parse_mode"] = parse_mode

    try:
        status, body = poster(payload)
    except Exception as e:  # noqa: BLE001 — delivery is best-effort by nature
        logger.warning("[telegram] send failed %s: %s: %s", context, type(e).__name__, e)
        return False

    if status == 200:
        return True

    if not _is_formatting_rejection(status, body):
        logger.warning("[telegram] non-200 %s: %d %s", context, status, (body or "")[:200])
        return False

    # THE WHOLE POINT: the message is fine, only its formatting was rejected.
    plain = dict(payload)
    plain.pop("parse_mode", None)
    try:
        status2, body2 = poster(plain)
    except Exception as e:  # noqa: BLE001
        logger.warning("[telegram] plain retry failed %s: %s: %s",
                       context, type(e).__name__, e)
        return False

    if status2 == 200:
        logger.info(
            "[telegram] delivered UNFORMATTED %s — Telegram rejected the markup "
            "(%s). The message body is intact; only styling was dropped.",
            context, (body or "")[:120])
        return True

    logger.warning("[telegram] plain retry non-200 %s: %d %s",
                   context, status2, (body2 or "")[:200])
    return False
