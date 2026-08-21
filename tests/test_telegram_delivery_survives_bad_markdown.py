"""Falsifier: an alert must never be lost because of how it is FORMATTED.

THE INCIDENT (T1, 2026-08-21). Titan's backups had been HALTED since at least
05:06 — `restore_full status=halted halt=apply_failed`, "chain DATA corrupt" —
and §24.12 was correctly refusing to ship. The Maker was never told, because
the alert that carries that news died on delivery:

    [MakerAlert] Telegram POST non-200: 400 {"ok":false,"error_code":400,
      "description":"Bad Request: can't parse entities: Can't find end of the
      entity starting at byte offset 135"}

Byte 135 of that message lands exactly on `apply_failed`. Both senders post
`parse_mode: "Markdown"` (`maker_alert.py:89`, `maker_notify.py:167`) with no
escaping, and a lone `_` opens an italic entity that never closes.

The consequence is the worst possible shape for an alerting channel: it fails
*selectively*, on exactly the messages that carry technical detail. Snake_case
is how this codebase names everything — `apply_failed`, `shm_pid_dead`,
`restore_full` — so the alerts that matter most are the ones that cannot be
delivered, while cosmetic ones ("Titan disk — T1 at 90%") arrive perfectly.
That is why the Maker saw disk warnings all day and never saw "backups halted".

THE RULE this pins: **formatting is best-effort; delivery is mandatory.** On a
formatting rejection the message is re-sent unformatted rather than dropped.
Escaping was rejected as the fix: several callers use Markdown deliberately
(`observatory_watchdog.sh` sends `*Observatory Issue*`), and an escaper must
know every character Telegram may treat as an entity — today's and tomorrow's.
Falling back on rejection needs no such list.
"""
from __future__ import annotations

import pytest

from titan_hcl.utils.telegram_send import ENTITY_ERROR_MARKERS, send_telegram


class _FakeTelegram:
    """Rejects Markdown exactly the way the real API did on 2026-08-21."""

    def __init__(self, *, reject_markdown: bool = True):
        self.reject_markdown = reject_markdown
        self.calls: list[dict] = []

    def __call__(self, payload: dict):
        self.calls.append(dict(payload))
        if self.reject_markdown and payload.get("parse_mode"):
            return 400, ('{"ok":false,"error_code":400,"description":"Bad Request: '
                         'can\'t parse entities: Can\'t find end of the entity '
                         'starting at byte offset 135"}')
        return 200, '{"ok":true}'


BAD = ("⚠️ §24 backup self-heal: forcing a labeled baseline (diff-base recovery) "
       "— chained mirror reconstruct: chain DATA corrupt (apply_failed).")


def test_the_real_message_is_delivered_despite_unbalanced_markdown():
    """THE FALSIFIER — the exact message that was lost must now land."""
    fake = _FakeTelegram()
    assert send_telegram("tok", "chat", BAD, post=fake) is True, (
        "the alert was dropped — this is the 2026-08-21 silent failure, where "
        "'backups HALTED' never reached the Maker")
    assert len(fake.calls) == 2, f"expected a formatted try then a plain retry: {fake.calls}"
    assert fake.calls[0].get("parse_mode") == "Markdown"
    assert "parse_mode" not in fake.calls[1], "the retry must drop parse_mode entirely"


def test_the_retry_preserves_the_text_exactly():
    """A fallback that mangles the message is not a fallback."""
    fake = _FakeTelegram()
    send_telegram("tok", "chat", BAD, post=fake)
    assert fake.calls[1]["text"] == BAD, "the plain retry altered the message body"


def test_wellformed_markdown_still_renders():
    """Don't punish the callers who format deliberately (the watchdog does)."""
    fake = _FakeTelegram(reject_markdown=False)
    assert send_telegram("tok", "chat", "*Observatory Issue*", post=fake) is True
    assert len(fake.calls) == 1, "a message Telegram accepted must not be re-sent"
    assert fake.calls[0]["parse_mode"] == "Markdown"


def test_a_non_formatting_failure_is_not_retried_blindly():
    """A 401/429 is not a formatting problem; retrying unformatted would just
    duplicate load and hide the real cause."""
    class _Unauthorized:
        def __init__(self): self.calls = []
        def __call__(self, payload):
            self.calls.append(payload)
            return 401, '{"ok":false,"error_code":401,"description":"Unauthorized"}'

    fake = _Unauthorized()
    assert send_telegram("tok", "chat", BAD, post=fake) is False
    assert len(fake.calls) == 1, "a 401 must not trigger the formatting fallback"


def test_entity_markers_cover_the_observed_wording():
    assert any(m in "Bad Request: can't parse entities: Can't find end of the entity"
               for m in ENTITY_ERROR_MARKERS)


def test_both_product_senders_route_through_the_helper():
    """WIRING TEST (RULE 2) — the helper is useless if the senders bypass it."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "titan_hcl" / "utils"
    for name in ("maker_alert.py", "maker_notify.py"):
        src = (root / name).read_text()
        assert "telegram_send" in src, (
            f"{name} does not use the shared sender — its alerts can still be "
            "dropped for containing an underscore")
        assert '"parse_mode": "Markdown"' not in src, (
            f"{name} still hand-rolls parse_mode; formatting must be the "
            "helper's decision so the fallback always applies")
