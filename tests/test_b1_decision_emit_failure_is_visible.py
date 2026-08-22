"""Falsifier: the B.1 decision emit must not fail silently.

`_emit_nonverifiable_decision` is the SOLE producer of the `reasoning_id` that
carries `TURN_REASONING_RECORD` — and that event is what the Maker-fact
extractor gate rides on (`synthesis_worker.py:4816/4882`). So a failure here
disables the whole chain while every upstream check still logs success:
`_router_active` True, `_self_learning_enabled` True, a decision made and
logged (`[PreHook] outer-policy → …`). Nothing looks wrong.

It was `logger.debug(...)`, invisible at production log level. That is why
`BUG-MAKER-FACT-EXTRACTOR-GATE-DEAD` survived two months of "the gate never
opens" with no explanation available — the explanation was being written to a
level nobody reads.

A swallowed exception on a load-bearing path must be visible and countable.
"""
from __future__ import annotations

import logging

import pytest

from titan_hcl.modules import agno_hooks


class _BrokenBus:
    def publish(self, _msg):
        raise RuntimeError("bus is wedged")


class _Plugin:
    bus = _BrokenBus()


def test_emit_failure_is_reported_at_warning_not_debug(caplog):
    """THE FALSIFIER — drive the real function with a failing bus."""
    caplog.set_level(logging.WARNING)
    rid = agno_hooks._emit_nonverifiable_decision(
        _Plugin(), [0.0] * 30, 0, "some prompt", "maker")

    assert rid is None, "a failed emit must still return None (never break chat)"
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "B.1" in text and "FAILED" in text, (
        "the emit failure produced no WARNING. It is the sole producer of the "
        "reasoning_id behind TURN_REASONING_RECORD, so a silent failure here "
        "kills the Maker-fact gate with every upstream check still reporting "
        f"success. Captured: {text[:200]!r}")


def test_the_failure_names_what_it_breaks_downstream():
    """A warning that says only 'skipped' sends the reader nowhere."""
    import inspect
    src = inspect.getsource(agno_hooks._emit_nonverifiable_decision)
    assert "swallow_warn" in src, "not routed through the countable-swallow helper"
    for token in ("reasoning_id", "TURN_REASONING_RECORD", "Maker-fact"):
        assert token in src, (
            f"the failure message does not mention {token!r} — the next reader "
            "gets an error with no map to the thing it disabled")


def test_a_successful_emit_still_returns_a_reasoning_id():
    """COUNTERWEIGHT — don't turn the happy path into a warning."""
    published = []

    class _OkBus:
        def publish(self, msg):
            published.append(msg)

    class _P:
        bus = _OkBus()

    rid = agno_hooks._emit_nonverifiable_decision(
        _P(), [0.0] * 30, 0, "some prompt", "maker")
    assert rid, "a healthy emit must return the reasoning_id"
    assert published, "nothing was published on the happy path"


def test_a_verifiable_action_is_not_an_error():
    """action=tool is handled by the Phase-1 reward path; returning None there
    is correct and must stay quiet."""
    class _P:
        bus = _BrokenBus()
    # index 1 == "tool" — a VERIFIABLE lane, returns before touching the bus.
    assert agno_hooks._emit_nonverifiable_decision(
        _P(), [0.0] * 30, 1, "p", "maker") is None
