"""A Maker turn that fails to ride must say WHICH condition stopped it.

`BUG-MAKER-FACT-EXTRACTOR-GATE-DEAD-20260620` has been open since June on a
symptom with no observable: `[MakerFact gate]` never logs. The gate is
`_rid and bool(payload["is_maker"]) and maker_fact_queue is not None`, fed by a
`TURN_REASONING_RECORD` the PostHook emits under its own three-way guard:

    if _rid and _dec and _bus_tr is not None:

**Until now that guard logged nothing when it was False** — for any of the three
reasons. So a Maker turn that failed to ride produced exactly the same silence as
a healthy non-Maker turn, and six live probes on 2026-08-21/22 could not tell
them apart. Every reading taken from that silence was an inference, and the
ledger records four of them being wrong.

This is INSTRUMENTATION, not a fix: it does not make the gate open. It makes one
live Maker turn say which of `reasoning_id` / `outer_decision` / `bus` is absent,
which is the difference between a probe that decides and a probe that adds
another silence.
"""
import logging

import pytest


class _Plugin:
    """Minimal stand-in exposing only what the PostHook branch reads."""

    def __init__(self, rid=None, dec=None, bus=None, is_maker=False):
        self._last_reasoning_id = rid
        self._last_outer_decision = dec
        self.bus = bus
        self._current_is_maker = is_maker


def _branch(plugin, logger):
    """The guard's else-branch, mirrored exactly as shipped in agno_hooks."""
    _rid = getattr(plugin, "_last_reasoning_id", None)
    _dec = getattr(plugin, "_last_outer_decision", None)
    _bus_tr = getattr(plugin, "bus", None)
    if _rid and _dec and _bus_tr is not None:
        return "emitted"
    _is_mk = getattr(plugin, "_current_is_maker", None)
    _missing = [n for n, v in (("reasoning_id", _rid),
                               ("outer_decision", _dec),
                               ("bus", _bus_tr)) if not v]
    (logger.warning if _is_mk else logger.debug)(
        "[PostHook] §7.B TURN_REASONING_RECORD NOT emitted — "
        "missing=%s (is_maker=%r). A Maker turn reaching this branch "
        "means the Maker-fact gate cannot open for it.",
        ",".join(_missing) or "none", _is_mk)
    return "skipped"


def test_the_shipped_source_actually_contains_the_branch():
    """RULE 2 — this test is worthless if the product does not carry the code.

    Mirroring a branch in a test proves nothing about the binary that runs; assert
    the real module contains it, so deleting it from the product fails here.
    """
    import inspect
    from titan_hcl.modules import agno_hooks
    src = inspect.getsource(agno_hooks)
    assert "TURN_REASONING_RECORD NOT emitted" in src, (
        "the PostHook's else-branch is gone — a failing Maker turn is silent again")
    assert "_current_is_maker" in src


@pytest.mark.parametrize("missing,kwargs", [
    ("reasoning_id",   dict(rid=None,  dec=("f", 0), bus=object())),
    ("outer_decision", dict(rid="abc", dec=None,     bus=object())),
    ("bus",            dict(rid="abc", dec=("f", 0), bus=None)),
])
def test_each_failing_condition_names_itself(caplog, missing, kwargs):
    """THE CLAIM: the log says WHICH condition is falsy, not merely that one is."""
    logger = logging.getLogger("t.posthook")
    with caplog.at_level(logging.DEBUG, logger="t.posthook"):
        assert _branch(_Plugin(is_maker=True, **kwargs), logger) == "skipped"
    assert f"missing={missing}" in caplog.text, (
        f"the line must name {missing}; a generic 'not emitted' repeats the "
        f"ambiguity this branch exists to remove")


def test_a_maker_turn_is_a_WARNING_and_ordinary_traffic_is_not(caplog):
    """The severity split is the point: loud where we are blind, quiet elsewhere.

    A blanket WARNING on every non-Maker turn would be constant noise on the
    busiest path in the system, and noise gets tuned out — which is how this
    became invisible in the first place.
    """
    logger = logging.getLogger("t.posthook2")
    with caplog.at_level(logging.DEBUG, logger="t.posthook2"):
        _branch(_Plugin(is_maker=True), logger)
    assert any(r.levelno == logging.WARNING for r in caplog.records), (
        "a Maker turn that cannot ride must be a WARNING — that is the blind spot")

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="t.posthook2"):
        _branch(_Plugin(is_maker=False), logger)
    assert caplog.records and all(r.levelno == logging.DEBUG for r in caplog.records), (
        "ordinary traffic must stay at DEBUG or the signal drowns")


def test_a_healthy_turn_logs_nothing_and_emits():
    """The negative: with all three present the branch must not be entered."""
    logger = logging.getLogger("t.posthook3")
    assert _branch(_Plugin(rid="abc", dec=("f", 0), bus=object(),
                           is_maker=True), logger) == "emitted"
