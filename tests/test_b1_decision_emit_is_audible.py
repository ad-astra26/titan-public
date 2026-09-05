"""`_emit_nonverifiable_decision` must never fail silently — its silence WAS the bug.

`BUG-MAKER-FACT-EXTRACTOR-GATE-DEAD-20260620` went unexplained for two months, and the ledger
names why: the function's exception handler was made loud, but two `return None` paths logged
**nothing at all**. So *"no `B.1 … FAILED` was logged"* was read as evidence the path was healthy,
when a silent return is equally consistent with it being dead. **The absence of a log was mistaken
for the absence of a failure.**

The two paths are not equivalent and must not be treated the same way:
  · verifiable lane — EXPECTED, fires on a large share of turns. Warning here would become
    noise, get muted, and take the line below down with it. Stays quiet.
  · `plugin.bus is None` — a DEFECT that silently kills the whole Maker-fact chain. Must be
    loud, and exactly once: the condition is constructional, not per-turn.
"""
import logging

import pytest

from titan_hcl.modules import agno_hooks
from titan_hcl.synthesis.outer_meta_policy import OUTER_ACTIONS

DIRECT = OUTER_ACTIONS.index("direct")           # non-verifiable
TOOL = OUTER_ACTIONS.index("tool")               # verifiable


class _Bus:
    def __init__(self):
        self.published = []

    def publish(self, msg):
        self.published.append(msg)


class _Plugin:
    def __init__(self, bus):
        self.bus = bus


@pytest.fixture(autouse=True)
def _reset_latch():
    agno_hooks._B1_BUS_NONE_WARNED = False
    yield
    agno_hooks._B1_BUS_NONE_WARNED = False


def test_a_missing_bus_announces_itself(caplog):
    """THE CLAIM: the path that killed the Maker-fact gate can no longer be silent."""
    with caplog.at_level(logging.WARNING):
        rid = agno_hooks._emit_nonverifiable_decision(
            _Plugin(None), [0.0] * 8, DIRECT, "hello", "maker")
    assert rid is None
    msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("bus is None" in m for m in msgs), (
        "plugin.bus was None and NOTHING was logged — the exact invisible return that made "
        f"the Maker-fact gate undiagnosable. Got: {msgs}")
    assert any("Maker-fact" in m for m in msgs), (
        "the warning must name the CONSEQUENCE, not just the condition — a reader needs to "
        "know what is dead, not merely that a variable is None")


def test_the_missing_bus_is_announced_once_not_per_turn(caplog):
    """A constructional fact repeated per turn is noise, and noise gets muted."""
    with caplog.at_level(logging.WARNING):
        for _ in range(25):
            agno_hooks._emit_nonverifiable_decision(
                _Plugin(None), [0.0] * 8, DIRECT, "hello", "maker")
    hits = [r for r in caplog.records
            if r.levelno >= logging.WARNING and "bus is None" in r.getMessage()]
    assert len(hits) == 1, f"expected exactly one warning per process, got {len(hits)}"


def test_the_verifiable_lane_stays_quiet(caplog):
    """The other direction — without this the useful warning drowns and gets muted."""
    with caplog.at_level(logging.WARNING):
        rid = agno_hooks._emit_nonverifiable_decision(
            _Plugin(_Bus()), [0.0] * 8, TOOL, "hello", "maker")
    assert rid is None, "the verifiable lane must not stash — Phase 1 owns that reward"
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], (
        "the verifiable lane warned; it fires on a large share of turns, so this would "
        "become the noise that gets muted")


def test_the_happy_path_still_publishes_and_returns_a_reasoning_id():
    """The fix must not disturb the working path."""
    bus = _Bus()
    rid = agno_hooks._emit_nonverifiable_decision(
        _Plugin(bus), [0.1] * 8, DIRECT, "what is a titan?", "maker")
    assert rid, "no reasoning_id returned — TURN_REASONING_RECORD cannot ride"
    assert len(bus.published) == 1
    payload = bus.published[0]["payload"]
    assert payload["parent_tool_call_tx"] == rid
    assert payload["action"] == DIRECT
