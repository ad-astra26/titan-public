"""A zero-severity "stuck" impasse must not spawn a hypothesis it can never test.

**The contradiction.** `detect_impasse` gates on `reward > 0.05` (fires when NONE qualify) and
then computes `severity = 1 - fraction(reward > 0.01)`. Live: `language stuck (sev=0.00)`, 53
times in 3 hours. `sev=0.00` means every recent transition DID earn something in (0.01, 0.05] —
the consumer is busy, just not clearing the bar.

**Why the thresholds must NOT be aligned.** The gate guarantees `count(>0.05) == 0`, so making
severity use 0.05 gives `1 - 0/20` = **always 1.0**; and lowering the gate to 0.01 makes the gate
require `count(>0.01) == 0`, which also forces severity to 1.0. Either alignment turns severity
into a **constant** and destroys the signal. The 5× gap is load-bearing, not a typo.

**The actual harm, and it is not the log line.** `severity` becomes the hypothesis's
`predicted_magnitude` (`hypothesize_from_impasse`). `select_test` sorts by
`predicted_magnitude / (tests + 1)`, so a magnitude-0 hypothesis sorts **last and is never
tested** — while still occupying one of `max_hypotheses` (20) slots, which evict by lowest
confidence. 53 of these in 3 hours churn the pool and displace hypotheses that COULD be tested.

🔒 **Why the floor gates FORMATION and not DETECTION.** `verify_impasse_resolution` reads
`detect_impasse(form_hypothesis=False) is None` as *"impasse cleared → CONFIRMED"* with a positive
reward. Suppressing the detection would therefore manufacture **false confirmations** — inflating
the exact metric this arc uses to judge itself. Detection must stay truthful; only the spawn is
gated.
"""
import pytest

import numpy as np

from titan_hcl.logic.cgn import ConceptGroundingNetwork
from titan_hcl.logic.cgn_types import CGNConsumerConfig, CGNTransition


def _cgn_with_window(rewards, consumer="language"):
    """A CGN whose recent window for `consumer` carries exactly `rewards`.

    Concept ids are varied so the `plateau` branch (one concept dominating >60%
    with a <0.02 reward spread) cannot fire and mask the `stuck` branch under test.
    """
    c = ConceptGroundingNetwork()
    c.register_consumer(CGNConsumerConfig(name=consumer))
    for i, r in enumerate(rewards):
        c._buffer.add(CGNTransition(
            consumer=consumer, concept_id=f"c{i}",
            state=np.zeros(30, dtype=np.float32), action=0,
            action_params=np.zeros(4, dtype=np.float32),
            reward=float(r),
        ))
    return c


def test_a_zero_severity_impasse_spawns_no_hypothesis():
    """THE CLAIM. Every transition earns 0.02 → gate fires (none > 0.05), severity == 0.0."""
    cgn = _cgn_with_window([0.02] * 20)
    tracker = cgn._haov_trackers["language"]
    before = len(tracker._hypotheses)

    result = cgn.detect_impasse("language", form_hypothesis=True)

    assert result is not None, (
        "detection was suppressed — verify_impasse_resolution reads None as 'impasse "
        "cleared → CONFIRMED', so this would manufacture a false confirmation")
    assert result["severity"] == pytest.approx(0.0, abs=1e-9)
    assert len(tracker._hypotheses) == before, (
        "a severity-0.00 impasse spawned a hypothesis with predicted_magnitude=0.0 — it "
        "sorts last in select_test so it can never be tested, yet it occupies one of the "
        "20 pool slots and evicts hypotheses that could be")


def test_a_genuinely_severe_impasse_STILL_spawns():
    """The negative that matters most: the fix must not disable the SOAR→HAOV bridge."""
    cgn = _cgn_with_window([0.0] * 20)          # nothing at all → severity 1.0
    tracker = cgn._haov_trackers["language"]
    before = len(tracker._hypotheses)

    result = cgn.detect_impasse("language", form_hypothesis=True)

    assert result is not None and result["severity"] == pytest.approx(1.0)
    assert len(tracker._hypotheses) == before + 1, (
        "a fully-dead consumer (severity 1.0) did not spawn a subgoal hypothesis — the fix "
        "disabled the SOAR bridge instead of filtering it")


def test_detection_stays_truthful_for_the_verifier():
    """`verify_impasse_resolution` must still see the impasse while it persists."""
    cgn = _cgn_with_window([0.02] * 20)
    confirmed, reward = cgn.verify_impasse_resolution("language", "stuck")
    assert confirmed is False and reward == 0.0, (
        "the verifier reported the impasse RESOLVED while it is still present — the floor "
        "was applied to detection instead of to hypothesis formation, and every persisting "
        "impasse now confirms itself")


def test_a_partially_active_window_is_unchanged_in_severity_terms():
    """The two thresholds keep their 5x gap: severity still discriminates."""
    cgn = _cgn_with_window([0.02] * 10 + [0.0] * 10)   # half active → severity 0.5
    result = cgn.detect_impasse("language", form_hypothesis=False)
    assert result is not None
    assert result["severity"] == pytest.approx(0.5), (
        "severity stopped discriminating — if it has become constant, the thresholds were "
        "aligned and the signal is gone")
