"""A zero-severity "stuck" impasse must not spawn a hypothesis it can never test."""
import pytest

import numpy as np

from titan_hcl.logic.cgn import ConceptGroundingNetwork
from titan_hcl.logic.cgn_types import CGNConsumerConfig, CGNTransition

# Persistence resolves through TITAN_DATA_DIR; without this the objects built here write the repo's
# data/ (the LIVE Titan's state in the shared checkout). Guarded by conftest's data/ write detector.
pytestmark = pytest.mark.usefixtures("titan_data_dir")


def _cgn_with_window(rewards, consumer="language"):
    """A CGN whose recent window for `consumer` carries exactly `rewards`."""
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
