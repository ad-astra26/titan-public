"""A hypothesis the pump cannot verify must not be counted as FALSIFIED."""
import pytest

from titan_hcl.logic.cgn_types import GeneralizedHAOVTracker, GeneralizedHypothesis


def _tracker(consumer="reasoning_strategy", source="pattern"):
    t = GeneralizedHAOVTracker(consumer=consumer)
    t._test_probability = 1.0                      # deterministic: always select
    h = GeneralizedHypothesis(
        rule="r1", consumer=consumer, action_context={"action": 1},
        predicted_effect="up", predicted_magnitude=0.5,
        confidence=0.3, source=source,
    )
    t._hypotheses = [h]
    return t, h


def test_an_unverifiable_selection_is_not_recorded_as_a_test():
    """THE CLAIM (handout 's named falsifier)."""
    t, h = _tracker()
    assert t.select_test({"available_actions": []}) is not None
    # The pump has no observation, so this selection cannot be verified.
    t.abandon_test()
    assert t._active_test is None
    assert t._stats["tested"] == 0, (
        f"tested={t._stats['tested']} after abandoning an unverifiable selection — the "
        f"counter records work that produced no evidence, which is the `tested ~= 2x formed` "
        f"artefact")
    assert h.tests == 0, "the hypothesis carries a test that never happened"
    assert h.falsifications == 0, (
        "a hypothesis was FALSIFIED without any observation — the falsification is fabricated")


def test_a_real_positive_reward_still_confirms():
    """The fix must not make confirmation impossible in the other direction."""
    t, h = _tracker()
    t.select_test({"available_actions": []})
    t.verify(h.action_context, {}, 0.9)          # a real, positive reward
    assert h.confirmations == 1, "a genuinely positive outcome failed to confirm"
    assert h.falsifications == 0


def test_a_real_negative_reward_still_falsifies():
    """Falsification must remain possible — we are removing FABRICATED ones only."""
    t, h = _tracker()
    t.select_test({"available_actions": []})
    t.verify(h.action_context, {}, 0.0)          # a real observation that was genuinely poor
    assert h.falsifications == 1, (
        "a real zero-reward outcome no longer falsifies — the fix went too far and made the "
        "hypothesis unfalsifiable, which is worse than the bug")


def test_abandon_is_a_no_op_when_nothing_is_selected():
    t, h = _tracker()
    t.abandon_test()                              # must not raise or corrupt counters
    assert t._stats["tested"] == 0 and h.tests == 0


# ── the PRODUCT path: drive the real pump, not just the tracker ─────────────

class _StubCGN:
    """Minimal stand-in for the CGN the pump walks."""
    def __init__(self, trackers):
        self._haov_trackers = trackers
        self.impasse_calls = 0

    def verify_impasse_resolution(self, consumer, imp_type):
        self.impasse_calls += 1
        return True, 0.9          # a REAL reward — this path was never broken


def test_the_PUMP_leaves_no_trace_on_a_fallback_consumer():
    """RULE 2 — drive `_run_haov_pump` itself, not the tracker in isolation."""
    from titan_hcl.modules.cgn_worker import _run_haov_pump

    t, h = _tracker(consumer="reasoning_strategy", source="pattern")
    cgn = _StubCGN({"reasoning_strategy": t})
    _run_haov_pump(cgn, [], "cgn", 300.0)

    assert t._active_test is None, "the pump left a test active it can never verify"
    assert t._stats["tested"] == 0, (
        f"the pump recorded tested={t._stats['tested']} for a hypothesis it cannot "
        f"verify — this is the fabricated half of `tested ~= 2x formed`")
    assert h.falsifications == 0, (
        "the pump FALSIFIED a hypothesis with no observation behind it — a fabricated "
        "falsification actively pushes confidence down on a rule that was never tested")


def test_the_PUMP_still_verifies_IMPASSE_hypotheses():
    """🔒 The negative that must not break."""
    from titan_hcl.modules.cgn_worker import _run_haov_pump

    t, h = _tracker(consumer="meta", source="soar_impasse")
    h.action_context = {"impasse_type": "no_change"}
    cgn = _StubCGN({"meta": t})
    _run_haov_pump(cgn, [], "cgn", 300.0)

    assert cgn.impasse_calls == 1, "the impasse verification path stopped firing"
    assert h.confirmations == 1, (
        "an impasse hypothesis with a real +0.9 reward failed to confirm — the fix "
        "broke the one verification path that was working")


def test_the_TRANSITION_path_uses_the_real_payload_reward():
    """The other half of the fix: `:996` threads `payload['reward']`."""
    from titan_hcl.modules.cgn_worker import _local_haov_verify

    t, h = _tracker(consumer="reasoning_strategy", source="pattern")
    t.select_test({"available_actions": [],
                   "observation": {"sandbox_success": True}})   # NO 'reward' key — realistic
    handled = _local_haov_verify(_StubCGN({}), t, "reasoning_strategy", reward=0.87)
    assert handled is True
    assert h.confirmations == 1, (
        "a real +0.87 outcome did not confirm — the reward is still being read from "
        "pre_observation, where the producer never writes it")
