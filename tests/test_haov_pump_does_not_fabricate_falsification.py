"""A hypothesis the pump cannot verify must not be counted as FALSIFIED.

🚨 **The defect (traced 2026-09-06, refining the 2026-08-30 sweep).** The reward-based fallback
in `GeneralizedHAOVTracker.verify()` is `confirmed = reward > 0.05`. `_local_haov_verify`
(`cgn_worker.py:137-139`) derives that reward as::

    pre    = at.get("pre_observation", {}) or {}
    reward = float(pre.get("reward", 0.0))

…but `pre_observation` is whatever was passed as `available_context["observation"]`, and the
canonical producer (`cgn_consumer_client.py:654`) sends::

    "reward": reward,                          # a SIBLING of…
    "outcome_context": outcome_context or {},  # …this, which BECOMES pre_observation

`[V]` there are **zero** `"reward"` keys inside any `outcome_context` construction in the tree.
So the verifier reads a key the writer never writes, and `reward` is **0.0 by construction** —
`0.0 > 0.05` is False, so every fallback verification is a guaranteed falsification.

⚠️ **This corrects the 2026-08-30 handout**, which held that the transition-driven site
(`cgn_worker.py:975`) *"carries a real reward"* and only the timer pump (`:174`) was broken.
**Both are broken**, for the same reason: the pump passes `{}`, and `:975` passes a dict that
never contains the key. The pump was the symptom; the key mismatch is the root.

The fix is two-sided, per Maker decision 2026-09-06:
  · `:975` threads the REAL `payload["reward"]` into the verifier;
  · the pump, which is timer-driven and has **no** outcome, must **not select at all** for a
    hypothesis it cannot verify — it abandons the selection and restores the counters, rather
    than fabricating a 0.0 and recording a falsification that never happened.

🔒 **The impasse path must survive untouched**: impasse-sourced hypotheses verify through
`cgn.verify_impasse_resolution()`, which supplies a REAL reward, and are the reason `meta` has any
confirmations at all. A fix that silences the fabricated falsifications by disabling verification
would be worse than the bug.
"""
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
    """THE CLAIM (handout §5's named falsifier).

    A hypothesis the pump cannot verify must leave NO trace: not a test, not a
    falsification. Today `select_test` increments both counters at selection and the
    fallback then records a falsification off a fabricated 0.0.
    """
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
    """RULE 2 — drive `_run_haov_pump` itself, not the tracker in isolation.

    `reasoning_strategy` has no specialist verifier (it is absent from
    `_HAOV_DEST_MAP`), so the pump cannot verify it. One full pump pass must leave
    the counters exactly as it found them.
    """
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
    """🔒 The negative that must not break.

    Impasse-sourced hypotheses verify through `verify_impasse_resolution()`, which
    supplies a REAL reward, and are why `meta` has any confirmations at all. A fix that
    silenced the fabricated falsifications by disabling verification would be worse
    than the bug it replaced.
    """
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
    """The other half of the fix: `:996` threads `payload['reward']`.

    Before this the site passed `outcome_context`, which by the payload contract never
    contains a `reward` key — so the 'working' path fed 0.0 exactly like the pump.
    """
    from titan_hcl.modules.cgn_worker import _local_haov_verify

    t, h = _tracker(consumer="reasoning_strategy", source="pattern")
    t.select_test({"available_actions": [],
                   "observation": {"sandbox_success": True}})   # NO 'reward' key — realistic
    handled = _local_haov_verify(_StubCGN({}), t, "reasoning_strategy", reward=0.87)
    assert handled is True
    assert h.confirmations == 1, (
        "a real +0.87 outcome did not confirm — the reward is still being read from "
        "pre_observation, where the producer never writes it")
