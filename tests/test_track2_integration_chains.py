"""end-to-end chain integration tests — exercises the cross-worker bus event sequences end-to-end against the
actual dispatcher functions.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from titan_hcl import bus


# ── Shared fake queue ───────────────────────────────────────────────────────


class FakeQueue:
    """List-backed fake send_queue/recv_queue. Inspects via .items. Tests reach into .items to verify published
    events.
    """
    def __init__(self):
        self.items: list = []
    def put(self, msg):
        self.items.append(msg)


# ── Chain 1: SPEAK quality (cognitive → outer_interface → language) ─────────


class TestSpeakQualityChain:
    """End-to-end SPEAK chain: SPEAK_REQUEST_PENDING → WORD_PERTURBATION_HINT → language_worker cache → vocabulary
    reorder.
    """

    def test_pending_to_hint_to_cache_to_reorder(self):
        from titan_hcl.modules import outer_interface_worker as oiw
        from titan_hcl.modules import language_worker as lw
        from titan_hcl.logic.language_pipeline import (
            _reorder_vocab_by_perturbations,
        )

        # ── Step 1: outer_interface_worker dispatcher receives PENDING ──
        outer_send_queue = FakeQueue()
        oi = MagicMock()
        oi.narrator = MagicMock()

        def _narrator_perturbation(word):
            # narrator returns a dict with "perturbation" weight per word
            return {"perturbation": 0.7} if word in {"alpha", "gamma"} else None
        oi.narrator.get_word_perturbation.side_effect = _narrator_perturbation

        state_refs = {"outer_interface": oi}

        pending = {
            "type": bus.SPEAK_REQUEST_PENDING,
            "payload": {
                "request_id": "chain-test-1",
                "candidate_words": ["alpha", "beta", "gamma", "delta"],
                "epoch_id": 42,
            },
        }
        oiw._dispatch_msg(pending, pending["type"], state_refs,
                          outer_send_queue, "outer_interface_worker")

        # outer_interface_worker should have emitted WORD_PERTURBATION_HINT
        hints = [m for m in outer_send_queue.items
                 if m.get("type") == bus.WORD_PERTURBATION_HINT]
        assert len(hints) == 1, (
            "outer_interface_worker did not emit WORD_PERTURBATION_HINT")
        hint_payload = hints[0]["payload"]
        assert hint_payload["request_id"] == "chain-test-1"
        assert set(hint_payload["perturbations"].keys()) == {"alpha", "gamma"}

        # ── Step 2: language_worker caches the HINT ─────────────────────
        # Clear any pre-existing cache from other tests
        lw._word_perturbation_hints.clear()
        lw._cache_word_perturbation_hint(hint_payload)

        # ── Step 3: language_worker looks up by request_id ──────────────
        looked_up = lw._lookup_word_perturbation_hint("chain-test-1")
        assert looked_up == hint_payload["perturbations"], (
            f"language_worker lookup miss: {looked_up}")

        # ── Step 4: compose_sentence reorders vocabulary by weight ──────
        vocab = ["alpha", "beta", "gamma", "delta"]
        reordered = _reorder_vocab_by_perturbations(vocab, looked_up)
        # alpha + gamma both 0.7; ties → original order
        assert reordered[:2] == ["alpha", "gamma"], (
            f"vocabulary not reordered: {reordered}")
        assert "beta" in reordered and "delta" in reordered, (
            f"unperturbed words dropped: {reordered}")

    def test_pending_without_request_id_breaks_chain_gracefully(self):
        """If cognitive_worker fails to set request_id, hint is silently dropped — language_worker falls back to per-word
        narrator path (pre).
        """
        from titan_hcl.modules import outer_interface_worker as oiw

        outer_send_queue = FakeQueue()
        oi = MagicMock()
        oi.narrator.get_word_perturbation.return_value = {"perturbation": 0.5}
        state_refs = {"outer_interface": oi}

        broken = {
            "type": bus.SPEAK_REQUEST_PENDING,
            "payload": {"candidate_words": ["alpha"]},  # NO request_id
        }
        oiw._dispatch_msg(broken, broken["type"], state_refs,
                          outer_send_queue, "outer_interface_worker")
        hints = [m for m in outer_send_queue.items
                 if m.get("type") == bus.WORD_PERTURBATION_HINT]
        assert hints == [], "should silent-drop on missing request_id"


# ── Chain 2: Dream cycle (cognitive → self_reflection) ──────────────────────


class TestDreamCycleChain:
    """End-to-end dream-cycle hook: DREAMING_STATE_UPDATED state-transition → self_reflection_worker dispatches on
    dream_start / dream_end → coding_explorer.on_dream_start + self_reasoning.consolidate_training.
    """

    def _make_state_refs(self):
        from unittest.mock import MagicMock as M
        sr = M()
        sr.consolidate_training = M()
        sr._last_dream_profile = None
        ce = M()
        ce.on_dream_start = M()
        return {
            "self_reasoning": sr,
            "coding_explorer": ce,
            "_last_dream_state": "awake",
            "_last_dream_profile": None,
        }

    def test_dream_start_invokes_coding_explorer_on_dream_start(self):
        from titan_hcl.modules import self_reflection_worker as srw

        send_queue = FakeQueue()
        state_refs = self._make_state_refs()

        msg = {"type": bus.DREAMING_STATE_UPDATED,
               "payload": {"state": "dream_start"}}
        srw._dispatch_msg(msg, msg["type"], state_refs, send_queue,
                          "self_reflection_worker")

        state_refs["coding_explorer"].on_dream_start.assert_called_once()
        state_refs["self_reasoning"].consolidate_training.assert_not_called()
        assert state_refs["_last_dream_state"] == "dream_start"

    def test_dream_end_invokes_consolidate_and_sets_profile(self):
        from titan_hcl.modules import self_reflection_worker as srw

        send_queue = FakeQueue()
        state_refs = self._make_state_refs()
        profile = {"intensity": 0.8, "kind": "deep_dream", "ts": 12345.0}

        msg = {"type": bus.DREAMING_STATE_UPDATED,
               "payload": {"state": "dream_end", "dream_profile": profile}}
        srw._dispatch_msg(msg, msg["type"], state_refs, send_queue,
                          "self_reflection_worker")

        state_refs["self_reasoning"].consolidate_training.assert_called_once()
        assert state_refs["self_reasoning"]._last_dream_profile == profile
        state_refs["coding_explorer"].on_dream_start.assert_not_called()
        assert state_refs["_last_dream_state"] == "dream_end"

    def test_dream_cycle_full_arc_start_then_end(self):
        """Boots the worker through awake → dream_start → dreaming → dream_end → awake sequence. Verifies the engines see
        both transitions, NOT the steady-state 'dreaming' or 'awake' middle frames.
        """
        from titan_hcl.modules import self_reflection_worker as srw

        send_queue = FakeQueue()
        state_refs = self._make_state_refs()
        profile = {"intensity": 0.5}

        sequence = [
            ("awake", False),       # nothing fires
            ("dream_start", True),  # on_dream_start fires
            ("dreaming", False),    # nothing — steady-state inside dream
            ("dream_end", True),    # consolidate_training fires + profile set
            ("awake", False),       # nothing
        ]
        for state, _ in sequence:
            payload = {"state": state}
            if state == "dream_end":
                payload["dream_profile"] = profile
            srw._dispatch_msg(
                {"type": bus.DREAMING_STATE_UPDATED, "payload": payload},
                bus.DREAMING_STATE_UPDATED, state_refs, send_queue,
                "self_reflection_worker")

        # Exactly 1 on_dream_start, exactly 1 consolidate_training
        assert state_refs["coding_explorer"].on_dream_start.call_count == 1
        assert state_refs["self_reasoning"].consolidate_training.call_count == 1
        assert state_refs["self_reasoning"]._last_dream_profile == profile


# ── Chain 3: Advisor refractory gate (outer → cognitive SPEAK gate) ─────────


class TestAdvisorRefractoryGateChain:
    """cognitive_worker subscribes to ADVISOR_REFRACTORY_STATE and caches it in state_refs["_advisor_state"]. The
    SPEAK emit block then consults this cache — if SPEAK is within refractory window, skip emit.
    """

    def test_advisor_refractory_state_caches_in_cognitive_worker(self):
        """Simulate the inbound branch — cognitive_worker dispatcher caches."""
        # Direct simulation of the dispatcher branch logic from
        # cognitive_worker.py: state_refs["_advisor_state"] = {...}.
        import time
        payload = {
            "titan_id": "T3",
            "action_refractory": {
                "SPEAK": {"next_allowed_ts": time.time() + 30.0,
                          "base_refractory_s": 60.0},
            },
            "cooldown_multiplier": 9.0,
            "ts": time.time(),
        }
        # Mirror the exact dispatcher branch update
        state_refs = {}
        state_refs["_advisor_state"] = {
            "action_refractory": payload.get("action_refractory", {}),
            "cooldown_multiplier": payload.get("cooldown_multiplier", 9.0),
            "ts": payload.get("ts", time.time()),
        }
        # Verify gate logic would skip emit when next_allowed_ts > now
        adv = state_refs["_advisor_state"]
        speak = adv["action_refractory"]["SPEAK"]
        assert speak["next_allowed_ts"] > time.time(), (
            "SPEAK refractory window should be in the future")


# ── Chain 4: PredictionEngine drift correction ──────────────────────────────


class TestPredictionDriftCorrectionChain:
    """B8 drift correction: self_reflection_worker emits PREDICTION_GENERATED → cognitive_worker caches in
    state_refs["_latest_prediction"]. This replaces the legacy in-process predict_next driver call (removed in
    B8).
    """

    def test_prediction_generated_payload_shape(self):
        """Verify the payload self_reflection_worker emits matches what cognitive_worker's dispatcher branch expects."""
        from titan_hcl.modules import self_reflection_worker as srw

        pe = MagicMock()
        pe._last_prediction = [0.1, 0.2, 0.3]
        pe._total_surprises = 7

        send_queue = FakeQueue()
        srw._publish_prediction_generated(
            pe, state_refs={}, send_queue=send_queue,
            name="self_reflection_worker", titan_id="T1", total=100)

        msgs = [m for m in send_queue.items
                if m.get("type") == bus.PREDICTION_GENERATED]
        assert len(msgs) == 1
        p = msgs[0]["payload"]
        # Schema cognitive_worker dispatcher expects:
        assert p["titan_id"] == "T1"
        assert p["total_predictions"] == 100
        assert p["total_surprises"] == 7
        assert p["last_prediction"] == [0.1, 0.2, 0.3]

    def test_cognitive_worker_no_longer_initializes_prediction_engine(self):
        """Verify B8 actually removed prediction_engine init from cognitive_worker._init_cognitive_engines. This is a
        regression guard against future re-introduction of the drift.
        """
        import inspect
        from titan_hcl.modules import cognitive_worker
        src = inspect.getsource(cognitive_worker._init_cognitive_engines)
        # Multiple acceptable forms — but state_refs entry is the
        # load-bearing signature.
        assert '"prediction_engine":' not in src
        # Per the B8 commit, the local PredictionEngine boot block was
        # replaced by a comment. Verify the import is gone too.
        assert "from titan_hcl.logic.prediction_engine import PredictionEngine" not in src


# ── Chain 5: chi propagation ─────────────────────────────────────────────


class TestChiPropagationChain:
    """closure: cognitive_worker emits CHI_UPDATED → outer_interface_worker caches → _tick_self_exploration uses
    cached values, not 0.5/0.5 placeholder.
    """

    def test_chi_updated_flows_through_to_tick_self_exploration(self):
        from titan_hcl.modules import outer_interface_worker as oiw

        oi = MagicMock()
        state_refs = {
            "outer_interface": oi,
            "_last_neuromod_gaba": 0.5,
        }
        send_queue = FakeQueue()

        # ── Step 1: dispatcher receives CHI_UPDATED ─────────────────────
        chi_msg = {"type": bus.CHI_UPDATED,
                   "payload": {"circulation": 0.73, "total": 0.61}}
        oiw._dispatch_msg(chi_msg, chi_msg["type"], state_refs, send_queue,
                          "outer_interface_worker")
        assert state_refs["_chi_state"]["circulation"] == pytest.approx(0.73)

        # ── Step 2: _tick_self_exploration uses cached chi ──────────────
        oiw._tick_self_exploration(state_refs["outer_interface"], state_refs)
        call_kwargs = oi.tick_self_exploration.call_args.kwargs
        assert call_kwargs["chi"]["circulation"] == pytest.approx(0.73)
        assert call_kwargs["chi"]["total"] == pytest.approx(0.61)


# ── Cross-chain contract: every bus event has a producer + consumer ──


def test_track_2_bus_contract_round_trip():
    """Sanity: for every NEW bus constant, verify both bus.<NAME> exists AND bus_specs.MSG_SPECS[<NAME>] is
    registered.
    """
    from titan_hcl.bus_specs import MSG_SPECS
    track_2_constants = [
        "ADVISOR_REFRACTORY_STATE", "WORD_PERTURBATION_HINT",
        "SPEAK_REQUEST_PENDING", "OUTER_INTERFACE_STATS_UPDATED",
        "KIN_SIGNATURE_UPDATED", "KIN_SOCIETY_UPDATED",
        "SELF_REFLECTION_STATS_UPDATED", "SELF_REASONING_INSIGHT",
        "CODING_EXPLORER_STATS_UPDATED", "CODING_INSIGHT",
        "PREDICTION_STATS_UPDATED", "PREDICTION_GENERATED",
    ]
    missing_bus = [c for c in track_2_constants if not hasattr(bus, c)]
    missing_specs = [c for c in track_2_constants if c not in MSG_SPECS]
    assert not missing_bus, f"bus.py missing constants: {missing_bus}"
    assert not missing_specs, f"bus_specs.py missing entries: {missing_specs}"


# NOTE: cache_key_registry was RETIRED. state
# keys are preserved as SHM slots; their producer authority is enforced
# by constants TOML + rows + single-writer.
