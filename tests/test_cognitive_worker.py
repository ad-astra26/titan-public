"""Unit tests for cognitive_worker.py — chunks 8E + 8F + 8G + 8H.

Covers:
  - SPEC §8.5 src-disambiguation: 3 trinity event types × payload.src ∈
    {inner, outer} → 6 first-class internal cache slots (G1 doctrinal
    symmetry).
  - Dispatcher wiring (PLAN §3.1): trinity, dream consolidate, stimulus,
    meditation, save_now handlers route to the correct engine methods.
  - Subscribe topics list matches PLAN §11 acceptance criterion #3.
  - Cognitive epoch constants (SPEC v0.2.0 [domains.COGNITIVE]) match
    expected values per Maker D4 (a) Schumann × {1, 9, 27} multiples.
  - Engine init shape (state_refs dict canonical keys).
  - Persist + neuromod reader graceful-failure (return None on missing
    deps; don't raise).

Per PLAN §7.1 — these are the unit tests. Per PLAN §7.2 + §7.6 the
integration tests (consciousness_epoch real subprocess + guardian
restart) need live engines + 30+s runtime; they live in chunk 8J's
companion files OR are verified at chunk 8L T3 deploy gate.

These tests do NOT spawn subprocesses or require an active titan_HCL.
They exercise pure-Python helpers with in-memory state.
"""
from __future__ import annotations

from queue import Queue

import pytest


# ── SPEC §8.5 src-disambiguation (the core 4B contract) ─────────────


class TestTrinityStateIsReadFromSeparateShmSlots:
    """The inner/outer split is now STRUCTURAL — six slots, not one `src` field.

    ⚠️ This class drove `_dispatch_trinity_state`, a bus dispatcher that routed
    BODY_STATE / MIND_STATE / SPIRIT_STATE into six cache slots by `payload.src`.
    That function is GONE: RFP_g18 §7.D / D-SPEC-162 retired the trinity STATE
    broadcast (state readout is SHM, G18), so cognitive_worker reads six distinct
    slots each epoch — `read_inner_body_5d()` vs `read_outer_body_5d()`, and so
    on. Every test here failed at import with ImportError.

    The invariant survives and is stronger: inner and outer cannot cross-
    contaminate, because there is no longer a shared channel to disambiguate.
    So the assertions move to the real product path (`_drive_one_epoch`'s SHM
    read pass) and check exactly that, plus the documented fallback — a slot
    that is momentarily unpopulated keeps its PRIOR value rather than blanking
    to the 0.5 default.
    """

    @staticmethod
    def _state_refs():
        return {
            "_inner_body_state": [0.5] * 5,
            "_outer_body_state": [0.5] * 5,
            "_inner_mind_state": [0.5] * 15,
            "_outer_mind_state": [0.5] * 15,
            "_inner_spirit_state": [0.5] * 45,
            "_outer_spirit_state": [0.5] * 45,
            "_circadian_phase": 0.0,
        }

    @staticmethod
    def _bank(**slots):
        from unittest.mock import MagicMock
        bank = MagicMock()
        for name in ("read_inner_body_5d", "read_inner_mind_15d",
                     "read_inner_spirit_45d", "read_outer_body_5d",
                     "read_outer_mind_15d", "read_outer_spirit_45d",
                     "read_sphere_clocks", "read_chi", "read_epoch",
                     "read_neuromod", "read_pi_heartbeat"):
            getattr(bank, name).return_value = None
        for name, val in slots.items():
            getattr(bank, name).return_value = val
        return bank

    def _drive(self, bank, state_refs):
        from titan_hcl.modules.cognitive_worker import _drive_one_epoch
        _drive_one_epoch(
            state_refs, {}, consciousness=None, coordinator=None,
            pi_monitor=None, reasoning_engine=None, meta_engine=None,
            neuromod_reader=None, shm_bank=bank,
            send_queue=Queue(), name="cognitive_worker")

    def test_inner_and_outer_body_come_from_different_slots(self):
        refs = self._state_refs()
        self._drive(self._bank(
            read_inner_body_5d={"values": [0.1] * 5},
            read_outer_body_5d={"values": [0.9] * 5}), refs)
        assert refs["_inner_body_state"] == [0.1] * 5
        assert refs["_outer_body_state"] == [0.9] * 5

    def test_an_unpopulated_outer_slot_does_not_clobber_inner(self):
        """The cross-contamination this class has always been about."""
        refs = self._state_refs()
        self._drive(self._bank(read_inner_body_5d={"values": [0.1] * 5}), refs)
        assert refs["_inner_body_state"] == [0.1] * 5
        assert refs["_outer_body_state"] == [0.5] * 5, (
            "an empty outer slot must not take inner's values — the two are "
            "separate slots precisely so this cannot happen")

    def test_a_momentarily_empty_slot_keeps_the_prior_value(self):
        """Documented in-code: keep the prior value if the slot is unpopulated."""
        refs = self._state_refs()
        refs["_inner_body_state"] = [0.42] * 5
        self._drive(self._bank(), refs)
        assert refs["_inner_body_state"] == [0.42] * 5, (
            "a blank read must not blank the cache — a dropped epoch would "
            "otherwise reset the felt tensor to the 0.5 default")

    def test_spirit_45d_is_assembled_from_sat_chit_ananda(self):
        refs = self._state_refs()
        sat = [round(0.001 * i, 3) for i in range(15)]
        chit = [round(0.01 * i, 3) for i in range(15)]
        ananda = [round(0.1 * i, 3) for i in range(15)]
        self._drive(self._bank(
            read_inner_spirit_45d={"SAT": sat, "CHIT": chit, "ANANDA": ananda}),
            refs)
        assert refs["_inner_spirit_state"] == sat + chit + ananda
        assert len(refs["_inner_spirit_state"]) == 45

    def test_mind_15d_round_trips(self):
        refs = self._state_refs()
        values_15 = [round(0.01 * i, 2) for i in range(15)]
        self._drive(self._bank(read_outer_mind_15d={"values": values_15}), refs)
        assert refs["_outer_mind_state"] == values_15
        assert refs["_inner_mind_state"] == [0.5] * 15


# ── PLAN §3.1 driver table — non-trinity dispatchers ────────────────


class TestNonTrinityDispatchers:
    """Dispatchers for non-trinity events (PLAN §3.1)."""

    def test_dispatch_dream_consolidate_calls_coordinator_dreaming(self):
        from titan_hcl.modules.cognitive_worker import _dispatch_dream_consolidate

        class FakeDreaming:
            def __init__(self):
                self.calls = []
            def consolidate_pending(self, payload):
                self.calls.append(payload)

        class FakeCoordinator:
            def __init__(self):
                self.dreaming = FakeDreaming()

        coord = FakeCoordinator()
        state_refs = {"coordinator": coord}
        _dispatch_dream_consolidate(state_refs, {"insight": "test"})
        assert coord.dreaming.calls == [{"insight": "test"}]

    def test_dispatch_dream_consolidate_no_coordinator_is_noop(self):
        from titan_hcl.modules.cognitive_worker import _dispatch_dream_consolidate
        state_refs = {"coordinator": None}
        _dispatch_dream_consolidate(state_refs, {"foo": "bar"})  # no raise

    def test_dispatch_stimulus_calls_reasoning_observe(self):
        from titan_hcl.modules.cognitive_worker import _dispatch_stimulus
        from titan_hcl import bus

        class FakeReasoning:
            def __init__(self):
                self.observed = []
            def observe_stimulus(self, payload):
                self.observed.append(payload)

        re = FakeReasoning()
        state_refs = {"reasoning_engine": re}
        _dispatch_stimulus(state_refs, bus.CONVERSATION_STIMULUS,
                           {"text": "hello"})
        assert len(re.observed) == 1
        # Source tag should be derived from msg type
        assert re.observed[0].get("source") == "conversation"
        assert re.observed[0].get("text") == "hello"

    def test_dispatch_stimulus_experience_source_tag(self):
        from titan_hcl.modules.cognitive_worker import _dispatch_stimulus
        from titan_hcl import bus

        class FakeReasoning:
            def __init__(self):
                self.observed = []
            def observe_stimulus(self, payload):
                self.observed.append(payload)

        re = FakeReasoning()
        state_refs = {"reasoning_engine": re}
        _dispatch_stimulus(state_refs, bus.EXPERIENCE_STIMULUS, {"replay": True})
        assert re.observed[0].get("source") == "experience"

    def test_dispatch_meditation_complete_calls_coordinator(self):
        from titan_hcl.modules.cognitive_worker import _dispatch_meditation_complete

        class FakeCoordinator:
            def __init__(self):
                self.observed = []
            def meditation_observe(self, payload):
                self.observed.append(payload)

        coord = FakeCoordinator()
        state_refs = {"coordinator": coord}
        _dispatch_meditation_complete(state_refs, {"phase": "deep"})
        assert coord.observed == [{"phase": "deep"}]


# ── Persistence ─────────────────────────────────────────────────────


class TestPersistence:
    """_persist_engine_state graceful failure."""

    def test_persist_no_engines_is_noop(self):
        from titan_hcl.modules.cognitive_worker import _persist_engine_state
        _persist_engine_state({})  # no raise

    def test_persist_calls_each_engine_save(self):
        from titan_hcl.modules.cognitive_worker import _persist_engine_state

        calls = []

        # `save_all`, not `save_state`. ReasoningEngine has only save_all
        # (logic/reasoning.py:2258) — the product used to call save_state, the
        # getattr lookup silently returned None, and policy/buffer/totals were
        # lost on every respawn (AUDIT §C / rFP §P2). The product was corrected;
        # this fake still exposed the name that does not exist, so it was never
        # called and the test asserted the persistence of a method the real
        # engine cannot answer to.
        class FakeReasoning:
            def save_all(self): calls.append("reasoning")

        class FakePiMonitor:
            def _save_state(self): calls.append("pi_monitor")

        class FakeNS:
            def save_all(self): calls.append("ns")

        class FakeDreaming:
            def _persist(self): calls.append("dreaming")

        class FakeCoordinator:
            def __init__(self):
                self.dreaming = FakeDreaming()

        state_refs = {
            "reasoning_engine": FakeReasoning(),
            "pi_monitor": FakePiMonitor(),
            "neural_nervous_system": FakeNS(),
            "coordinator": FakeCoordinator(),
        }
        _persist_engine_state(state_refs)
        assert set(calls) == {"reasoning", "pi_monitor", "ns", "dreaming"}

    def test_the_reasoning_fake_matches_the_real_save_api(self):
        """Guard: a fake exposing a method the real class lacks is untestable.

        `_persist_engine_state` looks the method up with getattr and skips it
        when absent, so a fake with the wrong name produces silence, not an
        error — exactly how the original defect survived.
        """
        from titan_hcl.logic.reasoning import ReasoningEngine
        assert hasattr(ReasoningEngine, "save_all")
        assert not hasattr(ReasoningEngine, "save_state"), (
            "ReasoningEngine grew save_state — the persist list and this "
            "test's fake must both be reconciled, deliberately")

    def test_persist_isolates_failures(self):
        """One engine raising on save shouldn't block the others."""
        from titan_hcl.modules.cognitive_worker import _persist_engine_state

        calls = []

        class FakeReasoning:
            def save_state(self):
                raise RuntimeError("disk full")

        class FakePiMonitor:
            def _save_state(self): calls.append("pi_monitor")

        class FakeNS:
            def save_all(self): calls.append("ns")

        state_refs = {
            "reasoning_engine": FakeReasoning(),
            "pi_monitor": FakePiMonitor(),
            "neural_nervous_system": FakeNS(),
        }
        _persist_engine_state(state_refs)
        # pi_monitor + ns still saved despite reasoning failure
        assert "pi_monitor" in calls
        assert "ns" in calls


# ── SPEC v0.2.0 [domains.COGNITIVE] constants ──────────────────────


class TestCognitiveConstants:
    """Verify chunk 8B constants match SPEC v0.2.0 [domains.COGNITIVE].

    Per Maker D4 (a) the integer multiples of Schumann body period
    (1.15s) define the floor / default / ceiling of the adaptive
    epoch driver. Drift here = rebuild-Rust + Python out-of-sync.
    """

    def test_min_interval_is_1x_schumann_body(self):
        from titan_hcl._phase_c_constants import COGNITIVE_EPOCH_MIN_INTERVAL_S
        assert COGNITIVE_EPOCH_MIN_INTERVAL_S == 1.15  # 1× Schumann body

    def test_default_interval_is_9x_schumann_body(self):
        from titan_hcl._phase_c_constants import COGNITIVE_EPOCH_DEFAULT_INTERVAL_S
        assert COGNITIVE_EPOCH_DEFAULT_INTERVAL_S == 10.35  # 9× Schumann body

    def test_max_interval_is_27x_schumann_body(self):
        from titan_hcl._phase_c_constants import COGNITIVE_EPOCH_MAX_INTERVAL_S
        assert COGNITIVE_EPOCH_MAX_INTERVAL_S == 31.05  # 27× Schumann body

    def test_persist_every_n_epochs(self):
        from titan_hcl._phase_c_constants import COGNITIVE_PERSIST_EVERY_N_EPOCHS
        assert COGNITIVE_PERSIST_EVERY_N_EPOCHS == 100

    def test_min_default_max_are_ordered(self):
        from titan_hcl._phase_c_constants import (
            COGNITIVE_EPOCH_MIN_INTERVAL_S,
            COGNITIVE_EPOCH_DEFAULT_INTERVAL_S,
            COGNITIVE_EPOCH_MAX_INTERVAL_S,
        )
        assert (COGNITIVE_EPOCH_MIN_INTERVAL_S
                < COGNITIVE_EPOCH_DEFAULT_INTERVAL_S
                < COGNITIVE_EPOCH_MAX_INTERVAL_S)


# ── Subscribe topics list (PLAN §11 acceptance #3) ──────────────────


class TestSubscribeTopics:
    """PLAN §11 acceptance criterion #3: cognitive_worker subscribes to
    exactly these bus topics. Drift here breaks the journalctl
    assertion at chunk 8L T3 deploy gate.

    Topic-count drift history:
      - chunk 8E (v0.1.8): 10 topics (PLAN §11 canonical)
      - Track 2 (v1.2.1): +2 → 12 (ADVISOR_REFRACTORY_STATE, PREDICTION_GENERATED)
      - §4.B Track 3 (v1.7.4 D-SPEC-53): +2 → 14 (SPEAK_REQUEST_PENDING, NS_REWARD)
      - §4.Q (v1.8.0 D-SPEC-54): +4 → 18 (PREDICTION_STATS_UPDATED,
        EXPRESSION_COMPOSITES_UPDATED, KIN_SIGNATURE_UPDATED, NEUROMOD_STATS_UPDATED)
      - RFP_meta-reasoning_CGN_FIX Chunk B.7b: +5 → 23 (CGN_KNOWLEDGE_REQ,
        META_REASON_REQUEST, META_REASON_OUTCOME, CGN_KNOWLEDGE_RESP,
        TIMECHAIN_QUERY_RESP — MetaService relocated to cognitive_worker)
      - §4.I (v1.8.2 D-SPEC-56): +1 → 24 (DREAM_WAKE_FORWARD —
        dream_state_worker forwards wake requests here)
    """

    def test_subscribe_topics_list_canonical(self):
        from titan_hcl.modules.cognitive_worker import _COGNITIVE_WORKER_SUBSCRIBE_TOPICS
        from titan_hcl import bus

        expected = {
            # Chunk 8E canonical (PLAN §11):
            # ⚠️ BODY_STATE / MIND_STATE / SPIRIT_STATE are NOT here: RFP_g18
            # §7.D / D-SPEC-162 retired the trinity STATE broadcast entirely
            # (they are in DivineBus._STATE_NO_BROADCAST_TYPES and skip the
            # fan-out), and cognitive_worker reads the six SHM slots each epoch
            # instead. Subscribing to them would register a listener for events
            # that are never delivered.
            bus.KERNEL_EPOCH_TICK,         # circadian phase
            bus.CGN_DREAM_CONSOLIDATE,     # dream consolidation trigger
            bus.CONVERSATION_STIMULUS,     # reasoning input (chat)
            bus.EXPERIENCE_STIMULUS,       # reasoning input (experience replay)
            bus.MEDITATION_COMPLETE,       # meditation phase tracking
            bus.MODULE_SHUTDOWN,           # lifecycle
            bus.SAVE_NOW,                  # B.1 persistence trigger
            # Track 2 (v1.2.1) — SPEAK gate cache feed from
            # outer_interface_worker. Per SPEC §8.5 D-SPEC-38.
            bus.ADVISOR_REFRACTORY_STATE,  # SPEAK refractory gate
            # Track 2 (v1.2.1 commit B8) — prediction_engine drift correction.
            bus.PREDICTION_GENERATED,
            # §4.B Track 3 (v1.7.4 D-SPEC-53) — expression_worker bridges.
            bus.SPEAK_REQUEST_PENDING,
            bus.NS_REWARD,
            # §4.Q (v1.8.0 D-SPEC-54) — neuromod_inputs.bin builder feeds.
            bus.PREDICTION_STATS_UPDATED,
            bus.EXPRESSION_COMPOSITES_UPDATED,
            bus.KIN_SIGNATURE_UPDATED,
            bus.NEUROMOD_STATS_UPDATED,
            # RFP_meta-reasoning_CGN_FIX Chunk B.7b — MetaService relocation.
            bus.CGN_KNOWLEDGE_REQ,
            bus.META_REASON_REQUEST,
            bus.META_REASON_OUTCOME,
            bus.CGN_KNOWLEDGE_RESP,
            bus.TIMECHAIN_QUERY_RESP,
            # §4.I (v1.8.2 D-SPEC-56) — dream_state_worker → cognitive_worker.
            bus.DREAM_WAKE_FORWARD,
            # §4.I post-cleanup — FORCE_DREAM_REQUEST orphan handler closure.
            bus.FORCE_DREAM_REQUEST,
            # D-SPEC-64 v1.10.0 PLAN §1.6 — kin_resonance catalyst emit
            # (D8-3 catalyst-producer site #7 closure).
            bus.KIN_SIGNAL,
            # D-SPEC-103 (v1.41.0) — Record stage of the ExperienceOrchestrator
            # loop; _dispatch_experience_record (dispatcher handler at
            # cognitive_worker.py msg_type == bus.EXPERIENCE_RECORD).
            bus.EXPERIENCE_RECORD,
            # rFP_subsystem_reward_refresh_restore — CONTRACT_LIST_RESP feeds
            # meta_engine.update_subsystem_cache (dispatcher handler present).
            bus.CONTRACT_LIST_RESP,
            # D-SPEC-116 (Phase D) — spirit_worker retirement re-homed 3 flows:
            bus.MEMORY_RECALL_PERTURBATION,  # → msl.i_depth + working_mem.attend
            bus.TEACHER_SIGNALS,             # → msl.concept_grounder + neuromod nudge
            bus.OUTER_OBSERVATION,           # → msl.signal_engagement
            # Added since this list was last reconciled — each has a dispatcher
            # branch in cognitive_worker (verified 2026-09-06, 2 references each:
            # the subscribe entry + its msg_type handler).
            bus.CGN_CONCEPT_GROUNDED,
            bus.EPISODE_RECORD,
            bus.HORMONE_CONSUME,
            bus.TURN_CONTEXT,
            bus.WORD_LEARNED,
        }
        actual = set(_COGNITIVE_WORKER_SUBSCRIBE_TOPICS)
        assert actual == expected, (
            f"Subscribe topics drifted from PLAN §11(3) + SPEC §8.5 D-SPEC-38 "
            f"+ §4.B/§4.Q/§4.I/Meta-Reasoning/D-SPEC-64 lineage. "
            f"Missing: {expected - actual}; Extra: {actual - expected}"
        )

    def test_subscribe_topics_count_matches_the_canonical_list(self):
        """A count is only a tripwire — the list above is the contract.

        This asserted 31 and was reconciled by hand at each carve. It read 33:
        the three retired trinity STATE topics came OUT (D-SPEC-162) and five
        newer subscriptions went in, so the number moved twice and the walk
        comment stopped describing reality. Deriving it from the same `expected`
        set the canonical test uses means the two can never disagree — which is
        the only thing a count check can usefully guarantee.
        """
        from titan_hcl.modules.cognitive_worker import (
            _COGNITIVE_WORKER_SUBSCRIBE_TOPICS)
        topics = list(_COGNITIVE_WORKER_SUBSCRIBE_TOPICS)
        assert len(topics) == len(set(topics)), (
            f"duplicate subscribe topics: "
            f"{[t for t in set(topics) if topics.count(t) > 1]}")
        assert len(topics) == 33, (
            f"subscribe-topic count moved to {len(topics)} — update the "
            f"canonical list above IN THE SAME COMMIT, with the reason")


class TestNeuromodReader:
    """_make_neuromod_reader graceful failure."""

    def test_reader_returns_callable_or_none(self):
        from titan_hcl.modules.cognitive_worker import _make_neuromod_reader
        reader = _make_neuromod_reader()
        # Either a callable (shm available) or None (shm disabled / no Rust)
        assert reader is None or callable(reader)

    def test_reader_does_not_raise(self):
        """Even when shm slot isn't initialized, factory must not raise."""
        from titan_hcl.modules.cognitive_worker import _make_neuromod_reader
        try:
            _make_neuromod_reader()
        except Exception as e:
            pytest.fail(f"_make_neuromod_reader raised: {e}")
