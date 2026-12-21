"""parity tests — chunk 8J"""
from __future__ import annotations

import pytest


# ── Glossary + Python tree alignment ────────────────────────


class TestSpecGlossaryAndTreeAlignment:
    """Cognitive_worker must exist at the layer + via the registration pattern documented"""

    def test_module_importable_at_documented_path(self):
        """documents: entry: titan_hcl/modules/cognitive_worker.py — cognitive_worker_main"""
        from titan_hcl.modules.cognitive_worker import cognitive_worker_main
        assert callable(cognitive_worker_main)

    def test_module_runs_only_under_l0_rust_enabled(self):
        """'Active under: microkernel.l0_rust_enabled=true ONLY'. Verified at the entry function — under l0_rust=false it
        should return early after MODULE_READY.
        """
        # Indirect verification: the source contains a flag-gate reference.
        # We can't easily run the function without spawning + bus setup,
        # but a static contains check catches accidental removal.
        import inspect
        from titan_hcl.modules import cognitive_worker
        src = inspect.getsource(cognitive_worker)
        assert "l0_rust_enabled" in src, (
            "cognitive_worker.py lost the l0_rust_enabled flag-gate — "
            "Maker D3 (b) rollback path would silently break."
        )


# ── trinity wire contract ──────────────────────────────────────


class TestSpec85WireContract:
    """3 trinity event types × payload.src ∈ {inner, outer} → 6 streams. cognitive_worker subscribes to the 3 event
    types and dispatches by src. NOT 6 separate event names.
    """

    def test_trinity_state_is_NOT_subscribed_on_the_bus_it_is_read_from_shared_memory(self):
        """Before that decision this test asserted the opposite — that BODY/MIND/SPIRIT_STATE were subscribed — and it
        stayed red for six months. Neither the canonical names nor the legacy A.S8 names may be subscribed.
        """
        from titan_hcl.modules.cognitive_worker import _COGNITIVE_WORKER_SUBSCRIBE_TOPICS
        from titan_hcl import bus

        topics = set(_COGNITIVE_WORKER_SUBSCRIBE_TOPICS)
        for state_topic in (bus.BODY_STATE, bus.MIND_STATE, bus.SPIRIT_STATE,
                            bus.OUTER_BODY_STATE, bus.OUTER_MIND_STATE, bus.OUTER_SPIRIT_STATE):
            assert state_topic not in topics, (
                f"cognitive_worker subscribes to {state_topic} — trinity STATE travels by SHM, not by a high-rate bus broadcast.")

    def test_six_internal_cache_slots_per_g1_symmetry(self):
        """doctrinal symmetry: Trinity = Inner 65D + Outer 65D = 130D. cognitive_worker's dispatcher fans BODY_STATE /
        MIND_STATE / SPIRIT_STATE into 6 first-class internal cache slots indexed by payload.src — preserving
        inner↔outer symmetry at the cognitive layer.
        """
        import inspect
        from titan_hcl.modules import cognitive_worker
        src = inspect.getsource(cognitive_worker)
        for slot in ("_inner_body_state", "_outer_body_state",
                     "_inner_mind_state", "_outer_mind_state",
                     "_inner_spirit_state", "_outer_spirit_state"):
            assert slot in src, (
                f"cognitive_worker.py missing cache slot '{slot}'."
            )


# ── [domains.COGNITIVE] constants parity ───────────────


class TestSpecV020CognitiveConstants:
    """Lock-in test: introduced [domains.COGNITIVE] with 4 constants. Drift here = chunk 8B regression OR Maker (a)
    architectural override unrecorded.
    """

    def test_constants_exist_in_python_phase_c_module(self):
        from titan_hcl._phase_c_constants import (
            COGNITIVE_EPOCH_MIN_INTERVAL_S,
            COGNITIVE_EPOCH_DEFAULT_INTERVAL_S,
            COGNITIVE_EPOCH_MAX_INTERVAL_S,
            COGNITIVE_PERSIST_EVERY_N_EPOCHS,
        )
        # Trivial — import means generated file has them.

    def test_schumann_body_multiples_locked(self):
        """"""
        from titan_hcl._phase_c_constants import (
            COGNITIVE_EPOCH_MIN_INTERVAL_S,
            COGNITIVE_EPOCH_DEFAULT_INTERVAL_S,
            COGNITIVE_EPOCH_MAX_INTERVAL_S,
        )
        SCHUMANN_BODY_S = 1.15
        EPS = 0.01
        assert abs(COGNITIVE_EPOCH_MIN_INTERVAL_S - (1 * SCHUMANN_BODY_S)) < EPS
        assert abs(COGNITIVE_EPOCH_DEFAULT_INTERVAL_S - (9 * SCHUMANN_BODY_S)) < EPS
        assert abs(COGNITIVE_EPOCH_MAX_INTERVAL_S - (27 * SCHUMANN_BODY_S)) < EPS

    def test_persist_cadence(self):
        from titan_hcl._phase_c_constants import COGNITIVE_PERSIST_EVERY_N_EPOCHS
        assert COGNITIVE_PERSIST_EVERY_N_EPOCHS == 100


# ── PLAN acceptance criteria — static-checkable subset ─────────


class TestPlanAcceptanceStatic:
    """The static-checkable subset is captured here so commits can't introduce regressions before deploy."""

    def test_criterion_3_subscribe_topics_count(self):
        """PLAN (3): journalctl `subscribed to N bus topics`."""
        from titan_hcl.modules.cognitive_worker import _COGNITIVE_WORKER_SUBSCRIBE_TOPICS
        assert len(_COGNITIVE_WORKER_SUBSCRIBE_TOPICS) == len(set(_COGNITIVE_WORKER_SUBSCRIBE_TOPICS)) == 33

    def test_criterion_10_spirit_worker_fully_retired(self):
        """PLAN (10) superseded by: spirit_worker.py is fully DELETED (was a heartbeat stub). The strongest no-
        resurrection invariant is that the module itself no longer exists.
        """
        import importlib.util
        assert importlib.util.find_spec(
            "titan_hcl.modules.spirit_worker") is None, (
            "spirit_worker.py resurrected."
        )
