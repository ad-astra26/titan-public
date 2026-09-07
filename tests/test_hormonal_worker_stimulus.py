"""Tests for hormonal_worker HORMONE_STIMULUS subscriber."""
import pytest


# ── HORMONE_STIMULUS bus constant ────────────────────────────────────


class TestBusConstant:
    """HORMONE_STIMULUS registered in titan_hcl.bus."""

    def test_constant_exists(self):
        from titan_hcl import bus
        assert hasattr(bus, "HORMONE_STIMULUS")
        assert bus.HORMONE_STIMULUS == "HORMONE_STIMULUS"

    def test_distinct_from_hormone_fired(self):
        """HORMONE_STIMULUS is the stimulus accumulation channel, HORMONE_FIRED is the on-fire observability channel —
        distinct.
        """
        from titan_hcl import bus
        assert bus.HORMONE_STIMULUS != bus.HORMONE_FIRED


# ── HormonalSystem accumulate API (consumer dependency) ──────────────


class TestHormonalSystemContract:
    """consumer relies on HormonalSystem.get_hormone(name).accumulate surface — verify it exists with expected
    signature.
    """

    def test_get_hormone_returns_object_for_impulse(self):
        from titan_hcl.logic.hormonal_pressure import HormonalSystem
        from titan_hcl.logic.emot_bundle_protocol import NS_PROGRAMS
        sys = HormonalSystem(program_names=list(NS_PROGRAMS))
        h = sys.get_hormone("IMPULSE")
        assert h is not None
        # accumulate must accept (stimulus, dt) positional or keyword.
        # Run it once to verify no exception + state advances.
        level_before = h.level
        h.accumulate(0.1, 0.1)
        assert h.level >= level_before  # accumulation either raises level
                                         # or leaves stable depending on refractory

    def test_get_hormone_unknown_returns_none(self):
        from titan_hcl.logic.hormonal_pressure import HormonalSystem
        from titan_hcl.logic.emot_bundle_protocol import NS_PROGRAMS
        sys = HormonalSystem(program_names=list(NS_PROGRAMS))
        # Unknown name → None (consumer must handle gracefully).
        h = sys.get_hormone("NONEXISTENT_HORMONE_XYZ")
        assert h is None


# ── hormonal_worker source-level guard contracts ─────────────────────


class TestHormonalWorkerWiring:
    """Verify hormonal_worker module integrates HORMONE_STIMULUS."""

    def test_subscribes_hormone_stimulus(self):
        """hormonal_worker_main MUST handle bus.HORMONE_STIMULUS."""
        import inspect
        from titan_hcl.modules import hormonal_worker as hw
        src = inspect.getsource(hw.hormonal_worker_main)
        assert "HORMONE_STIMULUS" in src
        # Verify it consumes the canonical fields per schema.
        assert "hormone_name" in src
        assert "accumulate" in src

    def test_consumer_calls_get_hormone_accumulate(self):
        """Verify the consumer path uses get_hormone(name).accumulate(...) — preserves legacy in-process bridge
        semantics.
        """
        import inspect
        from titan_hcl.modules import hormonal_worker as hw
        src = inspect.getsource(hw.hormonal_worker_main)
        assert "get_hormone(hormone_name)" in src
        assert ".accumulate(stimulus, dt)" in src \
            or "accumulate(stimulus" in src

    def test_broadcast_topics_extends_for_hormonal(self):
        """module_catalog.py wires HORMONE_STIMULUS into hormonal_module broadcast_topics (registration moved from
        plugin.py to module_catalog.py).
        """
        from titan_hcl import module_catalog
        with open(module_catalog.__file__) as f:
            src = f.read()
        assert "_HORMONAL_WORKER_BROADCAST_TOPICS" in src
        assert "_bus_constants.HORMONE_STIMULUS" in src


# ── ns_worker producer side ────────────────────────────────────


class TestNsWorkerProducer:
    """Symmetric verification: ns_worker emits HORMONE_STIMULUS."""

    def test_run_impulse_tick_publishes_hormone_stimulus(self):
        """Source-level: ns_worker._run_impulse_tick publishes bus.HORMONE_STIMULUS on Trinity deficit > threshold."""
        import inspect
        from titan_hcl.modules import ns_worker as nw
        src = inspect.getsource(nw._run_impulse_tick)
        assert "HORMONE_STIMULUS" in src
        assert "hormone_name" in src
        assert "IMPULSE" in src

    def test_cognitive_worker_consumes_hormone_consume_into_nns(self):
        """cognitive_worker handles HORMONE_CONSUME by depleting each named hormone in the NNS HormonalSystem
        (neural_nervous_system._hormonal) — the nns_hormonal_state.bin instance expression_worker reads.
        """
        import inspect
        from titan_hcl import bus
        from titan_hcl.modules import cognitive_worker as cw
        src = inspect.getsource(cw)
        assert "bus.HORMONE_CONSUME" in src
        assert "_hormonal" in src and ".consume(" in src
        assert bus.HORMONE_CONSUME in cw._COGNITIVE_WORKER_SUBSCRIBE_TOPICS

    def test_hormonal_worker_does_not_consume_hormone_consume(self):
        """Regression: hormonal_worker must NOT handle HORMONE_CONSUME (it owns a different hormonal_state.bin instance
        the expression urge never reads — routing consumption there did nothing).
        """
        import inspect
        from titan_hcl.modules import hormonal_worker as hw
        src = inspect.getsource(hw)
        assert "if msg_type == bus.HORMONE_CONSUME" not in src

    def test_expression_worker_emits_hormone_consume(self):
        """expression_worker publishes HORMONE_CONSUME (dst='all', like the sibling NS_REWARD emit) with the per-fire
        consumption dict; cognitive_worker's broadcast filter selects it.
        """
        import inspect
        from titan_hcl.modules import expression_worker as ew
        src = inspect.getsource(ew)
        assert "bus.HORMONE_CONSUME" in src

    def test_broadcast_topics_extends_for_ns(self):
        """module_catalog.py wires ACTION_RESULT into ns_module broadcast_topics per + (worker registration moved from
        plugin.py to module_catalog.py).
        """
        from titan_hcl import module_catalog
        with open(module_catalog.__file__) as f:
            src = f.read()
        assert "_NS_WORKER_BROADCAST_TOPICS" in src
        assert "_bus_constants.ACTION_RESULT" in src
