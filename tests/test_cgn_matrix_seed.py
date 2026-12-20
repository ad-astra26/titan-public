"""AUDIT_cgn_trigger_wiring_design_20260610 M3 ( matrix-seed) — every chain walks a real concept."""
import warnings
warnings.filterwarnings("ignore")

from titan_hcl.logic.meta_reasoning import MetaReasoningEngine, META_PRIMITIVES
import pytest

# Persistence resolves through TITAN_DATA_DIR; without this the objects built here write the repo's
# data/ (the LIVE Titan's state in the shared checkout). Guarded by conftest's data/ write detector.
pytestmark = pytest.mark.usefixtures("titan_data_dir")


def _make_engine(**cfg):
    return MetaReasoningEngine(config=cfg, send_queue=None)


def _seed_payload_from_buffer(eng):
    """Replicate tick()'s matrix-seed pick (round-robin over the matured-concept buffer) so the seeding mechanism is
    unit-testable without the full tick.
    """
    buf = eng._pending_concept_grounded
    seed = buf[eng._matrix_seed_idx % len(buf)]
    eng._matrix_seed_idx += 1
    cid = str((seed or {}).get("concept_id", ""))[:128]
    return {"consumer": "", "concept_id": cid, "entry_primitive": ""}


def test_matrix_seed_flag_default_on_and_configurable():
    assert _make_engine()._matrix_seed_enabled is True
    assert _make_engine(matrix_seed_enabled=False)._matrix_seed_enabled is False


def test_matrix_seeded_chain_walks_concept_no_arc4_emit():
    eng = _make_engine()
    eng._pending_concept_grounded = [
        {"concept_id": "epigenetic inheritance", "consumers": ["knowledge", "language"]},
    ]
    eng._active_grounding = _seed_payload_from_buffer(eng)
    eng._start_chain("experience_pressure(3230)+matrix_seed(epigenetic inheritance)",
                     [0.0] * 132)

    # The chain now WALKS the concept instead of collapsing to FORMULATE.
    assert eng.state.grounding_concept == "epigenetic inheritance"
    assert eng.state.entity_refs.get("current_topic") == "epigenetic inheritance"
    # NO hardcoded entry primitive — the walk (incl. step 1) emerges from
    # grounded V per-Titan (a fixed entry would suppress
    # sovereign divergence + reinforce a Titan's own monoculture).
    assert eng.state.entry_primitive == ""
    # No consumer request → grounding_request_id empty → ARC-4 emit stays gated
    # (matrix-seed breaks monoculture; it does NOT feed the α-ramp).
    assert eng.state.grounding_request_id == ""
    assert "matrix_seed" in eng.state.trigger_reason


def test_matrix_seed_round_robin_walks_buffer():
    eng = _make_engine()
    eng._pending_concept_grounded = [
        {"concept_id": "alpha"}, {"concept_id": "beta"}, {"concept_id": "gamma"},
    ]
    picks = [_seed_payload_from_buffer(eng)["concept_id"] for _ in range(4)]
    assert picks == ["alpha", "beta", "gamma", "alpha"]   # round-robin breadth


def test_consumer_grounding_not_displaced_by_matrix_seed():
    """Path#0 (a real consumer learning event) keeps priority + its request_id (so its ARC-4 outcome still emits);
    matrix-seed only fills the contentless mechanical-trigger void.
    """
    eng = _make_engine()
    eng._active_grounding = {
        "consumer": "knowledge", "concept_id": "warmth",
        "entry_primitive": "HYPOTHESIZE", "request_id": "req-7",
        "question_type": "hypothesize_cause",
    }
    eng._start_chain("concept_grounding(knowledge:warmth)", [0.0] * 132)
    assert eng.state.grounding_concept == "warmth"
    assert eng.state.grounding_consumer == "knowledge"
    assert eng.state.grounding_request_id == "req-7"        # ARC-4 emit WILL fire
    assert eng.state.entry_primitive == "HYPOTHESIZE"


if __name__ == "__main__":
    test_matrix_seed_flag_default_on_and_configurable()
    test_matrix_seeded_chain_walks_concept_no_arc4_emit()
    test_matrix_seed_round_robin_walks_buffer()
    test_consumer_grounding_not_displaced_by_matrix_seed()
    print("OK — M3 matrix-seed checks passed")
