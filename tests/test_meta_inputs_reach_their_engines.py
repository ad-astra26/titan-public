"""The inputs meta-reasoning lost with the spirit_worker reach their engines again — through cognitive_worker's
dispatch.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from titan_hcl import bus

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "titan_hcl" / "modules" / "cognitive_worker.py"
SEVEN = ("META_CGN_SIGNAL", "META_TEACHER_FEEDBACK", "META_TEACHER_GROUNDING", "META_LANGUAGE_REWARD", "META_EVENT_REWARD",
         "META_PERSONA_REWARD", "CGN_STATE_SNAPSHOT")
CHAIN = 123


@pytest.fixture
def refs(tmp_path):
    """state_refs as the worker holds them — REAL MetaCGNConsumer, REAL ChainIQL with one concluded chain, the
    engine's own reward methods bound onto a stand-in engine (the full engine needs the whole cognitive boot), the
    coordinator's own `update_cgn_snapshot`.
    """
    from titan_hcl.logic.chain_iql import ChainIQL
    from titan_hcl.logic.inner_coordinator import InnerTrinityCoordinator
    from titan_hcl.logic.meta_cgn import MetaCGNConsumer
    from titan_hcl.logic.meta_reasoning import MetaReasoningEngine

    iql = ChainIQL(dna={}, save_dir=str(tmp_path / "iql"))
    iql.record_chain_outcome(task_emb=np.zeros(iql._task_dim, dtype=np.float32),
                             chain=["FORMULATE.define", "RECALL.chain_archive", "EVALUATE.check"], task_success=0.4,
                             primitives=["FORMULATE", "RECALL", "EVALUATE"], domain="social", chain_id=CHAIN)
    engine = SimpleNamespace(_meta_cgn=MetaCGNConsumer(send_queue=None, save_dir=str(tmp_path / "cgn"), titan_id="T1"),
                             _chain_iql=iql, _external_reward_blend_alpha=0.5, _last_concluded_chain_id=CHAIN)
    engine.add_external_reward = MetaReasoningEngine.add_external_reward.__get__(engine)
    engine.get_last_chain_id = MetaReasoningEngine.get_last_chain_id.__get__(engine)
    coord = SimpleNamespace(_cgn_snapshot={})
    coord.update_cgn_snapshot = InnerTrinityCoordinator.update_cgn_snapshot.__get__(coord)
    return {"meta_engine": engine, "coordinator": coord}


def _deliver(refs, msg_type: str, payload: dict, src: str = "sender") -> None:
    from titan_hcl.modules import cognitive_worker as cw
    cw._dispatch_meta_input(refs, {"type": msg_type, "src": src, "dst": "cognitive_worker", "payload": payload})


def _success(refs) -> float:
    return refs["meta_engine"]._chain_iql.buffer[-1]["task_success"]


def test_a_cross_consumer_signal_updates_META_CGN(refs):
    cgn = refs["meta_engine"]._meta_cgn
    p = cgn._primitives["FORMULATE"]
    before = p.alpha + p.beta
    _deliver(refs, bus.META_CGN_SIGNAL, {"consumer": "language", "event_type": "concept_grounded", "intensity": 1.0,
                                         "domain": "language"}, src="language")
    assert cgn._signals_received == 1, "the signal did not reach META-CGN"
    assert p.alpha + p.beta > before, "the signal arrived and changed no belief"


def test_a_signal_with_no_consumer_field_is_attributed_to_its_sender(refs):
    cgn = refs["meta_engine"]._meta_cgn
    _deliver(refs, bus.META_CGN_SIGNAL, {"event_type": "concept_grounded"}, src="language")     # recovered: consumer ← msg.src
    assert cgn._signals_received == 1 and cgn._signals_applied == 1


def test_teacher_grounding_nudges_the_primitives_belief(refs):
    p = refs["meta_engine"]._meta_cgn._primitives["FORMULATE"]
    before = p.alpha
    _deliver(refs, bus.META_TEACHER_GROUNDING, {"chain_id": 1, "primitive_id": "FORMULATE", "label_quality": 0.9,
                                                "ctx_fingerprint": "social|WONDER|none", "grounding_weight": 0.15})
    assert p.alpha > before


def test_teacher_feedback_blends_into_the_chain_with_the_teachers_own_alpha(refs):
    _deliver(refs, bus.META_TEACHER_FEEDBACK, {"llm_ok": True, "chain_id": CHAIN, "quality_score": 0.9, "reward_bonus": 0.05})
    assert _success(refs) == pytest.approx(0.4 * 0.95 + 0.9 * 0.05)          # alpha = reward_bonus, NOT the engine's blend


def test_teacher_feedback_from_a_failed_LLM_call_shapes_nothing(refs):
    _deliver(refs, bus.META_TEACHER_FEEDBACK, {"llm_ok": False, "chain_id": CHAIN, "quality_score": 0.9, "reward_bonus": 0.05})
    _deliver(refs, bus.META_TEACHER_FEEDBACK, {"llm_ok": True, "chain_id": CHAIN, "quality_score": 0.9, "reward_bonus": 0.0})
    assert _success(refs) == pytest.approx(0.4)


def test_a_language_reward_reaches_the_chain_it_names(refs):
    _deliver(refs, bus.META_LANGUAGE_REWARD, {"chain_id": CHAIN, "reward": 0.8, "vocab_delta": 2})
    assert _success(refs) == pytest.approx(0.4 * 0.5 + 0.8 * 0.5)            # the engine's blend alpha (0.5 here)
    _deliver(refs, bus.META_LANGUAGE_REWARD, {"reward": 0.0})                # no chain_id → not applied to anything
    assert _success(refs) == pytest.approx(0.6)


@pytest.mark.parametrize("msg_type", ["META_EVENT_REWARD", "META_PERSONA_REWARD"])
def test_an_event_or_persona_reward_reaches_the_LAST_concluded_chain(refs, msg_type):
    _deliver(refs, getattr(bus, msg_type), {"quality": 1.0, "window_number": 7, "session_id": "s"})   # carries no chain_id
    assert _success(refs) == pytest.approx(0.4 * 0.5 + 1.0 * 0.5)


def test_a_reward_before_any_chain_has_concluded_is_dropped_not_misapplied(refs):
    refs["meta_engine"]._last_concluded_chain_id = -1
    _deliver(refs, bus.META_EVENT_REWARD, {"quality": 1.0})
    assert _success(refs) == pytest.approx(0.4)


def test_a_CGN_snapshot_reaches_the_coordinator(refs):
    _deliver(refs, bus.CGN_STATE_SNAPSHOT, {"consumers": 9, "v_mean": 0.42})
    assert refs["coordinator"]._cgn_snapshot == {"consumers": 9, "v_mean": 0.42}


def test_a_message_arriving_before_the_engines_exist_is_survived(tmp_path):
    for t in SEVEN:
        _deliver({}, getattr(bus, t), {"chain_id": 1, "quality": 1.0, "event_type": "x"})       # boot window: no engine yet


# ── the product routes them: the worker's LOOP, and the senders' address ─────────────────────────────────────────────────

def test_the_workers_loop_hands_every_one_of_the_seven_types_to_the_dispatch():
    from titan_hcl.modules import cognitive_worker as cw
    assert cw.META_INPUT_TYPES == frozenset(getattr(bus, t) for t in SEVEN)
    tree = ast.parse(WORKER.read_text(encoding="utf-8"))
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "cognitive_worker_main")
    routed = [n for n in ast.walk(main) if isinstance(n, ast.If) and "META_INPUT_TYPES" in ast.unparse(n.test)
              and any(isinstance(c, ast.Call) and getattr(c.func, "id", "") == "_dispatch_meta_input" for b in n.body for c in ast.walk(b))]
    assert len(routed) == 1, "cognitive_worker_main does not route META_INPUT_TYPES to _dispatch_meta_input (or does it twice)"


@pytest.mark.skipif(not (ROOT / "scripts" / "check_bus_destinations.py").is_file(),
                    reason="the destination gate is our tooling and is not part of the published tree")
def test_every_sender_of_the_seven_addresses_the_worker_that_holds_the_engines():
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_bus_destinations as gate
    sites, _ = gate.send_sites(ROOT)
    for t in SEVEN:
        dsts = {(f, dst) for f, _, typ, dst in sites if typ == t}
        assert dsts, f"no literal send site found for {t} — the scan went blind, or the sender is gone"
        assert {d for _, d in dsts} == {"cognitive_worker"}, f"{t} is sent to {sorted(dsts)}"
    assert "cognitive_worker" in gate.registry(ROOT)
