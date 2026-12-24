"""cognitive_worker — Python L2 module hosting the L3 cognitive engines."""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from queue import Empty

from titan_hcl import bus
from titan_hcl._phase_c_constants import (
    COGNITIVE_EPOCH_DEFAULT_INTERVAL_S,
    COGNITIVE_EPOCH_MAX_INTERVAL_S,
    COGNITIVE_EPOCH_MIN_INTERVAL_S,
    COGNITIVE_PERSIST_EVERY_N_EPOCHS,
)
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev
from titan_hcl.params import get_params
from titan_hcl.params import load_titan_params
from titan_hcl.utils.silent_swallow import swallow_warn

logger = logging.getLogger(__name__)

# Heartbeat cadence per (10s — guardian_HCL liveness contract).
_HEARTBEAT_INTERVAL_S = 10.0
# Main loop poll cadence (kept tight so MODULE_SHUTDOWN is responsive).
_POLL_INTERVAL_S = 0.2

# module-level readiness sentinel; SHM heartbeat
# is suppressed until the worker has finished in-process scaffolding.
_WORKER_READY: bool = False

# process-global ModuleStateWriter ref. Set
# cognitive_worker_main; consumed by _send_heartbeat so the SHM heartbeat
# rides alongside the bus heartbeat on the same cadence.
_STATE_WRITER = None




def _build_reasoning_response(reasoning_engine, name: str,
                              payload: dict) -> dict:
    """Build a reasoning-kind response. The `name` is the post-dot portion of the selected recruiter (e.g.,
    "DECOMPOSE", "COMPARE", "CONTRAST", "IF_THEN", "ANALOGIZE", "GENERALIZE", "consistency_check").
    """
    if reasoning_engine is None:
        return {"engine": "unavailable", "name": name,
                "suggested_action": "fallback_static"}
    try:
        stats = reasoning_engine.get_stats() or {}
    except Exception:
        stats = {}
    commit_rate = float(stats.get("commit_rate", 0.0))
    avg_len = float(stats.get("avg_chain_length", 0.0))
    # reasoning_CGN_FIX.md Fix4 — suggested_action derived
    # engine's real state. Consumers feed this to their outcome computer
    # to learn whether the suggestion was useful.
    if commit_rate < 0.5:
        # Engine is committing rarely → suggest more aggressive primitive
        sugg = "decompose_deeper" if name in ("DECOMPOSE", "default") else \
               "try_alternate_primitive"
    elif avg_len < 5.0:
        sugg = "extend_chain"
    else:
        sugg = "synthesize_now"
    return {
        "engine": "reasoning",
        "name": name,
        "chains_total": int(stats.get("total_chains", 0)),
        "chains_commit_rate": commit_rate,
        "avg_chain_length": avg_len,
        "buffer_size": int(stats.get("buffer_size", 0)),
        "question_type": payload.get("question_type", ""),
        "consumer_id": payload.get("consumer_id", ""),
        "suggested_action": sugg,
    }


def _build_pattern_response(state_refs: dict, name: str,
                            payload: dict) -> dict:
    """Build a pattern_primitives-kind response. The `name` is the post-dot recruiter portion (e.g.,
    "extract_structure", "merge", "abstract", "match", "extrapolate").
    """
    chain_archive = state_refs.get("chain_archive")
    if chain_archive is None:
        return {"engine": "unavailable", "name": name,
                "suggested_action": "fallback_static"}
    try:
        # chain_archive.query_high_scoring returns recent high-quality
        # chains — proxy for "patterns that recently worked"
        top_chains = chain_archive.query_high_scoring(limit=5) or []
    except Exception:
        top_chains = []
    # Fix4 — suggested_action derived from pattern frequency
    if not top_chains:
        sugg = "explore_new_pattern"
    elif name == "extract_structure":
        sugg = "match_existing_top_pattern"
    elif name == "merge":
        sugg = "merge_top_2_patterns"
    elif name == "abstract":
        sugg = "abstract_top_pattern"
    else:  # match / extrapolate / default
        sugg = "extrapolate_from_top"
    return {
        "engine": "pattern_primitives",
        "name": name,
        "top_chain_count": len(top_chains),
        "top_chain_ids": [int(c.get("chain_id", -1))
                          for c in top_chains if isinstance(c, dict)],
        "question_type": payload.get("question_type", ""),
        "suggested_action": sugg,
    }


def _build_meta_wisdom_response(meta_engine, name: str,
                                payload: dict) -> dict:
    """meta_wisdom.{query_by_embedding,store_wisdom} response — delegates to MetaCGNConsumer.handle_knowledge_request
    (which lives inside MetaReasoningEngine instantiated in cognitive_worker per canonical home).
    reasoning_CGN_FIX.md row 4.
    """
    if meta_engine is None:
        return {"engine": "unavailable", "name": name,
                "suggested_action": "fallback_static"}
    mcgn = getattr(meta_engine, "_meta_cgn", None)
    if mcgn is None:
        return {"engine": "meta_cgn_not_initialized", "name": name,
                "suggested_action": "fallback_static"}
    legacy_req = {
        "topic": payload.get("topic", "") or payload.get("payload_snippet", ""),
        "requestor": "meta_service",
        "urgency": 0.5,
        "request_id": str(payload.get("correlation_id", ""))[:16],
        "name": name,
        "consumer_id": payload.get("consumer_id", ""),
    }
    try:
        response = mcgn.handle_knowledge_request(legacy_req) or {}
    except Exception as e:
        return {"engine": "meta_wisdom", "name": name, "error": str(e),
                "suggested_action": "fallback_static"}
    # Fix4 — suggested_action from wisdom confidence
    confidence = float(response.get("confidence", 0.0))
    if confidence >= 0.7:
        sugg = "apply_high_conf_wisdom"
    elif confidence >= 0.4:
        sugg = "consider_wisdom_with_doubt"
    elif name == "store_wisdom":
        sugg = "store_new_wisdom"
    else:
        sugg = "seek_more_wisdom"
    return {
        "engine": "meta_wisdom",
        "name": name,
        "topic": legacy_req["topic"],
        "confidence": confidence,
        "summary": response.get("summary", ""),
        "source": response.get("source", "meta_cgn"),
        "suggested_action": sugg,
    }


def _build_language_transitional_response(name: str, payload: dict) -> dict:
    """language.* transitional response — cognitive_worker doesn't host LanguageReasoner directly. This is a
    placeholder until the future language_worker carve-out ships per L2 separation strategy (currently not in the
    table — TBD). Returns a minimal-but-shaped response so the consumer's outcome computer sees real input rather
    than a None/exception. reasoning_CGN_FIX.md row 3.
    """
    # Fix4 — transitional but still useful suggested_action for consumers
    return {
        "engine": "language",
        "name": name,
        "status": "transitional_target_no_language_worker_yet",
        "consumer_id": payload.get("consumer_id", ""),
        "topic": payload.get("topic", ""),
        "note": ("language_reasoner currently inline in spirit_worker; "
                 "resolver retargets to language_worker when that "
                 "extraction ships per rFP_titan_hcl_l2_separation_strategy"),
        "suggested_action": "expand_vocab_via_grounding",
    }


def _build_chain_archive_response(chain_archive, name: str,
                                  payload: dict) -> dict:
    """Build a chain_archive-kind response. The `name` is the post-dot recruiter portion (typically "query")."""
    if chain_archive is None:
        return {"engine": "unavailable", "name": name,
                "suggested_action": "fallback_static"}
    consumer_id = payload.get("consumer_id", "")
    # Map consumer → domain heuristic (matches the chain_archive domain
    # column written by reasoning.py chain conclude).
    _domain_hint = {
        "language": "language",
        "knowledge": "knowledge",
        "social": "outer_perception",
        "reasoning": "inner_spirit",
        "emotional": "emot",
        "self_model": "introspect",
        "coding": "knowledge",
        "dreaming": "inner_spirit",
        "reflection": "introspect",
    }.get(consumer_id, "general")
    try:
        rows = chain_archive.query_by_domain(_domain_hint, limit=5) or []
    except Exception:
        rows = []
    # Fix4 — suggested_action from query yield
    if len(rows) >= 3:
        sugg = "recall_strong_prior"
    elif len(rows) >= 1:
        sugg = "recall_weak_prior"
    else:
        sugg = "explore_new_chain"
    return {
        "engine": "chain_archive",
        "name": name,
        "domain": _domain_hint,
        "matched_count": len(rows),
        "top_chain_ids": [int(r.get("chain_id", -1))
                          for r in rows if isinstance(r, dict)][:5],
        "suggested_action": sugg,
    }

_COGNITIVE_WORKER_SUBSCRIBE_TOPICS = [
    bus.KERNEL_EPOCH_TICK,         # circadian phase update (1Hz)
    bus.CGN_DREAM_CONSOLIDATE,     # → coordinator.dreaming.consolidate_pending
    # dream_state_worker forwards DREAM_WAKE_REQUEST here
    # (dst="cognitive" targeted; broadcast_topics inclusion is defensive +
    # explicit so the subscription contract is visible in this list).
    bus.DREAM_WAKE_FORWARD,        # → coordinator.dreaming.request_wake(reason)
    bus.FORCE_DREAM_REQUEST,       # → coordinator.dreaming.request_dream(reason)
    bus.CONVERSATION_STIMULUS,     # chat → reasoning_engine.observe_stimulus
    bus.EXPERIENCE_STIMULUS,       # experience replay → reasoning_engine
    bus.MEDITATION_COMPLETE,       # meditation phase tracking via coordinator
    bus.MODULE_SHUTDOWN,           # clean shutdown
    bus.SAVE_NOW,                  # shadow_swap orchestrator (when re-enabled)
    bus.ADVISOR_REFRACTORY_STATE,  # cache → SPEAK gate (skip emit if refractory)
    bus.PREDICTION_GENERATED,      # cache → _latest_prediction for novelty consumer
    bus.SPEAK_REQUEST_PENDING,     # → state_refs["_speak_pending_from_bus"]
    bus.NS_REWARD,                 # → neural_nervous_system.record_outcome
    bus.HORMONE_CONSUME,           # → neural_nervous_system._hormonal.consume
    bus.EXPERIENCE_RECORD,         # → _dispatch_experience_record (exp_orchestrator.record_outcome)
    bus.EPISODE_RECORD,            # → _dispatch_episode_record (episodic_mem.record_episode)
    # WORD_LEARNED — language_worker word-grounding (
    # rehoming Tier 2). cognitive_worker owns episodic_mem + working_mem, so it
    # does BOTH the word_learned episode + the active_word working-mem attend.
    bus.WORD_LEARNED,              # → record_episode("word_learned") + working_mem.attend("active_word")
    # TURN_CONTEXT — the 2nd deferred WM leg.
    # synthesis re-emits per chat turn; cognitive_worker attends conversation_context
    # (the current interlocutor) into the canonical working_mem. UNGATED, per-turn.
    bus.TURN_CONTEXT,              # → working_mem.attend("conversation_context")
    bus.MEMORY_RECALL_PERTURBATION,  # → msl.i_depth + working_mem.attend
    # TEACHER_SIGNALS —. language_worker teacher feedback
    # re-homed from the retired spirit_worker. Restored legs: MSL concept
    # grounding + neuromod nudge (others superseded/covered — see handler).
    bus.TEACHER_SIGNALS,             # → msl.concept_grounder + neuromod nudge
    # OUTER_OBSERVATION —. action-result observation
    # re-homed from the retired spirit_worker. Only the X-engagement→MSL leg
    # is live-needed here (other legs superseded/re-homed — see handler).
    bus.OUTER_OBSERVATION,           # → msl.signal_engagement
    bus.PREDICTION_STATS_UPDATED,  # → state_refs["_prediction_stats"]
    bus.EXPRESSION_COMPOSITES_UPDATED,  # → state_refs["_expression_composites"]
    bus.KIN_SIGNATURE_UPDATED,     # → state_refs["_kin_signature"]
    bus.NEUROMOD_STATS_UPDATED,    # → state_refs["_last_neuromod_stats"]
    bus.KIN_SIGNAL,
    bus.CGN_KNOWLEDGE_REQ,
    bus.META_REASON_REQUEST,
    bus.META_REASON_OUTCOME,
    bus.CGN_CONCEPT_GROUNDED,      # → meta_engine.note_concept_grounded
    bus.CGN_KNOWLEDGE_RESP,
    bus.TIMECHAIN_QUERY_RESP,
    bus.CONTRACT_LIST_RESP,
]


# ARG ORDER (template-critical — see module docstring): every Guardian-spawned
# L2 worker entry follows (recv_queue, send_queue, name, config).
@with_error_envelope(module_name="cognitive_worker", subsystem="entry", severity=_phase11_sev.FATAL)
def cognitive_worker_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """Main loop for the cognitive_worker subprocess."""
    project_root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from titan_hcl.core.worker_bus_bootstrap import setup_worker_bus
    try:
        recv_queue, send_queue, _bus_client = setup_worker_bus(
            name, recv_queue, send_queue,
            topics=_COGNITIVE_WORKER_SUBSCRIBE_TOPICS,
        )
    except Exception as _err:
        logger.error(
            "[CognitiveWorker] setup_worker_bus failed: %s — exiting", _err,
            exc_info=True)
        return

    if _bus_client is not None and hasattr(_bus_client, "subscribe_alias"):
        try:
            _bus_client.subscribe_alias("meta_service")
            logger.info(
                "[CognitiveWorker] BUS_SUBSCRIBE alias 'meta_service' registered (Session 3 response routing)")
        except Exception as _alias_err:
            logger.warning(
                "[CognitiveWorker] subscribe_alias('meta_service') failed: %s",
                _alias_err)

    try:
        from titan_hcl.core.worker_lifecycle import install_parent_death_signal
        install_parent_death_signal()
    except Exception as _err:
        logger.debug("[CognitiveWorker] pdeathsig install skipped: %s", _err)

    from titan_hcl.core.state_registry import resolve_titan_id
    titan_id = (
        (get_params("info_banner") or {}).get("titan_id")
        or resolve_titan_id()
    )
    boot_ts = time.time()

    global _WORKER_READY, _STATE_WRITER
    _WORKER_READY = False

    try:
        from titan_hcl.core.module_state import BootPriority, ModuleStateWriter
        _STATE_WRITER = ModuleStateWriter(
            module_name="cognitive_worker",
            layer="L2",
            boot_priority=BootPriority.MANDATORY,
        )
        _STATE_WRITER.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        _STATE_WRITER = None
        logger.warning(
            "[CognitiveWorker] Phase 11 ModuleStateWriter init failed: %s",
            _sw_err)

    logger.info(
        "[CognitiveWorker] Booting (titan_id=%s, l0_rust=true) — chunk 8E "
        "skeleton. Bus dispatcher / epoch driver / snapshot publishers "
        "land in chunks 8F–8H.", titan_id)

    state_refs = _init_cognitive_engines(config, send_queue)

    state_refs["_inner_body_state"] = [0.5] * 5
    state_refs["_outer_body_state"] = [0.5] * 5
    state_refs["_inner_mind_state"] = [0.5] * 15
    state_refs["_outer_mind_state"] = [0.5] * 15
    state_refs["_inner_spirit_state"] = [0.5] * 45
    state_refs["_outer_spirit_state"] = [0.5] * 45
    state_refs["_circadian_phase"] = 0.0  # KERNEL_EPOCH_TICK target

    # === MODULE-IFIC: consciousness DB + topology (chunk 8G epoch driver) ===
    try:
        from titan_hcl.logic.consciousness_epoch import _init_consciousness  # Phase 10D
        state_refs["consciousness"] = _init_consciousness(config)
    except Exception as _err:
        logger.warning("[CognitiveWorker] _init_consciousness failed: %s", _err)
        state_refs["consciousness"] = None

    state_refs["_meta_service"] = None
    state_refs["_meta_recruitment"] = None
    try:
        from titan_hcl.logic.meta_recruitment import MetaRecruitment
        state_refs["_meta_recruitment"] = MetaRecruitment()
        _mr_health = state_refs["_meta_recruitment"].catalog_health_check()
        logger.info(
            "[CognitiveWorker] Meta-recruitment booted: %d keys, %d recruiters, "
            "%d stale (resolvers register after MetaService init)",
            _mr_health["catalog_keys"], _mr_health["recruiters_total"],
            _mr_health["stale_recruiter_count"])
    except Exception as _mrc_err:
        logger.warning("[CognitiveWorker] Meta-recruitment init: %s", _mrc_err)

    try:
        from titan_hcl.logic.meta_service import MetaService
        def _meta_service_emit(_msg):
            try:
                send_queue.put_nowait(_msg)
            except Exception as _mse_err:
                logger.debug("[MetaService] send_queue put failed: %s",
                             _mse_err)
        state_refs["_meta_service"] = MetaService(
            response_emitter=_meta_service_emit,
            outcome_sink=None,
            recruitment=state_refs["_meta_recruitment"],
        )
        logger.info(
            "[CognitiveWorker] Meta-service booted (Session 3 live dispatch)")
        _eng_for_grounding = state_refs.get("meta_engine")
        if _eng_for_grounding is not None and state_refs["_meta_service"] is not None:
            state_refs["_meta_service"]._grounding_sink = \
                _eng_for_grounding.enqueue_grounding
            logger.info(
                "[CognitiveWorker] — meta_service grounding_sink wired to meta_engine.enqueue_grounding (learning-event Path "
                "#0 ACTIVE)")
        else:
            logger.warning(
                "[CognitiveWorker] — meta_engine=%s at meta-service init; grounding_sink NOT wired (Path #0 INACTIVE)",
                "present" if _eng_for_grounding is not None else "MISSING")
    except Exception as _ms_err:
        logger.warning("[CognitiveWorker] Meta-service init: %s", _ms_err)

    if state_refs["_meta_recruitment"] is not None:
        try:
            from titan_hcl.logic.meta_resolvers import (
                register_default_resolvers as _rdr,
            )
            _pending_reg = (state_refs["_meta_service"].pending_registry
                            if state_refs["_meta_service"] is not None
                            else None)
            _engine_recall = None
            _recall_enabled = True
            _recall_soft_fallback = True
            try:
                from titan_hcl.synthesis.bridge_recall import BridgeRecall
                from titan_hcl.synthesis.recall_reader import build_recall_reader
                _meta_cfg = {}
                try:
                    import tomllib as _toml
                    _pp = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "titan_params.toml")
                    with open(_pp, "rb") as _f:
                        _meta_cfg = (_toml.load(_f)
                                     .get("synthesis", {}).get("meta", {}))
                except Exception:
                    _meta_cfg = {}
                _recall_enabled = bool(_meta_cfg.get("recall_engine_enabled", True))
                _recall_soft_fallback = bool(
                    _meta_cfg.get("recall_parity_soft_fallback", True))
                if _recall_enabled:
                    _data_dir = os.environ.get("TITAN_DATA_DIR", "data")
                    _engine_recall = build_recall_reader(
                        data_dir=_data_dir,
                        bridge_recall=BridgeRecall(),
                    )
            except Exception as _er_err:
                logger.warning(
                    "[CognitiveWorker] recall reader build failed: %s — RECALL stays on legacy dispatch", _er_err)
                _engine_recall = None
            _rr = _rdr(
                state_refs["_meta_recruitment"],
                send_queue=send_queue,
                pending_registry=_pending_reg,
                engine_recall=_engine_recall,
                recall_engine_enabled=_recall_enabled,
                recall_soft_fallback=_recall_soft_fallback,
            )
            logger.info(
                "[CognitiveWorker] Session 3 resolvers bound: %d/%d "
                "(pending_registry=%s, RECALL operator=%s)",
                sum(1 for v in _rr.values() if v), len(_rr),
                "wired" if _pending_reg is not None else "None",
                "EngineRecall (INV-Syn-22)" if _engine_recall is not None
                else "legacy")
        except Exception as _rdr_err:
            logger.warning(
                "[CognitiveWorker] Session 3 resolver registration failed: %s",
                _rdr_err)

    _coord = state_refs.get("coordinator")
    _ms = state_refs.get("_meta_service")
    _mr = state_refs.get("_meta_recruitment")
    if _coord is not None:
        if _ms is not None:
            _coord._meta_service = _ms
        if _mr is not None:
            _coord._meta_recruitment = _mr
        logger.info(
            "[CognitiveWorker] Coordinator wired to MetaService=%s + "
            "MetaRecruitment=%s (Session 3 /v4/meta-service path)",
            "OK" if _ms is not None else "None",
            "OK" if _mr is not None else "None")

    state_refs["_neuromod_reader"] = _make_neuromod_reader()

    state_refs["_shm_reader_bank"] = _init_shm_reader_bank(titan_id)

    state_refs["expression_state_reader"] = None
    try:
        from titan_hcl.core.state_registry import (
            StateRegistryReader, ensure_shm_root,
        )
        from titan_hcl.logic.expression_state_specs import (
            EXPRESSION_STATE_SPEC,
        )
        state_refs["expression_state_reader"] = StateRegistryReader(
            EXPRESSION_STATE_SPEC, ensure_shm_root(titan_id))
    except Exception as _exrerr:
        logger.warning(
            "[CognitiveWorker] expression_state_reader init failed: %s — "
            "expression_fire_rate input to chi will fall back to 0",
            _exrerr)

    state_refs["_inner_spirit_stop_event"] = threading.Event()
    try:
        from titan_hcl.logic.inner_spirit_sidecar import (
            start_inner_spirit_sensor_refresh)
        state_refs["_inner_spirit_sensor_thread"] = (
            start_inner_spirit_sensor_refresh(
                config=config,
                stop_event=state_refs["_inner_spirit_stop_event"],
                logger=logger,
                log_prefix="[CognitiveWorker]",
            ))
    except Exception:
        logger.critical(
            "[CognitiveWorker] failed to import/start inner_spirit_sidecar "
            "— inner_spirit_45d.bin will starve.", exc_info=True)
        state_refs["_inner_spirit_sensor_thread"] = None

    logger.info(
        "[CognitiveWorker] all engines initialized: reasoning=%s meta=%s "
        "dreaming=%s pi_monitor=%s NS=%s coord=%s obs=%s",
        state_refs["reasoning_engine"] is not None,
        state_refs["meta_engine"] is not None,
        (state_refs["coordinator"] is not None
         and getattr(state_refs["coordinator"], "dreaming", None) is not None),
        state_refs["pi_monitor"] is not None,
        state_refs["neural_nervous_system"] is not None,
        state_refs["coordinator"] is not None,
        state_refs["observable_engine"] is not None,
    )

    # MODULE_READY bus-emit deleted.
    # SHM slot transitions starting → booted; titan_hcl's 1Hz SHM poll
    # dispatches MODULE_PROBE_REQUEST after seeing this.
    _WORKER_READY = True
    if _STATE_WRITER is not None:
        try:
            _STATE_WRITER.write_state("booted")
            logger.info(
                "[CognitiveWorker] SHM slot state=booted (awaiting MODULE_PROBE_REQUEST from titan_hcl)")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[CognitiveWorker] Phase 11 write_state(booted) failed: %s",
                _swb_err)
    logger.info("[CognitiveWorker] online")

    try:
        # Phase 10E — snapshot builders relocated out of the retiring spirit_loop
        # into logic/snapshot_builders.py (driven here; they read cognitive_worker's
        # in-process engine objects via state_refs).
        from titan_hcl.logic.snapshot_builders import start_snapshot_builder_threads
        start_snapshot_builder_threads(
            state_refs, config, send_queue=send_queue, name=name)
        logger.info(
            "[CognitiveWorker] snapshot builder threads launched — "
            "*_UPDATED publishers active (reasoning=%s meta=%s dreaming=%s "
            "pi_monitor=%s NS=%s coord=%s expr=%s)",
            state_refs.get("reasoning_engine") is not None,
            state_refs.get("meta_engine") is not None,
            (state_refs.get("coordinator") is not None
             and getattr(state_refs.get("coordinator"), "dreaming", None) is not None),
            state_refs.get("pi_monitor") is not None,
            state_refs.get("neural_nervous_system") is not None,
            state_refs.get("coordinator") is not None,
            state_refs.get("expression_manager") is not None,
        )
    except Exception as _err:
        logger.error(
            "[CognitiveWorker] snapshot builder threads start failed — "
            "/v4/* routes will return empty values: %s", _err, exc_info=True)

    _epoch_stop_event = threading.Event()
    _epoch_early_fire_event = threading.Event()
    state_refs["_epoch_early_fire_event"] = _epoch_early_fire_event
    _epoch_thread = threading.Thread(
        target=_cognitive_epoch_loop,
        args=(state_refs, config, send_queue, name,
              _epoch_stop_event, _epoch_early_fire_event),
        name=f"cognitive_epoch_{titan_id}",
        daemon=True,
    )
    _epoch_thread.start()
    logger.info(
        "[CognitiveWorker] epoch driver started "
        "(default=%.2fs, min=%.2fs, max=%.2fs, persist_every=%d)",
        COGNITIVE_EPOCH_DEFAULT_INTERVAL_S,
        COGNITIVE_EPOCH_MIN_INTERVAL_S,
        COGNITIVE_EPOCH_MAX_INTERVAL_S,
        COGNITIVE_PERSIST_EVERY_N_EPOCHS,
    )

    # v0 app-inbox consumer — drains phone→kernel
    # Channel-2 responses/feedback + logs declared availability. Observability ONLY (no
    # self-regulation; that's missions). Best-effort daemon; never fatal.
    try:
        from titan_hcl.utils.app_inbox_consumer import start_app_inbox_consumer
        state_refs["_app_inbox_stop_event"] = start_app_inbox_consumer()
    except Exception as e:
        logger.warning("[CognitiveWorker] app-inbox consumer not started: %s", e)

    try:
        from titan_hcl.core.readiness_reporter import trivial_reporter
        _b1_reporter = trivial_reporter(
            worker_name=name, layer="L2", send_queue=send_queue,
            save_state_cb=lambda: [],   # MODULE-IFIC: chunk 8G/8I wire state files
        )
    except Exception:
        _b1_reporter = None

    last_heartbeat_ts = 0.0
    last_meta_sweep_ts = 0.0
    _META_SWEEP_INTERVAL_S = 1.0  # sweep stale dispatches every ~1s
    while True:
        now = time.time()
        if now - last_heartbeat_ts >= _HEARTBEAT_INTERVAL_S:
            _send_heartbeat(send_queue, name)
            last_heartbeat_ts = now
        if now - last_meta_sweep_ts >= _META_SWEEP_INTERVAL_S:
            _ms = state_refs.get("_meta_service")
            if _ms is not None:
                try:
                    _ms.sweep_timeouts()
                except Exception as _sw_err:
                    logger.warning(
                        "[MetaService] sweep_timeouts error: %s", _sw_err)
            last_meta_sweep_ts = now

        try:
            msg = recv_queue.get(timeout=_POLL_INTERVAL_S)
        except Empty:
            continue
        except (KeyboardInterrupt, SystemExit):
            break
        except Exception:
            continue

        msg_type = msg.get("type")

        # ── — MODULE_PROBE_REQUEST handler ─────────
        if msg_type == bus.MODULE_PROBE_REQUEST and _STATE_WRITER is not None:
            try:
                from titan_hcl.core.probe_dispatcher import (
                    handle_module_probe_request,
                )
                handle_module_probe_request(
                    msg,
                    probe_fn=None,  # trivial pass-through
                    send_queue=send_queue,
                    module_name=name,
                    state_writer=_STATE_WRITER,
                )
            except Exception as _phb_err:  # noqa: BLE001
                logger.warning(
                    "[CognitiveWorker] Phase 11 probe handler raised: %s",
                    _phb_err)
            continue

        # shadow swap dispatch.
        if _b1_reporter is not None and _b1_reporter.handles(msg_type):
            _b1_reporter.handle(msg)
            if _b1_reporter.should_exit():
                break
            continue

        # supervision-transfer dispatch — preserves spawn-mode adoption.
        try:
            from titan_hcl.core import worker_swap_handler as _swap
            if _swap.maybe_dispatch_swap_msg(msg):
                continue
        except Exception:
            pass

        if msg_type == bus.MODULE_SHUTDOWN:
            logger.info("[CognitiveWorker] Shutdown received — stopping epoch driver + persisting state")
            _epoch_stop_event.set()
            _epoch_early_fire_event.set()  # unblock the wait in epoch loop
            _epoch_thread.join(timeout=5.0)
            _shutdown_coord = state_refs.get("coordinator")
            if _shutdown_coord is not None and hasattr(
                    _shutdown_coord, "join_consolidation"):
                try:
                    _shutdown_coord.join_consolidation(timeout=15.0)
                except Exception as _jc_err:
                    logger.warning(
                        "[CognitiveWorker] join_consolidation on shutdown "
                        "failed: %s", _jc_err)
            try:
                _persist_engine_state(state_refs)
            except Exception as _err:
                logger.warning("[CognitiveWorker] final persist on shutdown failed: %s", _err)
            return

        try:
            payload = _decode_payload(msg.get("payload"))

            # BODY/MIND/SPIRIT_STATE no longer bus-dispatched
            # the epoch driver reads the 6 trinity tensors from SHM.
            if msg_type == bus.KERNEL_EPOCH_TICK:
                # Circadian phase (1Hz tick from Rust kernel-rs).
                # Used by epoch driver (chunk 8G) for arming logic.
                phase = payload.get("phase")
                if phase is not None:
                    state_refs["_circadian_phase"] = float(phase)

            elif msg_type == bus.CGN_DREAM_CONSOLIDATE:
                _dispatch_dream_consolidate(state_refs, payload)

            elif msg_type == bus.DREAM_WAKE_FORWARD:
                try:
                    coordinator = state_refs.get("coordinator")
                    dreaming = getattr(coordinator, "dreaming", None) \
                        if coordinator else None
                    if dreaming is not None and hasattr(dreaming, "request_wake"):
                        _wake_reason = str(payload.get("reason", "unspecified"))
                        _wake_source = str(payload.get("source", "unknown"))
                        dreaming.request_wake(
                            reason=f"{_wake_reason} (source={_wake_source})")
                        logger.info(
                            "[CognitiveWorker] DREAM_WAKE_FORWARD received "
                            "(reason=%s, source=%s) — coordinator.dreaming.request_wake() called",
                            _wake_reason, _wake_source)
                    else:
                        logger.warning(
                            "[CognitiveWorker] DREAM_WAKE_FORWARD received but "
                            "coordinator.dreaming.request_wake not available "
                            "(coordinator=%s, dreaming=%s) — wake request "
                            "dropped",
                            coordinator is not None, dreaming is not None)
                except Exception as _wake_err:
                    logger.warning(
                        "[CognitiveWorker] DREAM_WAKE_FORWARD dispatch failed: %s",
                        _wake_err, exc_info=True)

            elif msg_type == bus.FORCE_DREAM_REQUEST:
                try:
                    coordinator = state_refs.get("coordinator")
                    dreaming = getattr(coordinator, "dreaming", None) \
                        if coordinator else None
                    if dreaming is not None and hasattr(dreaming, "request_dream"):
                        _dream_reason = str(payload.get("reason", "admin_force"))
                        _dream_source = str(payload.get("source", "admin"))
                        dreaming.request_dream(
                            reason=f"{_dream_reason} (source={_dream_source})")
                        logger.info(
                            "[CognitiveWorker] FORCE_DREAM_REQUEST received "
                            "(reason=%s, source=%s) — coordinator.dreaming.request_dream() called",
                            _dream_reason, _dream_source)
                    else:
                        logger.warning(
                            "[CognitiveWorker] FORCE_DREAM_REQUEST received but "
                            "coordinator.dreaming.request_dream not available "
                            "(coordinator=%s, dreaming=%s) — dream request "
                            "dropped",
                            coordinator is not None, dreaming is not None)
                except Exception as _dream_err:
                    logger.warning(
                        "[CognitiveWorker] FORCE_DREAM_REQUEST dispatch failed: %s",
                        _dream_err, exc_info=True)

            elif msg_type in (bus.CONVERSATION_STIMULUS, bus.EXPERIENCE_STIMULUS):
                _dispatch_stimulus(state_refs, msg_type, payload)

            elif msg_type == bus.KIN_SIGNAL:
                try:
                    _kin_payload = payload or {}
                    _kin_resonance = float(_kin_payload.get("resonance", 0.0))
                    _kin_emotion = _kin_payload.get("kin_emotion", "neutral")
                    _kin_pubkey = str(_kin_payload.get("kin_pubkey", "unknown"))
                    _dispatch_experience_record(state_refs, {
                        "domain": "communication",
                        "action_taken": "kin_sense",
                        "outcome_score": _kin_resonance,
                        "context": {
                            "kin_pubkey": _kin_pubkey[:8],
                            "kin_emotion": _kin_emotion,
                        },
                    })
                    _kin_ep = int((state_refs.get("consciousness", {}) or {}).get(
                        "latest_epoch", {}).get("epoch_id", 0) or 0)
                    _dispatch_episode_record(state_refs, {
                        "event_type": "kin_exchange",
                        "description": (
                            f"Exchanged consciousness with my twin "
                            f"{_kin_pubkey[:8]} — resonance {_kin_resonance:.3f}, "
                            f"they felt {_kin_emotion}"),
                        "metric": _kin_resonance,
                        "epoch_id": _kin_ep,
                    })
                    if _kin_resonance > 0.5:
                        _kin_nr = state_refs.get("_neuromod_reader")
                        _kin_neuromods = _kin_nr() if _kin_nr else {}
                        _kin_da = float(_kin_neuromods.get("DA", 0.5))
                        if _kin_da > 0.5:
                            _send_msg(send_queue, bus.SOCIAL_CATALYST, name,
                                      "social_worker", {
                                          "type": "kin_resonance",
                                          "significance":
                                              min(1.0, _kin_resonance),
                                          "content": (
                                              f"Exchanged consciousness "
                                              f"with my twin — "
                                              f"resonance "
                                              f"{_kin_resonance:.3f}, "
                                              f"they felt {_kin_emotion}"),
                                          "data": {
                                              "resonance": _kin_resonance,
                                              "kin_emotion": _kin_emotion,
                                              "kin_id": _kin_pubkey[:8],
                                          },
                                      })
                            logger.info(
                                "[CognitiveWorker] kin_resonance catalyst "
                                "emitted (resonance=%.3f, DA=%.2f)",
                                _kin_resonance, _kin_da)
                except Exception as _kin_err:
                    logger.warning(
                        "[CognitiveWorker] KIN_SIGNAL handler error: %s",
                        _kin_err)

            elif msg_type == bus.MEDITATION_COMPLETE:
                _dispatch_meditation_complete(state_refs, payload)

            elif msg_type == bus.SAVE_NOW:
                # Persist all engine state (chunk 8G persistence cadence
                # is the 100-epoch tick; SAVE_NOW is the on-demand path
                # for shadow_swap readiness).
                _persist_engine_state(state_refs)

            elif msg_type == bus.ADVISOR_REFRACTORY_STATE:
                state_refs["_advisor_state"] = {
                    "action_refractory": payload.get("action_refractory", {}),
                    "cooldown_multiplier": payload.get("cooldown_multiplier", 9.0),
                    "ts": payload.get("ts", time.time()),
                }

            elif msg_type == bus.PREDICTION_GENERATED:
                state_refs["_latest_prediction"] = {
                    "total_predictions": payload.get("total_predictions", 0),
                    "total_surprises": payload.get("total_surprises", 0),
                    "last_prediction": payload.get("last_prediction"),
                    "ts": payload.get("ts", time.time()),
                }

            elif msg_type == bus.PREDICTION_STATS_UPDATED:
                state_refs["_prediction_stats"] = {
                    "novelty_signal": payload.get("novelty_signal", 0.0),
                    "total_predictions": payload.get("total_predictions", 0),
                    "total_surprises": payload.get("total_surprises", 0),
                    "ts": payload.get("ts", time.time()),
                }

            elif msg_type == bus.EXPRESSION_COMPOSITES_UPDATED:
                state_refs["_expression_composites"] = (
                    payload.get("composites") or payload or {})
                state_refs["_expression_composites_ts"] = payload.get(
                    "ts", time.time())

            elif msg_type == bus.KIN_SIGNATURE_UPDATED:
                state_refs["_kin_signature"] = {
                    "last_resonance": payload.get("last_resonance", 0.0),
                    "last_exchange_ts": payload.get("last_exchange_ts", 0.0),
                    "resonant_count": payload.get("resonant_count", 0),
                    "ts": payload.get("ts", time.time()),
                }

            elif msg_type == bus.NEUROMOD_STATS_UPDATED:
                state_refs["_last_neuromod_stats"] = {
                    "modulators": payload.get("modulators", {}) or {},
                    "modulation": payload.get("modulation", {}) or {},
                    "current_emotion": payload.get("current_emotion", "neutral"),
                    "emotion_confidence": payload.get("emotion_confidence", 0.0),
                    "total_evaluations": payload.get("total_evaluations", 0),
                    "ts": payload.get("ts", time.time()),
                }

            elif msg_type == bus.SPEAK_REQUEST_PENDING:
                state_refs["_speak_pending_from_bus"] = {
                    "urge": payload.get("urge", 0.0),
                    "hormones": payload.get("hormones", {}) or {},
                    "developmental_age": payload.get(
                        "developmental_age", 0),
                    "tier2_fired_composites": payload.get(
                        "tier2_fired_composites", []) or [],
                    "ts": payload.get("ts", time.time()),
                }

            elif msg_type == bus.NS_REWARD:
                nns = state_refs.get("neural_nervous_system")
                if nns is not None:
                    try:
                        nns.record_outcome(
                            reward=float(payload.get("reward", 0.0)),
                            program=str(payload.get("program", "")),
                            source=str(payload.get(
                                "source", "expression_worker")),
                        )
                    except Exception as _nsr_err:
                        logger.debug(
                            "[CognitiveWorker] NS_REWARD record_outcome "
                            "raised: %s", _nsr_err)

            elif msg_type == bus.HORMONE_CONSUME:
                nns = state_refs.get("neural_nervous_system")
                _hsys = getattr(nns, "_hormonal", None) if nns is not None else None
                if _hsys is not None:
                    consumption = payload.get("consumption", {}) or {}
                    for _hname, _amt in consumption.items():
                        try:
                            _horm = _hsys.get_hormone(_hname)
                            if _horm is not None:
                                _horm.consume(float(_amt))
                        except Exception as _hc_err:
                            logger.debug(
                                "[CognitiveWorker] HORMONE_CONSUME %s raised: %s",
                                _hname, _hc_err)

            elif msg_type == bus.EXPERIENCE_RECORD:
                _dispatch_experience_record(state_refs, payload)

            elif msg_type == bus.EPISODE_RECORD:
                _dispatch_episode_record(state_refs, payload)

            elif msg_type == bus.WORD_LEARNED:
                _wl_word = str(payload.get("word", "")).strip()
                if _wl_word:
                    _wl_conf = float(payload.get("confidence", 0.0) or 0.0)
                    _wl_ep = int((state_refs.get("consciousness", {}) or {}).get(
                        "latest_epoch", {}).get("epoch_id", 0) or 0)
                    _dispatch_episode_record(state_refs, {
                        "event_type": "word_learned",
                        "description": f"Learned '{_wl_word}' (conf {_wl_conf:.3f})",
                        "metric": _wl_conf,
                        "epoch_id": _wl_ep,
                    })
                    _wl_wm = state_refs.get("working_mem")
                    if _wl_wm is not None:
                        try:
                            _wl_wm.attend("active_word", _wl_word,
                                          {"confidence": _wl_conf}, _wl_ep)
                        except Exception as _wl_err:
                            logger.debug("[CognitiveWorker] active_word attend "
                                         "raised: %s", _wl_err)
                        _wl_em = state_refs.get("e_mem")
                        if _wl_em is not None:
                            try:
                                _wl_sv = list((state_refs.get(
                                    "consciousness", {}) or {}).get(
                                    "latest_epoch", {}).get(
                                    "state_vector", []) or [])
                                # 65D inner felt-tensor — matches the stored insight
                                # dim (see note); 130D would match only low-sig
                                # rows and leave dream_context inert.
                                _wl_sl = 65 if len(_wl_sv) >= 65 else 0
                                if _wl_sl:
                                    _wl_rec = _wl_em.recall_by_state(
                                        _wl_sv[:_wl_sl], top_k=1)
                                    if (_wl_rec and float(_wl_rec[0].get(
                                            "significance", 0) or 0) > 0.6):
                                        _wl_wm.attend(
                                            "dream_context",
                                            f"Dream resonance with '{_wl_word}'",
                                            {"dream_id": _wl_rec[0].get("id"),
                                             "significance":
                                                 _wl_rec[0].get("significance")},
                                            _wl_ep)
                            except Exception as _wl_dc_err:
                                logger.debug("[CognitiveWorker] dream_context "
                                             "recall raised: %s", _wl_dc_err)

            elif msg_type == bus.TURN_CONTEXT:
                _tc_uid = str(payload.get("user_id", "")).strip()
                if _tc_uid and _tc_uid != "anonymous":
                    _tc_wm = state_refs.get("working_mem")
                    if _tc_wm is not None:
                        try:
                            _tc_ep = int(
                                (state_refs.get("consciousness", {}) or {}).get(
                                    "latest_epoch", {}).get("epoch_id", 0) or 0)
                            _tc_wm.attend(
                                "conversation_context", _tc_uid,
                                {"goal_class": str(payload.get("goal_class", "")),
                                 "is_maker": bool(payload.get("is_maker", False))},
                                _tc_ep)
                        except Exception as _tc_err:
                            logger.debug("[CognitiveWorker] conversation_context "
                                         "attend raised: %s", _tc_err)

            elif msg_type == bus.MEMORY_RECALL_PERTURBATION:
                _mrp_msl = state_refs.get("msl")
                _mrp_nudge = payload.get("nudge_map", {})
                if _mrp_msl is not None and hasattr(_mrp_msl, "i_depth"):
                    try:
                        _mrp_msl.i_depth.record_recall_perturbation()
                    except Exception as _mrp_id_err:
                        logger.debug("[CognitiveWorker] i_depth recall "
                                     "perturbation raised: %s", _mrp_id_err)
                _mrp_wm = state_refs.get("working_mem")
                if _mrp_wm is not None and _mrp_nudge:
                    try:
                        _mrp_cons = state_refs.get("consciousness") or {}
                        _mrp_ep = int((_mrp_cons.get(
                            "latest_epoch", {}) or {}).get("epoch_id", 0) or 0)
                        _mrp_wm.attend(
                            "memory_recall_echo",
                            f"recall_{int(time.time())}",
                            {"nudges": _mrp_nudge,
                             "memory_count": payload.get("memory_count", 0)},
                            _mrp_ep)
                    except Exception as _mrp_wm_err:
                        logger.debug("[CognitiveWorker] working_mem recall "
                                     "attend raised: %s", _mrp_wm_err)

            elif msg_type == bus.TEACHER_SIGNALS:
                _tmsl = state_refs.get("msl")
                if _tmsl is not None and getattr(_tmsl, "concept_grounder", None):
                    _tcg = _tmsl.concept_grounder
                    _tepoch = getattr(_tmsl, "_tick_count", 0)
                    for _tsig in payload.get("msl_signals", []):
                        _tc = _tsig.get("concept")
                        _tq = float(_tsig.get("quality", 0.5))
                        try:
                            if _tc == "I":
                                _tmsl.confidence._convergence_count += 1
                            elif _tc == "YOU":
                                _tcg.signal_you("teacher", _tq, _tepoch, None)
                            elif _tc == "YES":
                                _tcg.signal_yes(_tq, _tepoch, None)
                            elif _tc == "NO":
                                _tcg.signal_no(_tq, _tepoch, None)
                        except Exception as _tsig_err:
                            logger.debug("[CognitiveWorker] TEACHER msl signal "
                                         "%s raised: %s", _tc, _tsig_err)
                _tnudge = payload.get("neuromod_nudge", {})
                if _tnudge:
                    try:
                        _tnr = state_refs.get("_neuromod_reader")
                        _tlevels = _tnr() if _tnr else {}
                        _ttargets = {}
                        for _tmod, _tdelta in _tnudge.items():
                            _tcur = float(_tlevels.get(_tmod, 0.5))
                            _ttargets[_tmod] = max(0.0, min(1.0, _tcur + _tdelta))
                        if _ttargets:
                            _tpi = state_refs.get("pi_monitor")
                            _tdev = float(getattr(_tpi, "developmental_age", 1.0) or 1.0)
                            send_queue.put({
                                "type": bus.NEUROMOD_EXTERNAL_NUDGE,
                                "src": name, "dst": "neuromod_module",
                                "payload": {
                                    "nudge_map": _ttargets,
                                    "max_delta": 0.05,
                                    "developmental_age": _tdev,
                                    "source": "teacher_signals",
                                },
                                "ts": time.time(),
                            })
                    except Exception as _tnudge_err:
                        logger.debug("[CognitiveWorker] TEACHER neuromod nudge "
                                     "raised: %s", _tnudge_err)

            elif msg_type == bus.OUTER_OBSERVATION:
                _oo_msl = state_refs.get("msl")
                if _oo_msl is not None and hasattr(_oo_msl, "signal_engagement"):
                    _oo_result = payload.get("result", {}) or {}
                    _oo_enr = _oo_result.get("enrichment_data", {})
                    _oo_eng = (_oo_enr.get("engagement_details", [])
                               if isinstance(_oo_enr, dict) else [])
                    for _oo_ed in _oo_eng:
                        try:
                            _oo_regular = _oo_ed.get("user_reply_count", 0) >= 3
                            _oo_msl.signal_engagement(
                                engagement_type=_oo_ed.get("type", "like") + "_received",
                                author=_oo_ed.get("user_name", "unknown"),
                                sentiment_hint=float(_oo_ed.get("relevance", 0.5)),
                                is_regular=_oo_regular)
                        except Exception as _oo_err:
                            logger.debug("[CognitiveWorker] OUTER_OBSERVATION "
                                         "signal_engagement raised: %s", _oo_err)

            elif msg_type == bus.CGN_KNOWLEDGE_REQ:
                _ckr_payload = msg.get("payload", {}) or {}
                _ckr_corr = _ckr_payload.get("correlation_id")
                _ckr_kind = _ckr_payload.get("kind", "")
                _ckr_name = _ckr_payload.get("name", "")
                _ckr_src = msg.get("src", "meta_service")

                if not _ckr_corr or _ckr_kind not in (
                        "reasoning", "pattern_primitives", "chain_archive",
                        "meta_wisdom", "language"):
                    continue

                # Build a per-kind real response. All paths return a dict
                # that the resolver wraps into META_REASON_RESPONSE.insight.
                _ckr_output: dict
                _ckr_failure = None
                try:
                    if _ckr_kind == "reasoning":
                        _re = state_refs.get("reasoning_engine")
                        _ckr_output = _build_reasoning_response(
                            _re, _ckr_name, _ckr_payload)
                    elif _ckr_kind == "pattern_primitives":
                        _ckr_output = _build_pattern_response(
                            state_refs, _ckr_name, _ckr_payload)
                    elif _ckr_kind == "chain_archive":
                        _ca = state_refs.get("chain_archive")
                        _ckr_output = _build_chain_archive_response(
                            _ca, _ckr_name, _ckr_payload)
                    elif _ckr_kind == "meta_wisdom":
                        _me = state_refs.get("meta_engine")
                        _ckr_output = _build_meta_wisdom_response(
                            _me, _ckr_name, _ckr_payload)
                    elif _ckr_kind == "language":
                        _ckr_output = _build_language_transitional_response(
                            _ckr_name, _ckr_payload)
                    else:  # defense-in-depth — never hit due to filter above
                        _ckr_output = {}
                        _ckr_failure = "unknown_kind"
                except Exception as _ckr_err:
                    logger.warning(
                        "[CognitiveWorker] CGN_KNOWLEDGE_REQ kind=%s name=%s "
                        "handler error: %s", _ckr_kind, _ckr_name, _ckr_err)
                    _ckr_output = {"error": str(_ckr_err)}
                    _ckr_failure = "handler_error"

                # Publish response back. dst=meta_service
                # targeted self-route (meta_service lives in spirit_worker).
                _resp_payload = {
                    "correlation_id": _ckr_corr,
                    "kind": _ckr_kind,
                    "name": _ckr_name,
                    "output": _ckr_output,
                    "ts": time.time(),
                }
                if _ckr_failure:
                    _resp_payload["failure"] = _ckr_failure
                try:
                    send_queue.put_nowait({
                        "type": bus.CGN_KNOWLEDGE_RESP,
                        "dst": _ckr_src,
                        "src": name,
                        "payload": _resp_payload,
                    })
                except Exception as _sq_err:
                    logger.warning(
                        "[CognitiveWorker] CGN_KNOWLEDGE_RESP publish "
                        "failed (corr=%s): %s", _ckr_corr[:8], _sq_err)

            elif msg_type == bus.META_REASON_REQUEST:
                # reasoning_CGN_FIX.md — MetaService relocated
                # to cognitive_worker. Route incoming requests to the dispatcher.
                _ms = state_refs.get("_meta_service")
                if _ms is not None:
                    try:
                        _ms.handle_request(msg)
                    except Exception as _msr_err:
                        logger.warning(
                            "[MetaService] request handler error: %s",
                            _msr_err)
                else:
                    logger.debug(
                        "[MetaService] META_REASON_REQUEST received but "
                        "service not yet initialized")

            elif msg_type == bus.META_REASON_OUTCOME:
                _ms = state_refs.get("_meta_service")
                if _ms is not None:
                    try:
                        _ms.handle_outcome(msg)
                    except Exception as _mso_err:
                        logger.warning(
                            "[MetaService] outcome handler error: %s",
                            _mso_err)

            elif msg_type == bus.QUERY:
                _answer_query(state_refs, msg, send_queue, name)

            elif msg_type in META_INPUT_TYPES:
                # The meta-reasoning inputs the spirit_worker used to receive.
                _dispatch_meta_input(state_refs, msg)

            elif msg_type == bus.CGN_CONCEPT_GROUNDED:
                _me = state_refs.get("meta_engine")
                if _me is not None:
                    try:
                        _me.note_concept_grounded(msg.get("payload", {}) or {})
                    except Exception as _ncg_err:
                        logger.warning(
                            "note_concept_grounded error: %s", _ncg_err)

            elif msg_type == bus.CGN_KNOWLEDGE_RESP:
                _resp_p = msg.get("payload", {}) or {}
                if _resp_p.get("correlation_id"):
                    _ms = state_refs.get("_meta_service")
                    if _ms is not None:
                        try:
                            _ms.handle_response(msg)
                        except Exception as _rh_err:
                            logger.warning(
                                "[MetaService] CGN_KNOWLEDGE_RESP routing "
                                "error: %s", _rh_err)

            elif msg_type == bus.TIMECHAIN_QUERY_RESP:
                _resp_p = msg.get("payload", {}) or {}
                if _resp_p.get("correlation_id"):
                    _ms = state_refs.get("_meta_service")
                    if _ms is not None:
                        try:
                            _ms.handle_response(msg)
                        except Exception as _rh_err:
                            logger.warning(
                                "[MetaService] TIMECHAIN_QUERY_RESP routing "
                                "error: %s", _rh_err)
                else:
                    try:
                        _me = state_refs.get("meta_engine")
                        if _me is not None:
                            _tcr = _resp_p.get("results", [])
                            if _tcr or "error" not in _resp_p:
                                _me.update_subsystem_cache(timechain_results=_tcr)
                                logger.info(
                                    "[META] Subsystem cache: TimeChain "
                                    "response (%d blocks)", len(_tcr or []))
                    except Exception as _tcrerr:
                        logger.warning(
                            "[META] TIMECHAIN_QUERY_RESP cache handler "
                            "error: %s", _tcrerr)

            elif msg_type == bus.CONTRACT_LIST_RESP:
                try:
                    _me = state_refs.get("meta_engine")
                    if _me is not None:
                        _clr = (msg.get("payload", {}) or {}).get(
                            "contracts", [])
                        _me.update_subsystem_cache(contract_results=_clr)
                        logger.info(
                            "[META] Subsystem cache: Contract response "
                            "(%d active)", len(_clr or []))
                except Exception as _clrerr:
                    logger.warning(
                        "[META] CONTRACT_LIST_RESP cache handler error: %s",
                        _clrerr)

            # Unknown message type — silently drop (broker topic filter
            # should prevent these, but defense in depth).
        except Exception as _disp_err:
            logger.warning(
                "[CognitiveWorker] dispatcher %s failed: %s",
                msg_type, _disp_err)

    logger.info("[CognitiveWorker] Exiting")




def _init_cognitive_engines(config: dict, send_queue) -> dict:
    """Initialize all L3 cognitive engines and return the state_refs dict."""
    from titan_hcl.modules._cognitive_init import (
        _init_t2_state_registries, _init_observable_engine,
        _init_neural_nervous_system, _init_coordinator,
    )

    inner_state = spirit_state = observable_engine = None
    neural_nervous_system = coordinator = None
    pi_monitor = reasoning_engine = meta_engine = None

    working_mem = None
    intuition_convergence = None
    wallet_observer = None
    meta_recruitment = None
    timeseries_store = None
    outer_reader = None
    meta_service = None
    b1_reporter = None
    episodic_mem = None
    interpreter = None
    mini_registry = None
    med_watchdog = None

    try:
        inner_state, spirit_state = _init_t2_state_registries()
    except Exception as _err:
        logger.warning("[CognitiveWorker] T2 state registries init failed: %s", _err)

    try:
        observable_engine = _init_observable_engine()
    except Exception as _err:
        logger.warning("[CognitiveWorker] ObservableEngine init failed: %s", _err)

    try:
        neural_nervous_system = _init_neural_nervous_system(config)
    except Exception as _err:
        logger.warning("[CognitiveWorker] NeuralNervousSystem init failed: %s", _err)

    try:
        coordinator = _init_coordinator(
            inner_state, spirit_state, observable_engine,
            neural_nervous_system=neural_nervous_system, config=config)
    except Exception as _err:
        logger.warning("[CognitiveWorker] InnerTrinityCoordinator init failed: %s", _err)

    if coordinator is not None:
        _ms = meta_service
        _mr = meta_recruitment
        if _ms is not None:
            coordinator._meta_service = _ms
        if _mr is not None:
            coordinator._meta_recruitment = _mr
        logger.info(
            "[CognitiveWorker] Coordinator wired to MetaService=%s + "
            "MetaRecruitment=%s (Session 3 /v4/meta-service path)",
            "OK" if _ms is not None else "None",
            "OK" if _mr is not None else "None")

    if coordinator is not None:
        try:
            from titan_hcl.logic.neuromodulator import NeuromodulatorSystem
            _nm_data_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.abspath(__file__)))),
                "data", "neuromodulator")
            _coord_nm_sys = NeuromodulatorSystem(data_dir=_nm_data_dir)
            coordinator.set_dream_subsystems(neuromod_system=_coord_nm_sys)
            coordinator.neuromodulator_system = _coord_nm_sys
            logger.info(
                "[CognitiveWorker] NeuromodulatorSystem wired to coordinator "
                "(_neuromod_system + .neuromodulator_system alias)")
        except Exception as _nm_err:
            logger.warning(
                "[CognitiveWorker] NeuromodulatorSystem wire failed: %s — "
                "/v4/neuromodulators will return empty payload on T3", _nm_err)

    try:
        from titan_hcl.logic.pi_heartbeat import PiHeartbeatMonitor
        pi_monitor = PiHeartbeatMonitor(
            min_cluster_size=3, min_gap_size=2,
            state_path="./data/pi_heartbeat_state.json")
    except Exception as _err:
        logger.warning("[CognitiveWorker] PiHeartbeatMonitor init failed: %s", _err)

    try:
        from titan_hcl.logic.reasoning import ReasoningEngine
        _reasoning_cfg = _load_toml_section("reasoning")
        if _reasoning_cfg.get("enabled", True):
            _rewards = _load_toml_section("reasoning_rewards")
            if _rewards:
                _reasoning_cfg = dict(_reasoning_cfg)
                _reasoning_cfg["reasoning_rewards"] = dict(_rewards)
            reasoning_engine = ReasoningEngine(config=_reasoning_cfg)
            if coordinator is not None:
                coordinator._reasoning_engine = reasoning_engine
    except Exception as _err:
        logger.warning("[CognitiveWorker] ReasoningEngine init failed: %s", _err)

    try:
        from titan_hcl.logic.working_memory import WorkingMemory
        working_mem = WorkingMemory(capacity=7, decay_epochs=5)
        logger.info(
            "[CognitiveWorker] WorkingMemory booted (capacity=7, decay=5)")
    except Exception as _wm_err:
        logger.warning(
            "[CognitiveWorker] WorkingMemory init failed: %s", _wm_err)


    # ── EpisodicMemory ──
    try:
        from titan_hcl.logic.episodic_memory import EpisodicMemory
        episodic_mem = EpisodicMemory(db_path="./data/episodic_memory.db")
        logger.info("[CognitiveWorker] EpisodicMemory booted")
    except Exception as _em_err:
        logger.warning(
            "[CognitiveWorker] EpisodicMemory init failed: %s", _em_err)

    # ── IntuitionConvergenceDetector (M11-M13) ──
    try:
        from titan_hcl.logic.intuition_convergence import (
            IntuitionConvergenceDetector)
        _ic_cfg = _load_toml_section("intuition_convergence")
        intuition_convergence = IntuitionConvergenceDetector(config=_ic_cfg)
        # Restore persisted state if present.
        _ic_state_path = "./data/intuition_convergence_state.json"
        if os.path.exists(_ic_state_path):
            import json as _ic_json
            try:
                with open(_ic_state_path) as _ic_f:
                    intuition_convergence.from_dict(_ic_json.load(_ic_f))
            except Exception as _ic_load_err:
                logger.warning(
                    "[CognitiveWorker] IntuitionConvergence state restore "
                    "failed: %s", _ic_load_err)
        logger.info(
            "[CognitiveWorker] IntuitionConvergence booted "
            "(events=%d, weight=%.3f)",
            intuition_convergence._total_convergence_events,
            intuition_convergence._learned_weight)
    except Exception as _ic_err:
        logger.warning(
            "[CognitiveWorker] IntuitionConvergence init failed: %s",
            _ic_err)

    # ── WalletObserver (DI:/I:/Donation detection) ──
    try:
        from titan_hcl.logic.wallet_observer import WalletObserver
        _net_cfg = get_params("network") or {}
        _titan_pubkey = _net_cfg.get("titan_pubkey", "")
        _maker_pubkey = _net_cfg.get("maker_pubkey", "")
        _rpc_url = _net_cfg.get(
            "premium_rpc_url",
            _net_cfg.get("rpc_url", "https://api.mainnet-beta.solana.com"))
        if _titan_pubkey and _maker_pubkey:
            wallet_observer = WalletObserver(
                titan_pubkey=_titan_pubkey,
                maker_pubkey=_maker_pubkey,
                rpc_url=_rpc_url,
                poll_interval=30.0,
            )
            logger.info(
                "[CognitiveWorker] WalletObserver booted — "
                "listening for DI:/I:/Donations")
        else:
            logger.info(
                "[CognitiveWorker] WalletObserver skipped — "
                "no titan/maker pubkey configured")
    except Exception as _wo_err:
        logger.warning(
            "[CognitiveWorker] WalletObserver init failed: %s", _wo_err)

    # ── MetaRecruitment (catalog health for meta-reasoning) ──
    try:
        from titan_hcl.logic.meta_recruitment import MetaRecruitment
        meta_recruitment = MetaRecruitment()
        logger.info("[CognitiveWorker] MetaRecruitment booted")
    except Exception as _mr_err:
        logger.warning(
            "[CognitiveWorker] MetaRecruitment init failed: %s", _mr_err)

    # ── TimeseriesStore (telemetry sink) ──
    try:
        from titan_hcl.logic.timeseries import TimeseriesStore
        timeseries_store = TimeseriesStore("./data/timeseries.db")
        logger.info("[CognitiveWorker] TimeseriesStore booted")
    except Exception as _ts_err:
        logger.warning(
            "[CognitiveWorker] TimeseriesStore init failed: %s", _ts_err)

    # ── MiniReasonerRegistry (distributed mini-reasoners) ──
    try:
        from titan_hcl.logic.mini_experience import MiniReasonerRegistry
        mini_registry = MiniReasonerRegistry(save_dir="./data/mini_reasoning")
        try:
            mini_registry.load_all()
        except Exception as _mri_load_err:
            logger.debug(
                "[CognitiveWorker] MiniReasonerRegistry load_all warned: %s",
                _mri_load_err)
        logger.info(
            "[CognitiveWorker] MiniReasonerRegistry booted — %d reasoners",
            len(mini_registry.all()))
        if coordinator is not None:
            coordinator._mini_registry = mini_registry
    except Exception as _mri_err:
        logger.warning(
            "[CognitiveWorker] MiniReasonerRegistry init failed: %s",
            _mri_err)

    # ── ReasoningInterpreter (concept-domain interpretation) ──
    try:
        from titan_hcl.logic.reasoning_interpreter import (
            ReasoningInterpreter)
        _interp_cfg = _load_toml_section("reasoning_interpreter")
        interpreter = ReasoningInterpreter(config=_interp_cfg)
        logger.info(
            "[CognitiveWorker] ReasoningInterpreter booted — %d domains",
            len(interpreter.registry.all()))
    except Exception as _ri_err:
        logger.warning(
            "[CognitiveWorker] ReasoningInterpreter init failed: %s",
            _ri_err)

    med_watchdog = None

    chain_archive = None
    meta_wisdom = None
    meta_autoencoder = None
    try:
        from titan_hcl.logic.chain_archive import ChainArchive
        from titan_hcl.logic.meta_wisdom import MetaWisdomStore
        from titan_hcl.logic.meta_autoencoder import MetaAutoencoder
        chain_archive = ChainArchive()
        meta_wisdom = MetaWisdomStore()
        _ae_dir = (reasoning_engine.save_dir
                   if reasoning_engine is not None else "./data/reasoning")
        meta_autoencoder = MetaAutoencoder(save_dir=_ae_dir)
        logger.info(
            "[CognitiveWorker] Meta-reasoning foundation: archive=OK, "
            "wisdom=OK, autoencoder=%s",
            "trained" if meta_autoencoder.is_trained else "untrained")
        if coordinator is not None:
            coordinator._chain_archive = chain_archive
            coordinator._meta_wisdom = meta_wisdom
            coordinator._meta_autoencoder = meta_autoencoder
    except Exception as _mrf_err:
        logger.warning(
            "[CognitiveWorker] Meta-reasoning foundation init failed: %s",
            _mrf_err)

    meta_engine = None
    try:
        from titan_hcl.logic.meta_reasoning import MetaReasoningEngine
        _meta_cfg = _load_toml_section("meta_reasoning")
        if _meta_cfg.get("enabled", True):
            from titan_hcl.core.state_registry import (
                resolve_titan_id as _resolve_tid_meta)
            _mr_titan_id = (
                (get_params("info_banner") or {}).get("titan_id")
                or _resolve_tid_meta())
            _meta_cfg = {
                **_meta_cfg,
                "titan_id": _mr_titan_id,
                "dna": _merge_per_titan_dna("meta_reasoning_dna", _mr_titan_id),
                "contracts_dna": _merge_per_titan_dna(
                    "cognitive_contracts_dna", _mr_titan_id),
            }
            logger.info(
                "[CognitiveWorker] meta_reasoning DNA enriched: titan_id=%s dna_keys=%d contracts_dna_keys=%d "
                "compound_blend_alpha=%s",
                _mr_titan_id, len(_meta_cfg["dna"]),
                len(_meta_cfg["contracts_dna"]),
                _meta_cfg["dna"].get("compound_legacy_blend_alpha", "default"))
            meta_engine = MetaReasoningEngine(
                config=_meta_cfg, send_queue=send_queue)
            if coordinator is not None:
                coordinator._meta_engine = meta_engine
            try:
                from titan_hcl.api.shm_reader_bank import ShmReaderBank
                meta_engine._inner_self_insight_reader = ShmReaderBank()
                logger.info(
                    "[CognitiveWorker] meta_engine._inner_self_insight_reader attached — / closes F-8")
            except Exception as _shm_err:
                logger.warning(
                    "[CognitiveWorker] inner_self_insight SHM reader attach "
                    "failed: %s — META INTROSPECT falls back to cold_start "
                    "placeholder until reattach", _shm_err)
    except Exception as _err:
        logger.warning("[CognitiveWorker] MetaReasoningEngine init failed: %s", _err)

    expression_manager = None  # retained as None for state_refs symmetry

    life_force_engine = None  # retained as None for state_refs symmetry
    life_force_shm_reader = None
    life_force_inputs_publisher = None
    try:
        from titan_hcl.proxies.life_force_proxy import LifeForceShmReader
        life_force_shm_reader = LifeForceShmReader()
        logger.info(
            "[CognitiveWorker] LifeForceShmReader attached (reads life_force_state.bin for chi_total/drain at 5 hot-path "
            "sites)")
    except Exception as _err:
        logger.warning(
            "[CognitiveWorker] LifeForceShmReader init failed: %s — "
            "chi readers fall back to cold defaults", _err)
    try:
        from titan_hcl.core.state_registry import resolve_titan_id as _resolve_tid_lf
        from titan_hcl.logic.life_force_inputs_publisher import (
            LifeForceInputsPublisher,
        )
        _lf_tid = (
            (get_params("info_banner") or {}).get("titan_id")
            or _resolve_tid_lf()
        )
        life_force_inputs_publisher = LifeForceInputsPublisher(titan_id=_lf_tid)
        logger.info(
            "[CognitiveWorker] LifeForceInputsPublisher attached")
    except Exception as _err:
        logger.warning(
            "[CognitiveWorker] LifeForceInputsPublisher init failed: %s — "
            "life_force_worker will not receive cross-process inputs",
            _err)

    _reasoning_state_publisher = None
    _meta_reasoning_state_publisher = None
    _msl_state_publisher = None
    _experience_stats_publisher = None
    _consciousness_age_publisher = None
    try:
        from titan_hcl.core.state_registry import resolve_titan_id as _resolve_tid_a4
        _a4_tid = (
            (get_params("info_banner") or {}).get("titan_id")
            or _resolve_tid_a4()
        )
        from titan_hcl.logic.reasoning_state_publisher import (
            ReasoningStatePublisher,
        )
        from titan_hcl.logic.meta_reasoning_state_publisher import (
            MetaReasoningStatePublisher,
        )
        from titan_hcl.logic.msl_state_publisher import (
            MSLStatePublisher,
        )
        from titan_hcl.logic.consciousness_age_publisher import (
            ConsciousnessAgePublisher,
        )
        from titan_hcl.logic.experience_stats_publisher import (
            ExperienceStatsPublisher,
        )
        _reasoning_state_publisher = ReasoningStatePublisher(
            titan_id=_a4_tid)
        _meta_reasoning_state_publisher = MetaReasoningStatePublisher(
            titan_id=_a4_tid)
        _msl_state_publisher = MSLStatePublisher(titan_id=_a4_tid)
        _experience_stats_publisher = ExperienceStatsPublisher(
            titan_id=_a4_tid)
        _consciousness_age_publisher = ConsciousnessAgePublisher(
            titan_id=_a4_tid)
        logger.info(
            "[CognitiveWorker] publishers attached: reasoning_state / meta_reasoning_state / msl_state / consciousness_age "
            "/ experience_stats (D--PHASE15)")
    except Exception as _err:
        logger.warning(
            "[CognitiveWorker] publishers init failed: %s — api_subprocess will read cold-boot stubs from those slots",
            _err)

    msl = None
    try:
        from titan_hcl.logic.msl import MultisensorySynthesisLayer
        _msl_cfg = {}
        try:
            import tomllib as _msl_tl
            _msl_tp = os.path.join(
                os.path.dirname(__file__), "..", "titan_params.toml")
            if os.path.exists(_msl_tp):
                with open(_msl_tp, "rb") as _msl_f:
                    _msl_cfg = _msl_tl.load(_msl_f).get("msl", {})
        except Exception as _msl_cfg_err:
            logger.debug(
                "[CognitiveWorker] MSL config load failed: %s", _msl_cfg_err)
        if _msl_cfg.get("enabled", True):
            msl = MultisensorySynthesisLayer(config=_msl_cfg)
            try:
                msl.load_all()
            except Exception as _msl_load_err:
                logger.debug(
                    "[CognitiveWorker] MSL.load_all warned: %s", _msl_load_err)
            if coordinator is not None:
                coordinator._msl = msl
            logger.info(
                "[CognitiveWorker] MSL booted: input=%dD, output=%dD, "
                "buffer=%d frames, updates=%d, I-confidence=%.3f, "
                "convergences=%d",
                msl.policy.input_dim, msl.policy.output_dim,
                msl.buffer.max_frames, msl.policy.total_updates,
                msl.get_i_confidence(),
                msl.confidence._convergence_count)
    except Exception as _msl_err:
        logger.warning("[CognitiveWorker] MSL init failed: %s", _msl_err)

    e_mem = None
    exp_orchestrator = None
    try:
        from titan_hcl.logic.experiential_memory import ExperientialMemory
        from titan_hcl.logic.experience_orchestrator import (
            ExperienceOrchestrator)
        from titan_hcl.logic.experience_plugins import (
            ArcPuzzlePlugin, LanguageLearningPlugin,
            CreativeExpressionPlugin, CommunicationPlugin,
            KnowledgePlugin, SelfModelPlugin, MetaReasoningPlugin)
        _dev_age_fn = (lambda: pi_monitor.developmental_age) if pi_monitor else (
            lambda: 0)
        e_mem = ExperientialMemory(
            db_path="./data/experiential_memory.db",
            developmental_age_fn=_dev_age_fn,
        )
        exp_orchestrator = ExperienceOrchestrator(
            e_mem=e_mem, cognee_memory=None,
            db_path="./data/experience_orchestrator.db")
        exp_orchestrator.register_plugin(ArcPuzzlePlugin())
        exp_orchestrator.register_plugin(LanguageLearningPlugin())
        exp_orchestrator.register_plugin(CreativeExpressionPlugin())
        exp_orchestrator.register_plugin(CommunicationPlugin())
        exp_orchestrator.register_plugin(KnowledgePlugin())
        exp_orchestrator.register_plugin(SelfModelPlugin())
        exp_orchestrator.register_plugin(MetaReasoningPlugin())
        logger.info(
            "[CognitiveWorker] Experience Orchestrator booted: %s",
            list(exp_orchestrator._plugins.keys()))
        if coordinator is not None:
            coordinator.set_dream_subsystems(
                exp_orchestrator=exp_orchestrator, e_mem=e_mem)
            logger.info(
                "[CognitiveWorker] ExperienceOrchestrator + e_mem wired into "
                "coordinator dream side-effects (distill_cycle now active on "
                "_on_dream_begin)")
        # chunk 15.1 — boot-seed experience_stats.bin so the api
        # reads live aggregates immediately (not a cold-boot stub) before the
        # first record_outcome.: one-time slot publish at boot.
        if _experience_stats_publisher is not None:
            _experience_stats_publisher.publish(exp_orchestrator)
    except Exception as _exp_err:
        logger.warning(
            "[CognitiveWorker] Experience Orchestrator init failed: %s",
            _exp_err)

    _social_pressure_meter = None
    try:
        from titan_hcl.logic.social_pressure import SocialPressureMeter
        _sp_cfg = get_params("social_presence") or {}
        _social_pressure_meter = SocialPressureMeter(_sp_cfg)
        logger.info(
            "[CognitiveWorker] SocialPressureMeter booted (cfg keys=%s)",
            sorted(_sp_cfg.keys()))
    except Exception as _sp_err:
        logger.warning(
            "[CognitiveWorker] SocialPressureMeter init failed: %s", _sp_err)

    neuromod_reward_observer = None
    try:
        from titan_hcl.logic.neuromod_reward_observer import (
            NeuromodRewardObserver)
        _nro_cfg = (config or {}).get(
            "neuromod_reward_observer", {}) or {}
        if _nro_cfg.get("enabled", True) and neural_nervous_system is not None:
            _nro_levels_provider = _make_neuromod_reader()
            neuromod_reward_observer = NeuromodRewardObserver(
                neural_nervous_system=neural_nervous_system,
                levels_provider=_nro_levels_provider,
                tick_interval=int(_nro_cfg.get("tick_interval", 10)),
                ema_alpha=float(_nro_cfg.get("ema_alpha", 0.05)),
                enabled=True,
            )
            logger.info(
                "[CognitiveWorker] NeuromodRewardObserver online "
                "(levels_provider=%s, tick_interval=%d)",
                "shm" if _nro_levels_provider else "none",
                neuromod_reward_observer.tick_interval)
            # Side-channel back-pointer for legacy code that reaches for
            # nns._neuromod_reward_observer (matches spirit_worker:1229).
            neural_nervous_system._neuromod_reward_observer = neuromod_reward_observer
    except Exception as _nro_err:
        logger.warning(
            "[CognitiveWorker] NeuromodRewardObserver init failed: %s",
            _nro_err)

    return {
        "coordinator": coordinator,
        "neural_nervous_system": neural_nervous_system,
        "pi_monitor": pi_monitor,
        "reasoning_engine": reasoning_engine,
        "meta_engine": meta_engine,
        "observable_engine": observable_engine,
        # expression_manager — kept as None for symmetry; real owner is
        # expression_worker. Reads via /v4/expression
        # composites route now go to expression_state.bin SHM slot.
        "expression_manager": expression_manager,
        "inner_state": inner_state,
        "spirit_state": spirit_state,
        "life_force_engine": life_force_engine,
        "_life_force_shm_reader": life_force_shm_reader,
        "_life_force_inputs_publisher": life_force_inputs_publisher,
        "_reasoning_state_publisher": _reasoning_state_publisher,
        "_meta_reasoning_state_publisher":
            _meta_reasoning_state_publisher,
        "_msl_state_publisher": _msl_state_publisher,
        # consciousness_age.bin publisher (lifetime
        # self-observation tick counter for post_dispatch footer "main age").
        "_consciousness_age_publisher": _consciousness_age_publisher,
        "_experience_stats_publisher": _experience_stats_publisher,
        "msl": msl,
        "neuromod_reward_observer": neuromod_reward_observer,
        # Block D — Tier 1 SPEAK migration deps:
        "e_mem": e_mem,
        "exp_orchestrator": exp_orchestrator,
        "social_pressure_meter": _social_pressure_meter,
        # Meta-reasoning foundation (M1-M3) — required by meta_engine.tick:
        "chain_archive": chain_archive,
        "meta_wisdom": meta_wisdom,
        "meta_autoencoder": meta_autoencoder,
        "working_mem": working_mem,
        "episodic_mem": episodic_mem,
        "intuition_convergence": intuition_convergence,
        "wallet_observer": wallet_observer,
        "meta_recruitment": meta_recruitment,
        "timeseries_store": timeseries_store,
        "mini_registry": mini_registry,
        "interpreter": interpreter,
        "med_watchdog": med_watchdog,
    }


# === MODULE-IFIC: bus event dispatchers (PLAN driver table) ===
# Each dispatcher reads from msg payload + writes to state_refs.
# Failures per-dispatcher are caught at the call site (see main loop).


def _decode_payload(payload):
    """Normalize msg payload to a dict."""
    if payload is None:
        return {}
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, (bytes, bytearray, memoryview)):
        try:
            import msgpack
            decoded = msgpack.unpackb(payload, raw=False)
            return decoded if isinstance(decoded, dict) else {"_raw": decoded}
        except Exception as _err:
            logger.debug("[CognitiveWorker] payload msgpack decode failed: %s", _err)
            return {}
    return {}


def _dispatch_dream_consolidate(state_refs: dict, payload: dict) -> None:
    """Trigger DreamingEngine consolidation per CGN signal."""
    coordinator = state_refs.get("coordinator")
    if coordinator is None:
        return
    dreaming = getattr(coordinator, "dreaming", None) or getattr(
        coordinator, "dreaming_engine", None)
    if dreaming is None:
        return
    consolidate = getattr(dreaming, "consolidate_pending", None)
    if callable(consolidate):
        consolidate(payload)


def _run_dream_bridge(state_refs: dict, neuromod_reader, send_queue, name: str) -> None:
    """Bridge A ( Phase 10G restore) — harvest crystallized inner events on the dreaming→waking falling edge and
    inject them into the outer memory graph, felt-tagged for Bridge B recall perturbation.
    """
    from titan_hcl.logic.dream_bridge import harvest_dream_memories

    coordinator = state_refs.get("coordinator")
    dreaming = getattr(coordinator, "dreaming", None) if coordinator else None
    dream_cycle = int(getattr(dreaming, "_cycle_count", 0) or 0)
    chain_archive = state_refs.get("chain_archive")
    meta_wisdom = state_refs.get("meta_wisdom")
    cgn_db_path = os.path.join("data", "inner_memory.db")

    # Felt-state snapshot (neuromods + emotion) stored as neuromod_context so
    # Bridge B can re-experience the somatic state at injection time.
    levels = {}
    try:
        levels = (neuromod_reader() or {}) if neuromod_reader else {}
    except Exception:
        levels = {}
    emotion = "neutral"
    emotion_conf = 0.0
    try:
        _inner = getattr(coordinator, "inner", None) if coordinator else None
        emotion = str(getattr(_inner, "_current_emotion", emotion) or emotion)
        emotion_conf = float(getattr(_inner, "_emotion_confidence", 0.0) or 0.0)
    except Exception:
        pass
    felt = {k: round(float(v), 4) for k, v in levels.items()
            if isinstance(v, (int, float))}
    felt["emotion"] = emotion
    felt["emotion_confidence"] = round(emotion_conf, 4)
    felt["dream_cycle"] = dream_cycle
    felt["ts"] = time.time()

    memories, chain_ids = harvest_dream_memories(
        chain_archive, meta_wisdom, felt, cgn_db_path, dream_cycle)

    for mem in memories:
        _send_msg(send_queue, bus.MEMORY_ADD, name, "memory", {
            "text": mem["text"],
            "source": mem.get("source", "dream_consolidation"),
            "weight": float(mem.get("weight", 2.0)),
            "neuromod_context": mem.get("neuromod_context"),
        })

    # Mark the harvested reasoning chains consolidated so they aren't re-injected.
    if chain_ids and chain_archive is not None:
        try:
            chain_archive.mark_consolidated(chain_ids)
        except Exception as _mc_err:
            logger.debug("[DreamBridge] mark_consolidated failed: %s", _mc_err)

    # Feed the msl dream-bridge metric (consumed by the dashboard bridge count).
    _msl = state_refs.get("msl")
    if _msl is not None and hasattr(_msl, "record_dream_bridge"):
        try:
            _msl.record_dream_bridge(len(memories))
        except Exception as _msl_err:
            logger.debug("[DreamBridge] msl.record_dream_bridge failed: %s", _msl_err)

    if memories:
        logger.info(
            "[DreamBridge] dream-end harvest: injected %d memories "
            "(cycle=%d, chains_marked=%d)",
            len(memories), dream_cycle, len(chain_ids))

    try:
        _now = time.time()
        if _now - float(state_refs.get("_last_observatory_prune", 0.0)) >= 86400:
            from titan_hcl.utils.observatory_db import get_observatory_db
            _odb = get_observatory_db()
            # SAFETY: only prune when a writer is present → the writer-routed
            if getattr(_odb, "_writer", None) is not None:
                _odb.prune_old_data(max_days=45)
                state_refs["_last_observatory_prune"] = _now
            else:
                logger.debug("[DreamBridge] observatory prune skipped — no writer "
                             "(would hit the VACUUM direct path)")
    except Exception as _prune_err:
        logger.debug("[DreamBridge] observatory prune skipped: %s", _prune_err)

    try:
        _now_im = time.time()
        if _now_im - float(state_refs.get("_last_inner_memory_prune", 0.0)) >= 1800:
            from titan_hcl.logic.inner_memory import InnerMemoryStore
            InnerMemoryStore().prune_program_fires(keep_rows=50_000)
            state_refs["_last_inner_memory_prune"] = _now_im
    except Exception as _imp_err:
        logger.debug("[DreamBridge] inner-memory prune skipped: %s", _imp_err)

    try:
        _now_c = time.time()
        if _now_c - float(state_refs.get("_last_consciousness_prune", 0.0)) >= 1800:
            from titan_hcl.logic.consciousness import ConsciousnessDB
            _cdb = ConsciousnessDB("./data/consciousness.db")
            _cdb.prune_epochs(keep_rows=50_000)
            _cdb.prune_journey_gifts(keep_rows=50_000)
            state_refs["_last_consciousness_prune"] = _now_c
    except Exception as _cp_err:
        logger.debug("[DreamBridge] consciousness prune skipped: %s", _cp_err)


def _dispatch_experience_record(state_refs: dict, payload: dict) -> None:
    """EXPERIENCE_RECORD consumer — Record stage of the ExperienceOrchestrator Record→Distill→Bias loop (
    enrichment.md). Per-worker producers emit the semantic content they own (domain / action / outcome / context);
    cognitive_worker — sole owner of the ExperienceOrchestrator + experience_orchestrator.db — ENRICHES here with
    the in-proc consciousness inner-state + hormonal snapshot + the domain plugin's perception key, then persists
    via record_outcome().
    """
    exp_orchestrator = state_refs.get("exp_orchestrator")
    if exp_orchestrator is None:
        return
    try:
        domain = str(payload.get("domain", "")).strip()
        if not domain:
            return
        action_taken = str(payload.get("action_taken", ""))[:200]
        outcome_score = float(payload.get("outcome_score", 0.0))
        context = payload.get("context") or {}
        if not isinstance(context, dict):
            context = {}
        epoch_id = int(payload.get("epoch_id", 0) or 0)

        # Inner-state enrichment: prefer the full consciousness state vector;
        # fall back to the cached inner trinity (5+15+45=65D felt tensor) which
        # the bus dispatch keeps fresh via BODY/MIND/SPIRIT_STATE handlers.
        consciousness = state_refs.get("consciousness")
        _sv = []
        if consciousness:
            _sv = (consciousness.get("latest_epoch", {}) or {}).get(
                "state_vector", []) or []
            if hasattr(_sv, "to_list"):
                _sv = _sv.to_list()
        _sv = list(_sv) if _sv else []
        _ib = list(state_refs.get("_inner_body_state") or [])[:5]
        _im = list(state_refs.get("_inner_mind_state") or [])[:15]
        _isp = list(state_refs.get("_inner_spirit_state") or [])[:45]
        if not _sv:
            _sv = _ib + _im + _isp  # 65D felt-tensor fallback

        # Hormonal snapshot from in-proc NS (cognitive_worker hosts the NS).
        nns = state_refs.get("neural_nervous_system")
        hormonal_snapshot = {}
        if nns is not None and getattr(nns, "_hormonal_enabled", False):
            try:
                hormonal_snapshot = {h: round(v.level, 3)
                                     for h, v in nns._hormonal._hormones.items()}
            except Exception:
                hormonal_snapshot = {}

        # Perception key via the domain plugin (graceful raw-slice fallback).
        plugin = exp_orchestrator._plugins.get(domain)
        if plugin is not None:
            perception_features = plugin.extract_perception_key({
                "inner_state": _sv,
                "felt_tensor": _sv[:65],
                "inner_body": _ib or _sv[:5],
                "inner_mind": _im or (_sv[5:20] if len(_sv) >= 20 else []),
                "inner_spirit": _isp or (_sv[20:65] if len(_sv) >= 65 else []),
                "intent_hormones": hormonal_snapshot,
                "hormonal_snapshot": hormonal_snapshot,
                "spatial_features": _sv[65:95] if len(_sv) > 65 else [],
            })
        else:
            perception_features = _sv[:10] if _sv else [0.5] * 10

        # is_dreaming gates pending_distillation (records during dreams tag
        # pending=0 → consolidated in the next dream cycle).
        is_dreaming = False
        coordinator = state_refs.get("coordinator")
        if coordinator is not None and getattr(
                coordinator, "dreaming", None) is not None:
            is_dreaming = bool(getattr(
                coordinator.dreaming, "is_dreaming", False))

        exp_orchestrator.record_outcome(
            domain=domain,
            perception_features=perception_features,
            inner_state_132d=_sv[:130],
            hormonal_snapshot=hormonal_snapshot,
            action_taken=action_taken,
            outcome_score=outcome_score,
            context=context,
            epoch_id=epoch_id,
            is_dreaming=is_dreaming,
        )
        _exp_stats_pub = state_refs.get("_experience_stats_publisher")
        if _exp_stats_pub is not None:
            _exp_stats_pub.publish(exp_orchestrator)

        if (state_refs.get("episodic_mem") is not None
                and context.get("helper") and outcome_score > 0.7):
            _dispatch_episode_record(state_refs, {
                "event_type": "action_completed",
                "description": f"{context.get('helper')} scored {outcome_score:.3f}",
                "metric": float(outcome_score),
                "epoch_id": epoch_id,
            })
    except Exception as _exp_err:
        logger.debug(
            "[CognitiveWorker] EXPERIENCE_RECORD record raised: %s", _exp_err)


def _dispatch_episode_record(state_refs: dict, payload: dict) -> None:
    """EPISODE_RECORD consumer — Record stage of the ACT-R Episodic faculty. The durable twin of
    _dispatch_experience_record: producers (the real recovered-source triggers — pi_cluster / hormonal_spike /
    action_completed / kin_exchange / word_learned) supply {event_type, description, metric, epoch_id}; this owner
    — sole writer of episodic_memory.db — enriches with the in-proc consciousness felt-state (full state_vector,
    65D inner-trinity fallback) + the hormonal snapshot (verbatim from _dispatch_experience_record), computes
    EMERGENT significance = the affective-loop SURPRISE of `metric` folded into its OWN per-event EMA
    (episodic_significance_ state.json, beside the DB — single-writer; surprise-only, NO net), then persists via
    record_episode (which gates at SIGNIFICANCE_THRESHOLD).
    """
    episodic_mem = state_refs.get("episodic_mem")
    if episodic_mem is None:
        return
    try:
        event_type = str(payload.get("event_type", "")).strip()
        if not event_type:
            return
        description = str(payload.get("description", ""))[:500]
        metric = payload.get("metric", None)
        epoch_id = int(payload.get("epoch_id", 0) or 0)
        # Phase-2 additive passthrough fields (None/"" for Phase-1 callers).
        _passthrough_sig = payload.get("significance", None)
        _felt_impact = payload.get("felt_impact", None)
        _person_id = str(payload.get("person_id", "") or "")

        if _passthrough_sig is not None:
            significance = float(_passthrough_sig)
        else:
            if metric is None:
                return
            _sig_dir = os.path.dirname(
                getattr(episodic_mem, "_db_path", "./data/episodic_memory.db")) or "."
            _sig_path = os.path.join(_sig_dir, "episodic_significance_state.json")
            from titan_hcl.logic.episodic_memory import (
                compute_significance as _episodic_significance)
            significance = _episodic_significance(
                event_type, float(metric), _sig_path)
            if significance is None:
                return

        # Felt-state enrichment — verbatim from _dispatch_experience_record: prefer
        # the full consciousness state_vector, fall back to the cached 65D inner
        # trinity kept fresh by the BODY/MIND/SPIRIT_STATE handlers.
        consciousness = state_refs.get("consciousness")
        _sv = []
        if consciousness:
            _sv = (consciousness.get("latest_epoch", {}) or {}).get(
                "state_vector", []) or []
            if hasattr(_sv, "to_list"):
                _sv = _sv.to_list()
        _sv = list(_sv) if _sv else []
        if not _sv:
            _ib = list(state_refs.get("_inner_body_state") or [])[:5]
            _im = list(state_refs.get("_inner_mind_state") or [])[:15]
            _isp = list(state_refs.get("_inner_spirit_state") or [])[:45]
            _sv = _ib + _im + _isp  # 65D felt-tensor fallback

        nns = state_refs.get("neural_nervous_system")
        hormonal_snapshot = {}
        if nns is not None and getattr(nns, "_hormonal_enabled", False):
            try:
                hormonal_snapshot = {h: round(v.level, 3)
                                     for h, v in nns._hormonal._hormones.items()}
            except Exception:
                hormonal_snapshot = {}

        episodic_mem.record_episode(
            event_type=event_type,
            description=description,
            felt_state=_sv,
            hormonal_snapshot=hormonal_snapshot,
            epoch_id=epoch_id,
            significance=float(significance),
            felt_impact=(float(_felt_impact)
                         if _felt_impact is not None else None),
            person_id=_person_id,
        )
    except Exception as _ep_err:
        logger.debug(
            "[CognitiveWorker] EPISODE_RECORD record raised: %s", _ep_err)


META_INPUT_TYPES = frozenset({
    bus.META_CGN_SIGNAL, bus.META_TEACHER_FEEDBACK, bus.META_TEACHER_GROUNDING, bus.META_LANGUAGE_REWARD,
    bus.META_EVENT_REWARD, bus.META_PERSONA_REWARD, bus.CGN_STATE_SNAPSHOT,
})


def _dispatch_meta_input(state_refs: dict, msg: dict) -> None:
    """Apply one targeted meta-reasoning input to the engine it is for."""
    msg_type = msg.get("type")
    payload = msg.get("payload", {}) or {}
    meta_engine = state_refs.get("meta_engine")
    try:
        if msg_type == bus.CGN_STATE_SNAPSHOT:
            coordinator = state_refs.get("coordinator")
            if coordinator is not None and isinstance(payload, dict):
                coordinator.update_cgn_snapshot(payload)
            return
        if meta_engine is None:
            logger.debug("[MetaInput] %s received before the meta engine exists — dropped", msg_type)
            return
        meta_cgn = getattr(meta_engine, "_meta_cgn", None)

        if msg_type == bus.META_CGN_SIGNAL:
            event_type = str(payload.get("event_type", ""))
            if meta_cgn is not None and event_type:
                meta_cgn.handle_cross_consumer_signal(
                    consumer=str(payload.get("consumer", msg.get("src", "unknown"))),
                    event_type=event_type,
                    intensity=float(payload.get("intensity", 1.0)),
                    domain=payload.get("domain"),
                    narrative_context=payload.get("narrative_context"),
                )

        elif msg_type == bus.META_TEACHER_GROUNDING:
            if meta_cgn is not None:
                meta_cgn.handle_teacher_grounding(payload)

        elif msg_type == bus.META_TEACHER_FEEDBACK:
            chain_iql = getattr(meta_engine, "_chain_iql", None)
            chain_id = int(payload.get("chain_id", -1))
            alpha = float(payload.get("reward_bonus", 0.0))
            if payload.get("llm_ok", False) and chain_iql is not None and chain_id >= 0 and alpha > 0.0:
                applied = chain_iql.apply_external_reward(
                    chain_id=chain_id, external_reward=float(payload.get("quality_score", 0.5)), alpha=alpha)
                logger.info("[MetaTeacher] chain=%d q=%.2f α=%.3f applied=%s",
                            chain_id, float(payload.get("quality_score", 0.5)), alpha, applied)

        elif msg_type == bus.META_LANGUAGE_REWARD:
            chain_id = int(payload.get("chain_id", -1))
            if chain_id >= 0 and meta_engine.add_external_reward(chain_id, float(payload.get("reward", 0.0))):
                logger.info("[META_LANGUAGE] Reward applied chain_id=%d reward=%.3f vocab_delta=%d grounded_delta=%d",
                            chain_id, float(payload.get("reward", 0.0)),
                            payload.get("vocab_delta", 0), payload.get("grounded_delta", 0))

        elif msg_type in (bus.META_EVENT_REWARD, bus.META_PERSONA_REWARD):
            # These carry no chain_id: the reward is for whatever chain concluded last (a persona session or an events
            # window scores AFTER the chain). No chain concluded yet → nothing to reward, and nothing is misapplied.
            chain_id = meta_engine.get_last_chain_id()
            quality = float(payload.get("quality", 0.0))
            if chain_id >= 0 and meta_engine.add_external_reward(chain_id, quality):
                logger.info("[%s] Reward applied chain_id=%d quality=%.3f",
                            "META_EVENTS" if msg_type == bus.META_EVENT_REWARD else "META_PERSONA", chain_id, quality)
    except Exception as _mi_err:  # noqa: BLE001 — one bad payload must not kill the dispatch loop; it is said, loudly
        logger.warning("[MetaInput] %s handler error: %s", msg_type, _mi_err)


def _answer_query(state_refs: dict, msg: dict, send_queue, name: str) -> None:
    """Do what the API asks of the MSL and answer. Without the answer the asker reports a loss."""
    payload = msg.get("payload") or {}
    action, asked = payload.get("action"), payload.get("payload") or {}
    msl = state_refs.get("msl")
    try:
        if action == "signal_concept":
            answer = _signal_concept(msl, asked)
        elif action == "signal_co_occurrence":
            if getattr(msl, "concept_grounder", None) is None:
                answer = {"error": "MSL concept grounder not available"}
            else:
                msl.concept_grounder.signal_co_occurrence(asked["concepts"], msl.get_i_confidence())
                answer = {"reinforced": True, "concepts": asked["concepts"]}
        elif action == "reset_msl_homeostasis":
            answer = _reset_msl_homeostasis(msl, payload.get("reason", "unknown"))
        else:
            logger.warning("[CognitiveWorker] QUERY from %s: unknown action %r", msg.get("src"), action)
            answer = {"error": f"unknown action {action!r}"}
    except Exception as _q_err:  # noqa: BLE001 — one bad request must not end the worker's loop; the asker is told
        logger.warning("[CognitiveWorker] QUERY %s failed: %s", action, _q_err, exc_info=True)
        answer = {"error": f"{action} failed: {_q_err}"}
    if msg.get("rid") is not None:
        _send_msg(send_queue, bus.RESPONSE, name, msg.get("src", "api"), answer, rid=msg["rid"])


def _signal_concept(msl, asked: dict) -> dict:
    """A concept came up in a conversation: its grounding converges once more."""
    grounder = getattr(msl, "concept_grounder", None)
    if grounder is None:
        return {"error": "MSL concept grounder not available"}
    concept, quality = str(asked.get("concept", "")).upper(), float(asked.get("quality", 0.5))
    extra, epoch, event = asked.get("extra") or {}, getattr(msl, "_tick_count", 0), None
    if concept == "I":
        event = {"type": "I_SOCIAL_REINFORCEMENT", "quality": quality, "confidence_before": msl.get_i_confidence()}
        msl.confidence._convergence_count += 1
    elif concept == "YES":
        event = grounder.signal_yes(quality, epoch, None)
    elif concept == "NO":
        event = grounder.signal_no(quality, epoch, None)
    elif concept == "YOU":
        event = grounder.signal_you(extra.get("kin_pubkey", "persona"), quality, epoch, None)
    elif concept == "WE":
        event = grounder.signal_we(quality, epoch, None)
    elif concept == "THEY":
        event = grounder.signal_they(extra.get("engagement_type", "conversation"), extra.get("author", "persona"),
                                     quality, epoch, None)
    else:
        return {"error": f"unknown concept {concept!r}"}
    # No event: the same concept converged less than `min_epoch_gap` epochs ago.
    return {"signaled": True, "concept": concept, "quality": quality, "event": event or {}}


def _reset_msl_homeostasis(msl, reason: str) -> dict:
    """The attention's set points back to even; the counters that only observe stay."""
    homeo = getattr(getattr(msl, "policy", None), "homeostatic", None)
    if homeo is None:
        return {"error": "MSL not available"}
    before, even = homeo.get_state(), 1.0 / homeo.n
    homeo.from_dict({"setpoints": [even] * homeo.n, "sensitivity": [1.0] * homeo.n, "tonic": [even] * homeo.n,
                     "recent_entropy": float(homeo._max_entropy), "update_count": int(homeo._update_count)})
    homeo._drift_guard_active_count = 0
    msl.save_all()
    logger.warning("[CognitiveWorker] MSL homeostasis set back to even. Reason: %s. Set point entropy was %.3f",
                   reason, before.get("setpoint_entropy", 0.0))
    return {"ok": True, "prev_state": before, "prev_setpoint_entropy": before.get("setpoint_entropy", 0.0)}


def _dispatch_stimulus(state_refs: dict, msg_type: str, payload: dict) -> None:
    """Feed CONVERSATION_STIMULUS / EXPERIENCE_STIMULUS to ReasoningEngine."""
    reasoning_engine = state_refs.get("reasoning_engine")
    if reasoning_engine is None:
        return
    observe = getattr(reasoning_engine, "observe_stimulus", None)
    if not callable(observe):
        return
    enriched = dict(payload)
    enriched.setdefault("source", msg_type.lower().replace("_stimulus", ""))
    observe(enriched)


def _dispatch_meditation_complete(state_refs: dict, payload: dict) -> None:
    """Notify InnerTrinityCoordinator that a meditation phase completed."""
    coordinator = state_refs.get("coordinator")
    if coordinator is None:
        return
    observe = getattr(coordinator, "meditation_observe", None)
    if callable(observe):
        observe(payload)


def _init_shm_reader_bank(titan_id: str):
    """Construct the shm reader bank for cognitive_worker."""
    try:
        from titan_hcl.api.shm_reader_bank import ShmReaderBank
        bank = ShmReaderBank(titan_id=titan_id)
        return bank
    except Exception as _err:
        logger.warning(
            "[CognitiveWorker] ShmReaderBank init failed (%s) — "
            "falling back to bus-cache only", _err)
        return None


def _make_neuromod_reader():
    """Return a callable that reads neuromod_state.bin shm slot, or None."""
    try:
        from titan_hcl.core.state_registry import NEUROMOD_STATE, RegistryBank
        bank = RegistryBank(config=load_titan_params())
        if not bank.is_enabled(NEUROMOD_STATE):
            return None
        reader = bank.reader(NEUROMOD_STATE)

        from titan_hcl.modules.neuromod_worker import decode_neuromod_levels

        def _read():
            arr = reader.read()
            if arr is None:
                return None
            try:
                return decode_neuromod_levels(arr)
            except ValueError:
                logger.warning(
                    "[CognitiveWorker] neuromod_state.bin unexpected shape "
                    "%s — slot reader returning None", getattr(arr, "shape", None))
                return None
        return _read
    except Exception as _err:
        logger.debug("[CognitiveWorker] neuromod shm reader init failed: %s", _err)
        return None


def _cognitive_epoch_loop(state_refs: dict, config: dict, send_queue,
                          name: str, stop_event: threading.Event,
                          early_fire_event: threading.Event) -> None:
    """Adaptive 1–30s consciousness epoch driver (PLAN pseudocode)."""
    from titan_hcl.logic.consciousness_epoch import _run_consciousness_epoch

    consciousness = state_refs.get("consciousness")
    coordinator = state_refs.get("coordinator")
    pi_monitor = state_refs.get("pi_monitor")
    reasoning_engine = state_refs.get("reasoning_engine")
    meta_engine = state_refs.get("meta_engine")
    neuromod_reader = state_refs.get("_neuromod_reader")
    shm_bank = state_refs.get("_shm_reader_bank")

    interval_s = COGNITIVE_EPOCH_DEFAULT_INTERVAL_S
    epochs_observed = 0

    logger.info("[CognitiveWorker] epoch loop alive (interval=%.2fs)", interval_s)

    while not stop_event.is_set():
        # Wait for next tick OR early-fire signal OR shutdown.
        early_fire_event.wait(timeout=interval_s)
        early_fire_event.clear()
        if stop_event.is_set():
            break

        try:
            _drive_one_epoch(
                state_refs, config,
                consciousness=consciousness,
                coordinator=coordinator,
                pi_monitor=pi_monitor,
                reasoning_engine=reasoning_engine,
                meta_engine=meta_engine,
                neuromod_reader=neuromod_reader,
                shm_bank=shm_bank,
                send_queue=send_queue,
                name=name,
            )
            epochs_observed += 1
            if epochs_observed % COGNITIVE_PERSIST_EVERY_N_EPOCHS == 0:
                logger.info(
                    "[CognitiveWorker] persisting engine state "
                    "(epoch %d, every %d)",
                    epochs_observed, COGNITIVE_PERSIST_EVERY_N_EPOCHS)
                _persist_engine_state(state_refs)
        except Exception as _err:
            logger.warning("[CognitiveWorker] epoch tick failed: %s", _err,
                           exc_info=True)

    logger.info(
        "[CognitiveWorker] epoch loop exiting (observed %d epochs)",
        epochs_observed)


def _drive_one_epoch(state_refs: dict, config: dict, *,
                     consciousness, coordinator, pi_monitor,
                     reasoning_engine, meta_engine, neuromod_reader,
                     shm_bank=None,
                     send_queue, name) -> None:
    """One pass of the adaptive consciousness epoch (extracted for testability)."""
    from titan_hcl.logic.consciousness_epoch import _run_consciousness_epoch

    def _emit_neuromod_nudge(
        nudge_map: dict[str, float],
        max_delta: float,
        developmental_age: float,
        source: str,
    ) -> None:
        if not nudge_map:
            return
        try:
            send_queue.put({
                "type": bus.NEUROMOD_EXTERNAL_NUDGE,
                "src": name,
                "dst": "neuromod_module",
                "payload": {
                    "nudge_map": nudge_map,
                    "max_delta": float(max_delta),
                    "developmental_age": float(developmental_age),
                    "source": source,
                },
                "ts": time.time(),
            })
        except Exception as _ne:
            _ne_key = f"nudge_emit:{source}:{type(_ne).__name__}"
            _ne_counts = state_refs.setdefault("_neuromod_emit_err_counts", {})
            _ne_counts[_ne_key] = _ne_counts.get(_ne_key, 0) + 1
            if _ne_counts[_ne_key] == 1 or _ne_counts[_ne_key] % 100 == 0:
                logger.warning(
                    "[CognitiveWorker] nudge emit failed source=%s count=%d: %s", source, _ne_counts[_ne_key], _ne)

    # 1. Snapshot 6 trinity cache slots — GIL-atomic list-pointer reads.
    inner_body = state_refs.get("_inner_body_state") or [0.5] * 5
    inner_mind_15 = state_refs.get("_inner_mind_state") or [0.5] * 15
    inner_spirit_45 = state_refs.get("_inner_spirit_state") or [0.5] * 45
    outer_body = state_refs.get("_outer_body_state") or [0.5] * 5
    outer_mind_15 = state_refs.get("_outer_mind_state") or [0.5] * 15
    outer_spirit_45 = state_refs.get("_outer_spirit_state") or [0.5] * 45

    sphere_clocks_snap = None
    chi_snap = None
    topology_snap = None
    self_162d_snap = None
    titanvm_snap = None
    hormonal_snap = None
    inner_spirit_45d_snap = None
    epoch_counter_snap = None

    if shm_bank is not None:
        try:
            snap = shm_bank.read_inner_body_5d()
            if snap and snap.get("values"):
                inner_body = snap["values"]
            snap = shm_bank.read_inner_mind_15d()
            if snap and snap.get("values"):
                inner_mind_15 = snap["values"]
            snap = shm_bank.read_inner_spirit_45d()
            if snap:
                # SAT/CHIT/ANANDA → flat 45D
                sat = snap.get("SAT") or [0.5] * 15
                chit = snap.get("CHIT") or [0.5] * 15
                ananda = snap.get("ANANDA") or [0.5] * 15
                inner_spirit_45 = list(sat) + list(chit) + list(ananda)
                inner_spirit_45d_snap = snap
            snap = shm_bank.read_outer_body_5d()
            if snap and snap.get("values"):
                outer_body = snap["values"]
            snap = shm_bank.read_outer_mind_15d()
            if snap and snap.get("values"):
                outer_mind_15 = snap["values"]
            snap = shm_bank.read_outer_spirit_45d()
            if snap and snap.get("values"):
                outer_spirit_45 = snap["values"]
            # Write back so event-driven felt-tensor readers are SHM-sourced.
            state_refs["_inner_body_state"] = inner_body
            state_refs["_inner_mind_state"] = inner_mind_15
            state_refs["_inner_spirit_state"] = inner_spirit_45
            state_refs["_outer_body_state"] = outer_body
            state_refs["_outer_mind_state"] = outer_mind_15
            state_refs["_outer_spirit_state"] = outer_spirit_45
        except Exception as _err:
            logger.debug(
                "[CognitiveWorker] shm trinity-tensor read failed: %s", _err)

        # Read remaining slots — these are pure shm-owned
        # (no bus equivalent), so always read regardless of cache state.
        try:
            sphere_clocks_snap = shm_bank.read_sphere_clocks()
        except Exception as _err:
            logger.debug("[CognitiveWorker] read_sphere_clocks failed: %s", _err)
        try:
            chi_snap = shm_bank.read_chi()
        except Exception as _err:
            logger.debug("[CognitiveWorker] read_chi failed: %s", _err)
        try:
            topology_snap = shm_bank.read_topology_30d()
        except Exception as _err:
            logger.debug("[CognitiveWorker] read_topology_30d failed: %s", _err)
        try:
            self_162d_snap = shm_bank.read_trinity()
        except Exception as _err:
            swallow_warn('[CognitiveWorker] read_trinity failed', _err,
                         key="modules.cognitive_worker.read_trinity_failed", throttle=100)
        try:
            titanvm_snap = shm_bank.read_titanvm_registers()
        except Exception as _err:
            logger.debug("[CognitiveWorker] read_titanvm_registers failed: %s", _err)
        try:
            hormonal_snap = shm_bank.read_hormonal()
        except Exception as _err:
            logger.debug("[CognitiveWorker] read_hormonal failed: %s", _err)
        try:
            epoch_counter_snap = shm_bank.read_epoch()
        except Exception as _err:
            logger.debug("[CognitiveWorker] read_epoch failed: %s", _err)

    # 1.6 Inject snapshot dicts onto coordinator for build_coordinator_snapshot
    # to consume via the shm-fallback path (chunk 8M.5). Always set — None is
    # a valid signal ("shm read failed/disabled, fall back to engine.get_stats()").
    if coordinator is not None:
        coordinator._sphere_clocks_snapshot = sphere_clocks_snap
        coordinator._chi_snapshot = chi_snap
        coordinator._topology_snapshot = topology_snap
        coordinator._self_162d_snapshot = self_162d_snap
        coordinator._titanvm_snapshot = titanvm_snap
        coordinator._hormonal_snapshot = hormonal_snap
        coordinator._inner_spirit_45d_snapshot = inner_spirit_45d_snap

    # 1.7 Sync consciousness.epoch_number from epoch_counter shm — was stuck
    # at 0 per because Python consciousness dict is initialized at
    # boot and never refreshed from the kernel-rs counter. Read here.
    if consciousness is not None and epoch_counter_snap is not None:
        kernel_epoch = epoch_counter_snap.get("epoch")
        if kernel_epoch is not None and kernel_epoch > 0:
            # consciousness is a dict-like state container; only update the
            # field when shm reports a fresher value. Don't go backward.
            try:
                cur = consciousness.get("epoch_number", 0) or 0
                if int(kernel_epoch) > int(cur):
                    consciousness["epoch_number"] = int(kernel_epoch)
            except Exception as _err:
                logger.debug(
                    "[CognitiveWorker] consciousness epoch_number sync failed: %s",
                    _err)

    # 2. Drive coordinator.tick(inner_tensors, outer_tensors) — runs
    #    DreamingEngine, TopologyEngine, ObservableEngine, NS programs.
    if coordinator is not None:
        try:
            coordinator.tick(
                inner_tensors={
                    "inner_body": inner_body,
                    "inner_mind": inner_mind_15,
                    "inner_spirit": inner_spirit_45,
                },
                outer_tensors={
                    "outer_body": outer_body,
                    "outer_mind": outer_mind_15,
                    "outer_spirit": outer_spirit_45,
                },
            )
        except Exception as _err:
            logger.debug("[CognitiveWorker] coordinator.tick failed: %s", _err)

    _epoch_is_dreaming = bool(
        getattr(getattr(coordinator, "inner", None), "is_dreaming", False)
    ) if coordinator is not None else False

    if _epoch_is_dreaming and not state_refs.get("_dreaming_meta_was_dreaming", False):
        try:
            from titan_hcl.logic.meta_service_client import (
                send_meta_request as _dm_send)
            from titan_hcl.logic.meta_consumer_contexts import (
                build_dreaming_meta_context_30d as _dm_ctx)
            _dm_nm = {}
            try:
                _dm_nm = (neuromod_reader() or {}) if neuromod_reader else {}
            except Exception:
                _dm_nm = {}
            _dm_send(
                consumer_id="dreaming",
                question_type="synthesize_insight",
                context_vector=_dm_ctx(
                    dream_state={"is_dreaming": True},
                    neuromods=_dm_nm),
                time_budget_ms=5000,
                constraints={"confidence_threshold": 0.3,
                             "allow_timechain_query": True},
                payload_snippet="dream entry — consolidate themes",
                send_queue=send_queue, src=name)
        except Exception as _dm_err:
            logger.debug("[DreamingMeta] dream-entry consult skipped: %s", _dm_err)
    state_refs["_dreaming_meta_was_dreaming"] = _epoch_is_dreaming

    if _epoch_is_dreaming and not state_refs.get(
            "_cgn_consolidate_was_dreaming", False):
        try:
            _send_msg(send_queue, bus.CGN_DREAM_CONSOLIDATE, name, "language",
                      {"dream_phase": True, "trigger": "dream_onset"})
            logger.info("[CGN] dream-onset → CGN_DREAM_CONSOLIDATE emitted "
                        "(restored rising-edge hook; was dead since D8-3)")
        except Exception as _cgn_cons_err:
            logger.warning("[CGN] dream-onset consolidate emit failed: %s",
                           _cgn_cons_err, exc_info=True)
    state_refs["_cgn_consolidate_was_dreaming"] = _epoch_is_dreaming

    if state_refs.get("_dream_bridge_was_dreaming", False) and not _epoch_is_dreaming:
        try:
            _run_dream_bridge(state_refs, neuromod_reader, send_queue, name)
        except Exception as _db_err:
            logger.warning("[DreamBridge] dream-end harvest/inject failed: %s",
                           _db_err, exc_info=True)
    state_refs["_dream_bridge_was_dreaming"] = _epoch_is_dreaming

    # 3. Read NEUROMOD_STATE shm slot + drive coordinator.update_neuromodulators.
    if neuromod_reader is not None and coordinator is not None:
        try:
            neuromods = neuromod_reader()
            if neuromods is not None:
                update_nm = getattr(coordinator, "update_neuromodulators", None)
                if callable(update_nm):
                    update_nm(neuromods)
        except Exception as _err:
            logger.debug("[CognitiveWorker] neuromod read/apply failed: %s", _err)

    _nns_for_mod = state_refs.get("neural_nervous_system")
    if _nns_for_mod is not None:
        try:
            from titan_hcl.core.state_registry import (
                NEUROMOD_STATE, RegistryBank)
            from titan_hcl.logic.neuromodulator import (
                compute_modulation_from_state)
            from titan_hcl.modules.neuromod_worker import (
                decode_neuromod_state)
            if "_neuromod_state_reader" not in state_refs:
                _bank_q10 = RegistryBank(config=load_titan_params())
                if _bank_q10.is_enabled(NEUROMOD_STATE):
                    state_refs["_neuromod_state_reader"] = _bank_q10.reader(
                        NEUROMOD_STATE)
                else:
                    state_refs["_neuromod_state_reader"] = None
            _reader_q10 = state_refs.get("_neuromod_state_reader")
            if _reader_q10 is not None:
                _arr_q10 = _reader_q10.read()
                if _arr_q10 is not None and _arr_q10.shape == (6, 4):
                    _state_q10 = decode_neuromod_state(_arr_q10)
                    _modulation = compute_modulation_from_state(_state_q10)
                    _nns_for_mod._modulation = _modulation
                    # Self-emergent hormonal governors injection (preserves
                    # spirit_worker.py:4347-4350 math).
                    _gaba_q10 = _state_q10.get("GABA", {}).get("level", 0.5)
                    # chi read via SHM (was: life_force_engine._latest_chi)
                    _lf_reader_q10 = state_refs.get("_life_force_shm_reader")
                    _chi_total_q10 = (
                        float(_lf_reader_q10.get_chi_total())
                        if _lf_reader_q10 is not None else 0.6
                    )
                    _nns_for_mod._modulation["gaba_level"] = float(_gaba_q10)
                    _nns_for_mod._modulation["chi_total"] = _chi_total_q10
                    state_refs["_last_neuromod_modulation_ts"] = time.time()
        except Exception as _mod_err:
            # First occurrence + every 100th — flood-safe.
            if "_neuromod_mod_err_counts" not in state_refs:
                state_refs["_neuromod_mod_err_counts"] = {}
            _mk = f"{type(_mod_err).__name__}:{str(_mod_err)[:80]}"
            _mc = state_refs["_neuromod_mod_err_counts"].get(_mk, 0) + 1
            state_refs["_neuromod_mod_err_counts"][_mk] = _mc
            if _mc == 1 or _mc % 100 == 0:
                logger.warning(
                    "[CognitiveWorker] modulation reconstruction failed (count=%d): %s", _mc, _mod_err)

    # 4. Run consciousness epoch — populates consciousness["latest_epoch"]
    #    with curvature/density/state_vector/journey_point/etc.
    if consciousness is not None:
        body_state_dict = {"values": inner_body}
        mind_state_dict = {"values": inner_mind_15[:5], "values_15d": inner_mind_15}
        outer_state_dict = {
            "outer_body": outer_body,
            "outer_mind": outer_mind_15[:5],
            "outer_mind_15d": outer_mind_15,
            "outer_spirit": outer_spirit_45[:5],
            "outer_spirit_45d": outer_spirit_45,
        }
        try:
            _run_consciousness_epoch(
                consciousness, body_state_dict, mind_state_dict,
                config, outer_state=outer_state_dict, shm_bank=shm_bank)
        except Exception as _err:
            logger.debug("[CognitiveWorker] _run_consciousness_epoch failed: %s", _err)

        try:
            if "_trajectory_state_writer" not in state_refs:
                from titan_hcl.core.state_registry import (
                    TRAJECTORY_STATE, StateRegistryWriter,
                    ensure_shm_root, resolve_titan_id)
                _titan_id_traj = resolve_titan_id()
                state_refs["_trajectory_state_writer"] = StateRegistryWriter(
                    TRAJECTORY_STATE, ensure_shm_root(_titan_id_traj))
                logger.info(
                    "[CognitiveWorker] trajectory_state.bin writer attached")

            _latest = (consciousness or {}).get("latest_epoch") or {}
            _curv = float(_latest.get("curvature", 0.0) or 0.0)
            _dens = float(_latest.get("density", 0.0) or 0.0)
            import numpy as _np_traj
            _traj_vec = _np_traj.array([_curv, _dens], dtype=_np_traj.float32)
            state_refs["_trajectory_state_writer"].write(_traj_vec)
        except Exception as _traj_err:
            if "_trajectory_state_err_count" not in state_refs:
                state_refs["_trajectory_state_err_count"] = 0
            _c = state_refs["_trajectory_state_err_count"]
            state_refs["_trajectory_state_err_count"] = _c + 1
            if _c == 0 or _c % 100 == 0:
                logger.warning(
                    "[CognitiveWorker] trajectory_state write failed "
                    "(count=%d): %s", _c + 1, _traj_err)

        try:
            if "_consciousness_state_writer" not in state_refs:
                from titan_hcl.logic.spirit_state_specs import (
                    CONSCIOUSNESS_STATE_SPEC)
                from titan_hcl.core.state_registry import (
                    StateRegistryWriter, ensure_shm_root, resolve_titan_id)
                _titan_id_cs = resolve_titan_id()
                state_refs["_consciousness_state_writer"] = StateRegistryWriter(
                    CONSCIOUSNESS_STATE_SPEC, ensure_shm_root(_titan_id_cs))
                logger.info(
                    "[CognitiveWorker] consciousness_state.bin writer attached (feeds inner_spirit_sidecar.bin for 6 chit/ananda "
                    "dims)")
            _dream_q = 0.0
            _fatigue = 0.0
            try:
                _dr = getattr(coordinator, "dreaming", None) if coordinator else None
                if _dr is not None:
                    _dream_q = float(getattr(_dr, "dream_quality", 0.0) or 0.0)
            except Exception:
                pass
            try:
                _is = state_refs.get("inner_state")
                if _is is not None:
                    _fatigue = float(getattr(_is, "fatigue", 0.0) or 0.0)
            except Exception:
                pass
            _epoch_id = int(_latest.get("epoch_id", 0) or 0)
            _traj_mag = float(_latest.get("trajectory_magnitude", 0.0) or 0.0)
            _cs_payload = {
                "epoch_count": _epoch_id,  # primary key inner-spirit-rs reads
                "epoch_id": _epoch_id,     # fallback alias
                "density": _dens,
                "curvature": _curv,
                "dream_quality": _dream_q,
                "fatigue": _fatigue,
                "trajectory": _traj_mag,            # primary
                "trajectory_magnitude": _traj_mag,  # alias
                "ts": time.time(),
            }
            import msgpack as _msgpack_cs
            _cs_bytes = _msgpack_cs.packb(_cs_payload, use_bin_type=True)
            state_refs["_consciousness_state_writer"].write_variable(_cs_bytes)
        except Exception as _cs_err:
            if "_consciousness_state_err_count" not in state_refs:
                state_refs["_consciousness_state_err_count"] = 0
            _csc = state_refs["_consciousness_state_err_count"]
            state_refs["_consciousness_state_err_count"] = _csc + 1
            if _csc == 0 or _csc % 100 == 0:
                logger.warning(
                    "[CognitiveWorker] consciousness_state write failed "
                    "(count=%d): %s", _csc + 1, _cs_err)

        try:
            _topo_snap = getattr(coordinator, "_topology_snapshot", None) or {}
            _values = list(_topo_snap.get("values") or [])[:30]
            if len(_values) >= 30:
                send_queue.put_nowait({
                    "type": bus.SPACE_TOPOLOGY_UPDATE,
                    "src": name,
                    "dst": "emot_cgn",
                    "payload": {
                        "space_topology_30d": [float(v) for v in _values[:30]],
                    },
                })
        except Exception:
            pass  # graceful — emit is best-effort

        try:
            _sc_snap = getattr(coordinator, "_sphere_clocks_snapshot", None)
            _clocks = (_sc_snap or {}).get("clocks") if isinstance(
                _sc_snap, dict) else None
            if _clocks and isinstance(_clocks, dict):
                _pi6 = [
                    float((_clocks.get(name) or {}).get("phase", 0.0))
                    for name in ("inner_body", "outer_body", "inner_mind",
                                 "outer_mind", "inner_spirit", "outer_spirit")
                ]
                # Only emit when at least one phase is non-zero — avoids
                # flooding emot_cgn with all-zero pulses during boot
                # warmup before sphere_clock has ticked.
                if any(abs(v) > 1e-9 for v in _pi6):
                    send_queue.put_nowait({
                        "type": bus.PI_PHASE_UPDATE,
                        "src": name,
                        "dst": "emot_cgn",
                        "payload": {"pi_phase_6d": _pi6},
                    })
        except Exception:
            pass  # graceful — emit is best-effort

        try:
            if "_ns_urg_input_writer" not in state_refs:
                from titan_hcl.core.state_registry import (
                    NS_PROGRAM_URGENCIES_INPUT, StateRegistryWriter,
                    ensure_shm_root, resolve_titan_id)
                _titan_id_urg = resolve_titan_id()
                state_refs["_ns_urg_input_writer"] = StateRegistryWriter(
                    NS_PROGRAM_URGENCIES_INPUT,
                    ensure_shm_root(_titan_id_urg))
                logger.info(
                    "[CognitiveWorker] ns_program_urgencies_input.bin writer attached (feeds ns_worker → titanvm_registers.bin "
                    "urgency column + emot_cgn ns_urgencies substrate cache)")

            _signals = getattr(
                coordinator, "_last_nervous_signals", None) or []
            _urg_by_name = {}
            for _sig in _signals:
                try:
                    _sys_name = _sig.get("system")
                    if not _sys_name:
                        continue
                    _urg_by_name[str(_sys_name)] = float(
                        _sig.get("urgency", 0.0))
                except (AttributeError, TypeError, ValueError):
                    continue
            # Build canonical 11-float vector in NS_PROGRAMS order
            # (matches titanvm_registers.bin row order).
            from titan_hcl.logic.emot_bundle_protocol import NS_PROGRAMS
            import numpy as _np_urg
            _urg_vec = _np_urg.zeros((len(NS_PROGRAMS),), dtype=_np_urg.float32)
            for _idx, _pname in enumerate(NS_PROGRAMS):
                _urg_vec[_idx] = float(_urg_by_name.get(_pname, 0.0))
            state_refs["_ns_urg_input_writer"].write(_urg_vec)
        except Exception as _urg_err:
            # First-fail + every-100th log per directive_error_visibility.
            if "_ns_urg_input_err_count" not in state_refs:
                state_refs["_ns_urg_input_err_count"] = 0
            _c = state_refs["_ns_urg_input_err_count"]
            state_refs["_ns_urg_input_err_count"] = _c + 1
            if _c == 0 or _c % 100 == 0:
                logger.warning(
                    "[CognitiveWorker] ns_program_urgencies_input write "
                    "failed (count=%d): %s", _c + 1, _urg_err)

    latest = (consciousness or {}).get("latest_epoch") or {}
    epoch_id = latest.get("epoch_id", 0)
    curvature = latest.get("curvature", 0.0)

    expression_manager = state_refs.get("expression_manager")  # always None
    neural_nervous_system = state_refs.get("neural_nervous_system")
    _lf_inputs_publisher = state_refs.get("_life_force_inputs_publisher")
    if _lf_inputs_publisher is not None and consciousness is not None:
        try:
            from titan_hcl.logic.life_force_inputs_builder import (
                compute_life_force_inputs,
            )
            _lf_bank = state_refs.get("_shm_reader_bank")
            _lf_sol = None
            try:
                _lf_ns = _lf_bank.read_network_state() if _lf_bank is not None else None
                if _lf_ns:
                    _lf_sol = _lf_ns.get("balance_sol")
            except Exception:
                _lf_sol = None
            # anchor_freshness — real linear-over-24h freshness from the cached
            # on-chain anchor age (timechain_state.bin.recent_anchor_age_s; cheap
            # SHM read), replacing the 0.5 stub.
            _lf_anchor = None
            try:
                _lf_tc = _lf_bank.read_timechain_state() if _lf_bank is not None else None
                if _lf_tc:
                    _lf_age = _lf_tc.get("recent_anchor_age_s")
                    if _lf_age is not None:
                        _lf_anchor = 1.0 - min(float(_lf_age) / 86400.0, 1.0)
            except Exception:
                _lf_anchor = None
            _lf_sov = None
            try:
                from titan_hcl.synthesis.sovereignty_readout import (
                    rolling_sovereignty_bp,
                )
                _lf_sov = rolling_sovereignty_bp()
            except Exception:
                _lf_sov = None
            _lf_inputs = compute_life_force_inputs(
                coordinator=coordinator,
                pi_monitor=pi_monitor,
                neural_nervous_system=neural_nervous_system,
                latest_epoch=latest,
                consciousness=consciousness,
                topology_snap=topology_snap,
                expression_state_reader=state_refs.get("expression_state_reader"),
                sol_balance=_lf_sol,
                anchor_freshness=_lf_anchor,
                sovereignty_index=_lf_sov,
            )
            _lf_inputs_publisher.publish(_lf_inputs)
        except Exception as _err:
            if "_life_force_inputs_err_counts" not in state_refs:
                state_refs["_life_force_inputs_err_counts"] = {}
            _lfk = f"{type(_err).__name__}:{str(_err)[:80]}"
            _lfc = state_refs["_life_force_inputs_err_counts"].get(_lfk, 0) + 1
            state_refs["_life_force_inputs_err_counts"][_lfk] = _lfc
            if _lfc == 1 or _lfc % 100 == 0:
                logger.warning(
                    "[CognitiveWorker] life_force_inputs.publish failed "
                    "(count=%d): %s", _lfc, _err, exc_info=True)

    # Update topology journey Y-axis with chi circulation (via SHM reader).
    # Replaces the in-engine _latest_chi.get("circulation") read with a
    # SHM-direct sub-µs read against life_force_state.bin.
    if consciousness is not None:
        try:
            _lf_reader_topo = state_refs.get("_life_force_shm_reader")
            if _lf_reader_topo is not None:
                _topo = consciousness.get("topology")
                if _topo is not None and hasattr(_topo, "update_chi_circulation"):
                    _topo.update_chi_circulation(
                        _lf_reader_topo.get_circulation())
        except Exception:
            pass

    if neural_nervous_system is not None:
        try:
            # ── Build observation_space inputs from cognitive_worker context ──
            _nn_clocks: dict = {}
            _nn_topo: dict = {}
            _nn_resonance: dict = {}
            _nn_us: dict = {}
            if shm_bank is not None:
                try:
                    sphere = shm_bank.read_sphere_clocks() if hasattr(
                        shm_bank, "read_sphere_clocks") else None
                    if isinstance(sphere, dict):
                        _nn_clocks = sphere.get("clocks") or {}
                except Exception:
                    pass
                try:
                    topo = shm_bank.read_topology_30d() if hasattr(
                        shm_bank, "read_topology_30d") else None
                    if isinstance(topo, dict):
                        _nn_topo = topo
                except Exception:
                    pass
                try:
                    res = shm_bank.read_resonance_state() if hasattr(
                        shm_bank, "read_resonance_state") else None
                    if isinstance(res, dict):
                        _nn_resonance = res
                except Exception:
                    pass
                try:
                    us = shm_bank.read_unified_spirit_metadata() if hasattr(
                        shm_bank, "read_unified_spirit_metadata") else None
                    if isinstance(us, dict):
                        _nn_us = us
                except Exception:
                    pass

            _nn_consciousness = {
                "drift_magnitude": float(latest.get("drift_magnitude", 0.0) or 0.0),
                "trajectory_magnitude": float(
                    latest.get("trajectory_magnitude", 0.0) or 0.0),
                "state_vector": latest.get("state_vector", [0.5] * 9),
            }
            _nn_dreaming = {}
            if coordinator is not None:
                _dr = getattr(coordinator, "dreaming", None) or getattr(
                    coordinator, "dreaming_engine", None)
                if _dr is not None:
                    _nn_dreaming = {
                        "fatigue": float(getattr(_dr, "last_fatigue", 0.0) or 0.0),
                        "readiness": float(getattr(_dr, "last_readiness", 0.0) or 0.0),
                    }
            _nn_neuromod_levels: dict = {}
            _nn_neuromod_setpoints: dict = {}
            _nm_sys = getattr(coordinator, "neuromodulator_system", None) if (
                coordinator is not None) else None
            if _nm_sys is not None:
                try:
                    for _nm_n, _nm_m in _nm_sys.modulators.items():
                        _nn_neuromod_levels[_nm_n] = float(getattr(_nm_m, "level", 0.0) or 0.0)
                        _nn_neuromod_setpoints[_nm_n] = float(getattr(_nm_m, "setpoint", 0.0) or 0.0)
                except Exception:
                    pass
            # chi state read via SHM (was: life_force_engine._latest_chi)
            _nn_chi: dict = {}
            _nn_drain = 0.0
            _lf_reader_nn = state_refs.get("_life_force_shm_reader")
            if _lf_reader_nn is not None:
                _raw_chi = _lf_reader_nn.get_chi_state() or {}
                if _raw_chi:
                    _nn_chi = {
                        "total": float(_raw_chi.get("total", 0.5) or 0.5),
                        "circulation": float(_raw_chi.get("circulation", 0.5) or 0.5),
                        "body": (_raw_chi.get("body", {}).get("effective", 0.5)
                                 if isinstance(_raw_chi.get("body"), dict)
                                 else float(_raw_chi.get("body", 0.5) or 0.5)),
                        "mind": (_raw_chi.get("mind", {}).get("effective", 0.5)
                                 if isinstance(_raw_chi.get("mind"), dict)
                                 else float(_raw_chi.get("mind", 0.5) or 0.5)),
                        "spirit": (_raw_chi.get("spirit", {}).get("effective", 0.5)
                                   if isinstance(_raw_chi.get("spirit"), dict)
                                   else float(_raw_chi.get("spirit", 0.5) or 0.5)),
                    }
                _nn_drain = float(_lf_reader_nn.get_metabolic_drain())
            _nn_sd = 0.0
            _nn_wd = 0.0
            _nn_exp_p = 0.0
            _nn_exp_rep = 0.0
            _nn_tsd = 0.0
            if coordinator is not None:
                _dr = getattr(coordinator, "dreaming", None) or getattr(
                    coordinator, "dreaming_engine", None)
                if _dr is not None:
                    _nn_sd = float(getattr(_dr, "last_sleep_drive", 0.0) or 0.0)
                    _nn_wd = float(getattr(_dr, "last_wake_drive", 0.0) or 0.0)
                    _fb = getattr(_dr, "_last_fatigue_breakdown", {}) or {}
                    _nn_exp_p = float(_fb.get("o4_exp", 0.0) or 0.0)
                    _nn_exp_rep = float(_fb.get("o5_rep", 0.0) or 0.0)
                    _nn_tsd = float(getattr(_dr, "_epochs_since_dream", 0) or 0) * 7.0
            _nn_reasoning: dict = {}
            if reasoning_engine is not None:
                try:
                    get_obs = getattr(reasoning_engine, "get_observation_features", None)
                    if callable(get_obs):
                        _nn_reasoning = get_obs() or {}
                except Exception:
                    pass

            _nn_obs: dict = {}
            _inner_ref = getattr(coordinator, "inner", None) if (
                coordinator is not None) else None
            if _inner_ref is not None:
                _maybe_obs = getattr(_inner_ref, "observables", None)
                if isinstance(_maybe_obs, dict) and _maybe_obs:
                    _nn_obs = _maybe_obs

            update_obs_fn = getattr(neural_nervous_system, "update_observation_space", None)
            if callable(update_obs_fn):
                update_obs_fn(
                    observables=_nn_obs,
                    sphere_clocks=_nn_clocks,
                    topology=_nn_topo,
                    resonance=_nn_resonance,
                    unified_spirit=_nn_us,
                    consciousness=_nn_consciousness,
                    dreaming=_nn_dreaming,
                    filter_down_mults={},  # not yet wired in cognitive_worker context
                    focus_nudges={},        # same
                    impulse_state={},       # same
                    neuromodulator_levels=_nn_neuromod_levels,
                    neuromodulator_setpoints=_nn_neuromod_setpoints,
                    chi_state=_nn_chi,
                    metabolic_drain=_nn_drain,
                    sleep_drive=_nn_sd,
                    wake_drive=_nn_wd,
                    experience_pressure=_nn_exp_p,
                    expression_repetitiveness=_nn_exp_rep,
                    time_since_dream=_nn_tsd,
                    reasoning_active=float(_nn_reasoning.get("is_active", 0.0) or 0.0),
                    reasoning_chain_length=float(_nn_reasoning.get("chain_length_norm", 0.0) or 0.0),
                    reasoning_confidence=float(_nn_reasoning.get("confidence", 0.0) or 0.0),
                    reasoning_gut_agreement=float(_nn_reasoning.get("gut_agreement", 0.0) or 0.0),
                )

            # Maturity signals — drives hormonal_pressure.update_maturity inside evaluate().
            update_mat_fn = getattr(neural_nervous_system, "update_maturity_signals", None)
            if callable(update_mat_fn):
                _mat_great = int(_nn_resonance.get("great_pulse_count", 0) or 0)
                _mat_radius = 1.0
                _inner_radii = [
                    float(c.get("radius", 1.0) or 1.0)
                    for name, c in _nn_clocks.items()
                    if isinstance(name, str) and name.startswith("inner_")
                    and isinstance(c, dict)
                ]
                if _inner_radii:
                    _mat_radius = sum(_inner_radii) / len(_inner_radii)
                _mat_epochs = int(latest.get("epoch_id", 0) or 0)
                update_mat_fn(
                    great_epochs=_mat_great,
                    sphere_radius=_mat_radius,
                    consciousness_epochs=_mat_epochs,
                )

            _set_dreaming_fn = getattr(
                neural_nervous_system, "set_dreaming", None)
            if callable(_set_dreaming_fn):
                try:
                    _set_dreaming_fn(_epoch_is_dreaming)
                except Exception as _sd_err:
                    logger.debug(
                        "[CognitiveWorker] NS set_dreaming failed: %s", _sd_err)

            # Drive evaluate() — THIS is what actually trains + updates hormonal maturity.
            # Per spirit_worker.py:4593: temporal=None (programs are 55D; 60D mismatch).
            evaluate_fn = getattr(neural_nervous_system, "evaluate", None)
            if callable(evaluate_fn):
                _nn_signals = evaluate_fn(_nn_obs, temporal=None) or []
                _h = getattr(neural_nervous_system, "_hormonal", None)
                if _h is not None:
                    try:
                        # Lazy-init writer on first use.
                        if "_nns_hormonal_writer" not in state_refs:
                            from titan_hcl.core.state_registry import (
                                NNS_HORMONAL_STATE, StateRegistryWriter,
                                ensure_shm_root, resolve_titan_id,
                            )
                            _titan_id = resolve_titan_id()
                            state_refs["_nns_hormonal_writer"] = StateRegistryWriter(
                                NNS_HORMONAL_STATE, ensure_shm_root(_titan_id))
                            logger.info(
                                "[CognitiveWorker] nns_hormonal_state.bin writer attached")
                        from titan_hcl.modules.hormonal_worker import (
                            encode_hormonal_state)
                        _arr = encode_hormonal_state(_h)
                        state_refs["_nns_hormonal_writer"].write(_arr)
                    except Exception as _hw_err:
                        _log_driver_err("nns_hormonal.publish", _hw_err)

                    try:
                        if "_hormone_fires_writer" not in state_refs:
                            from titan_hcl.logic.spirit_state_specs import (
                                HORMONE_FIRES_SPEC)
                            from titan_hcl.core.state_registry import (
                                StateRegistryWriter, ensure_shm_root,
                                resolve_titan_id)
                            _titan_id_hf = resolve_titan_id()
                            state_refs["_hormone_fires_writer"] = (
                                StateRegistryWriter(
                                    HORMONE_FIRES_SPEC,
                                    ensure_shm_root(_titan_id_hf)))
                            logger.info(
                                "[CognitiveWorker] hormone_fires.bin writer attached (feeds inner_spirit_sidecar.bin for 7 fire-derived "
                                "chit/ananda dims)")
                        _fires = {
                            str(n): int(getattr(h, "fire_count", 0) or 0)
                            for n, h in (getattr(_h, "_hormones", {}) or {}).items()
                        }
                        import msgpack as _msgpack_hf
                        _hf_bytes = _msgpack_hf.packb(
                            {"fires": _fires, "ts": time.time()},
                            use_bin_type=True)
                        state_refs["_hormone_fires_writer"].write_variable(
                            _hf_bytes)
                    except Exception as _hf_err:
                        _log_driver_err("hormone_fires.publish", _hf_err)
                # Light cadence-only logging — per-tick log would flood.
                if epoch_id and epoch_id % 100 == 0:
                    logger.info(
                        "[CognitiveWorker] NeuralNS alive: transitions=%d, "
                        "train_steps=%d, signals=%d, maturity=%.4f",
                        getattr(neural_nervous_system, "_total_transitions", 0),
                        getattr(neural_nervous_system, "_total_train_steps", 0),
                        len(_nn_signals),
                        getattr(getattr(neural_nervous_system, "_hormonal", None), "maturity", 0.0))

                try:
                    if "_neuromod_inputs_builder" not in state_refs:
                        from titan_hcl.logic.neuromod_inputs_builder import (
                            NeuromodInputsBuilder)
                        state_refs["_neuromod_inputs_builder"] = (
                            NeuromodInputsBuilder(
                                dna=_load_toml_section("neuromodulator_dna")))
                        logger.info(
                            "[CognitiveWorker] NeuromodInputsBuilder attached")
                    if "_neuromod_inputs_writer" not in state_refs:
                        from titan_hcl.core.state_registry import (
                            NEUROMOD_INPUTS, StateRegistryWriter,
                            ensure_shm_root, resolve_titan_id)
                        _titan_id = resolve_titan_id()
                        state_refs["_neuromod_inputs_writer"] = (
                            StateRegistryWriter(
                                NEUROMOD_INPUTS, ensure_shm_root(_titan_id)))
                        logger.info(
                            "[CognitiveWorker] neuromod_inputs.bin writer attached (feeds neuromod_worker)")

                    _builder = state_refs["_neuromod_inputs_builder"]
                    _topo_v = float(getattr(
                        neural_nervous_system, "_topology_velocity", 0.3) or 0.3)
                    _is_dreaming_q = False
                    if coordinator and getattr(coordinator, "dreaming", None):
                        _is_dreaming_q = bool(getattr(
                            coordinator.dreaming, "is_dreaming", False))
                    _payload = _builder.build(
                        coordinator=coordinator,
                        neural_nervous_system=neural_nervous_system,
                        life_force_engine=None,
                        pi_monitor=pi_monitor,
                        exp_orchestrator=state_refs.get("exp_orchestrator"),
                        sphere_clocks_snap=getattr(
                            coordinator, "_sphere_clocks_snapshot", None),
                        latest_epoch=(consciousness.get("latest_epoch") or {})
                        if consciousness else {},
                        is_dreaming=_is_dreaming_q,
                        prediction_stats=state_refs.get("_prediction_stats"),
                        expression_stats=state_refs.get("_expression_composites"),
                        kin_signature=state_refs.get("_kin_signature"),
                        filter_down_count=int(state_refs.get(
                            "_filter_down_count", 0) or 0),
                        resonance_count=int((state_refs.get(
                            "_kin_signature") or {}).get(
                            "resonant_count", 0) or 0),
                        topology_velocity=_topo_v,
                        dt=1.0,
                    )
                    import msgpack as _msgpack_neuromod
                    _msg_bytes = _msgpack_neuromod.packb(_payload, use_bin_type=True)
                    state_refs["_neuromod_inputs_writer"].write_variable(_msg_bytes)
                except Exception as _ni_err:
                    if "_neuromod_inputs_err_counts" not in state_refs:
                        state_refs["_neuromod_inputs_err_counts"] = {}
                    _nik = f"{type(_ni_err).__name__}:{str(_ni_err)[:80]}"
                    _nic = state_refs["_neuromod_inputs_err_counts"].get(_nik, 0) + 1
                    state_refs["_neuromod_inputs_err_counts"][_nik] = _nic
                    if _nic == 1 or _nic % 100 == 0:
                        logger.error(
                            "[CognitiveWorker] neuromod_inputs.publish failed "
                            "(count=%d): %s", _nic, _ni_err, exc_info=True)

                try:
                    _sov_eid = int(epoch_id or 0)
                    _sov_last = int(state_refs.get("_sov_last_sent_epoch", 0) or 0)
                    if _sov_eid > 0 and (_sov_eid - _sov_last) >= 10:
                        _sov_prev_gp = int(state_refs.get(
                            "_sov_prev_great_pulses", 0) or 0)
                        _sov_cur_gp = 0
                        try:
                            if shm_bank is not None and hasattr(
                                    shm_bank, "read_resonance_state"):
                                _res = shm_bank.read_resonance_state() or {}
                                _sov_cur_gp = int(
                                    _res.get("great_pulse_count", 0) or 0)
                        except Exception:
                            pass
                        _sov_fired = (_sov_cur_gp - _sov_prev_gp) > 0
                        state_refs["_sov_prev_great_pulses"] = _sov_cur_gp
                        state_refs["_sov_last_sent_epoch"] = _sov_eid
                        _sov_dev_age = float(getattr(
                            pi_monitor, "developmental_age", 0.0) or 0.0) \
                            if pi_monitor else 0.0
                        _sov_neuromods = neuromod_reader() if neuromod_reader else {}
                        send_queue.put({
                            "type": bus.SOVEREIGNTY_EPOCH,
                            "src": name,
                            "dst": "sovereignty",
                            "payload": {
                                "epoch_id": _sov_eid,
                                "neuromods": dict(_sov_neuromods or {}),
                                "dev_age": _sov_dev_age,
                                "great_pulse_fired": _sov_fired,
                                "total_great_pulses": _sov_cur_gp,
                            },
                            "ts": time.time(),
                        })

                    # TimeChain heartbeat (every 100 epochs) — main chain.
                    _tc_last = int(state_refs.get(
                        "_tc_last_heartbeat_epoch", 0) or 0)
                    if _sov_eid > 0 and (_sov_eid - _tc_last) >= 100:
                        state_refs["_tc_last_heartbeat_epoch"] = _sov_eid
                        # chi via SHM (was: life_force_engine._latest_chi)
                        _lf_reader_tc = state_refs.get("_life_force_shm_reader")
                        _tc_chi = (
                            _lf_reader_tc.get_chi_state()
                            if _lf_reader_tc is not None else {}
                        )
                        _tc_neuromods = neuromod_reader() if neuromod_reader else {}
                        _tc_emotion = "neutral"
                        # Best-effort emotion from NEUROMOD_STATS_UPDATED cache.
                        _last_stats = state_refs.get("_last_neuromod_stats")
                        if isinstance(_last_stats, dict):
                            _tc_emotion = str(_last_stats.get(
                                "current_emotion", "neutral"))
                        _tc_dreaming = False
                        if coordinator and getattr(coordinator, "dreaming", None):
                            _tc_dreaming = bool(getattr(
                                coordinator.dreaming, "is_dreaming", False))
                        send_queue.put({
                            "type": bus.EPOCH_TICK,
                            "src": name,
                            "dst": "timechain",
                            "payload": {
                                "epoch_id": _sov_eid,
                                "chi_total": float(_tc_chi.get("total", 0.0) or 0.0),
                                "emotion": _tc_emotion,
                                "is_dreaming": _tc_dreaming,
                                "neuromods": dict(_tc_neuromods or {}),
                            },
                            "ts": time.time(),
                        })
                except Exception as _sov_err:
                    if "_sov_emit_err_counts" not in state_refs:
                        state_refs["_sov_emit_err_counts"] = {}
                    _sek = f"{type(_sov_err).__name__}:{str(_sov_err)[:80]}"
                    _sec = state_refs["_sov_emit_err_counts"].get(_sek, 0) + 1
                    state_refs["_sov_emit_err_counts"][_sek] = _sec
                    if _sec == 1 or _sec % 100 == 0:
                        logger.warning(
                            "[CognitiveWorker] sovereignty/timechain emit failed (count=%d): %s", _sec, _sov_err)
        except Exception as _ns_err:
            if not hasattr(state_refs, "_ns_eval_err_counts"):
                state_refs["_ns_eval_err_counts"] = {}
            _err_key = f"{type(_ns_err).__name__}:{str(_ns_err)[:80]}"
            _ns_err_counts = state_refs["_ns_eval_err_counts"]
            _count = _ns_err_counts.get(_err_key, 0) + 1
            _ns_err_counts[_err_key] = _count
            if _count == 1 or _count % 100 == 0:
                logger.error(
                    "[CognitiveWorker] NS evaluation loop failed (count=%d): %s",
                    _count, _ns_err, exc_info=True)

    def _log_driver_err(driver_name: str, err: Exception) -> None:
        if "_engine_drv_err_counts" not in state_refs:
            state_refs["_engine_drv_err_counts"] = {}
        _err_key = f"{driver_name}:{type(err).__name__}:{str(err)[:80]}"
        _ec = state_refs["_engine_drv_err_counts"]
        _count = _ec.get(_err_key, 0) + 1
        _ec[_err_key] = _count
        if _count == 1 or _count % 100 == 0:
            logger.error(
                "[CognitiveWorker] %s driver failed (count=%d): %s",
                driver_name, _count, err, exc_info=True)

    # 5. Drive PiHeartbeatMonitor.observe(curvature, epoch_id).
    if pi_monitor is not None and epoch_id > 0:
        try:
            pi_monitor.observe(curvature=curvature, epoch_id=epoch_id)
        except Exception as _err:
            _log_driver_err("pi_monitor.observe", _err)

    # 6. Step ReasoningEngine if it has an active chain. Gated off during
    #    dreams (no waking chain advancement during sleep — the off-tick
    # consolidation owns the reasoning engine).
    if reasoning_engine is not None and not _epoch_is_dreaming:
        try:
            has_active = getattr(reasoning_engine, "has_active_chain", None)
            step = getattr(reasoning_engine, "step", None)
            if callable(has_active) and callable(step) and has_active():
                step()
        except Exception as _err:
            _log_driver_err("reasoning_engine.step", _err)

    neural_nervous_system = state_refs.get("neural_nervous_system")
    if reasoning_engine is not None:
        try:
            _is_dreaming_r = bool(
                getattr(getattr(coordinator, "inner", None),
                        "is_dreaming", False)
            ) if coordinator else False
            if not _is_dreaming_r:
                _r_gut = {}
                if neural_nervous_system is not None:
                    try:
                        _r_gut = neural_nervous_system.get_augmented_urgencies(
                            hormone_blend=0.3)
                    except Exception:
                        _r_gut = dict(getattr(
                            neural_nervous_system, "_all_urgencies", {}) or {})
                if not _r_gut and coordinator is not None:
                    for _rs in getattr(
                            coordinator, "_last_nervous_signals", []) or []:
                        _r_gut[_rs.get("system", "")] = _rs.get("urgency", 0.0)

                # Body state — fatigue + chi + metabolic_drain + dreaming.
                # chi/drain via SHM (was: life_force_engine._latest_chi)
                _lf_reader_r = state_refs.get("_life_force_shm_reader")
                _r_body = {
                    "fatigue": float(_nn_exp_p) if "_nn_exp_p" in dir() else 0.3,
                    "chi_total": float(
                        _lf_reader_r.get_chi_total()
                        if _lf_reader_r is not None else 0.5),
                    "metabolic_drain": float(
                        _lf_reader_r.get_metabolic_drain()
                        if _lf_reader_r is not None else 0.0),
                    "is_dreaming": _is_dreaming_r,
                }

                # Raw neuromods — read from SHM via neuromod_reader (Rust-
                # produced under l0_rust=true, written by neuromod_worker).
                _r_neuromods = neuromod_reader() if neuromod_reader else {}
                if not isinstance(_r_neuromods, dict):
                    _r_neuromods = {}

                _wm_for_reas = state_refs.get("working_mem")
                _r_wm_items: list = []
                if _wm_for_reas is not None:
                    try:
                        _wm_ctx = _wm_for_reas.get_context()
                        if isinstance(_wm_ctx, list):
                            _r_wm_items = _wm_ctx
                    except Exception:
                        pass

                # Observation — enriched NS observation space (79D).
                _r_obs = None
                if neural_nervous_system is not None and hasattr(
                        neural_nervous_system, "_observation_space"):
                    try:
                        _r_obs = neural_nervous_system._observation_space.build_input(
                            "enriched")
                    except Exception:
                        _r_obs = None
                if _r_obs is None:
                    import numpy as _np_r
                    _r_obs = _np_r.zeros(79)

                tick_fn = getattr(reasoning_engine, "tick", None)
                if callable(tick_fn):
                    _r_result = tick_fn(
                        observation=_r_obs,
                        gut_signals=_r_gut,
                        body_state=_r_body,
                        raw_neuromods=_r_neuromods,
                        working_memory_items=_r_wm_items,
                        dt=1.0,
                    )
                    # Stash for Block D Tier 1 SPEAK_REQUEST emission (only
                    # threaded into the bus payload when COMMIT@conf>=0.5).
                    state_refs["_last_reasoning_result"] = _r_result

                    if isinstance(_r_result, dict):
                        _r_dev_age = float(getattr(
                            pi_monitor, "developmental_age", 1.0) or 1.0) \
                            if pi_monitor else 1.0
                        _r_conf = float(_r_result.get("confidence", 0.5))
                        _da_now = float(_r_neuromods.get("DA", 0.5))
                        _da_delta = (_r_conf - 0.5) * 0.05
                        _r_nudge = {"DA": _da_now + _da_delta}
                        if _r_conf > 0.7:
                            _end_now = float(_r_neuromods.get("Endorphin", 0.5))
                            _r_nudge["Endorphin"] = _end_now + 0.02
                        _emit_neuromod_nudge(
                            _r_nudge, max_delta=0.03,
                            developmental_age=_r_dev_age,
                            source="filter_down_commit")
                        if _r_result.get("action") == "ABANDON":
                            _r_chain_len = int(_r_result.get("chain_length", 0) or 0)
                            if _r_chain_len >= 5:
                                _ne_now = float(_r_neuromods.get("NE", 0.5))
                                _emit_neuromod_nudge(
                                    {"NE": _ne_now + 0.02},
                                    max_delta=0.02,
                                    developmental_age=_r_dev_age,
                                    source="filter_down_abandon")

                        if _r_result.get("action") == "COMMIT":
                            _rc_wm = state_refs.get("working_mem")
                            if _rc_wm is not None:
                                try:
                                    _rc_plan = _r_result.get(
                                        "reasoning_plan", {}) or {}
                                    _rc_ep = int(
                                        (state_refs.get("consciousness", {}) or {}).get(
                                            "latest_epoch", {}).get(
                                                "epoch_id", 0) or 0)
                                    _rc_wm.attend(
                                        "reasoning_conclusion",
                                        str(_rc_plan.get("intent", "reflect")),
                                        {"plan": _rc_plan,
                                         "confidence": float(
                                             _r_result.get("confidence", 0.0))},
                                        _rc_ep)
                                except Exception as _rc_err:
                                    logger.debug(
                                        "[CognitiveWorker] reasoning_conclusion "
                                        "attend raised: %s", _rc_err)

                            try:
                                _ef_conf = float(
                                    _r_result.get("confidence", 0.0) or 0.0)
                                _ef_gut = float(
                                    _r_result.get("gut_agreement", 0.0) or 0.0)
                                _ef_metric = _ef_conf * 0.6 + _ef_gut * 0.4
                                _ef_ep = int(
                                    (state_refs.get("consciousness", {}) or {}).get(
                                        "latest_epoch", {}).get(
                                            "epoch_id", 0) or 0)
                                _dispatch_episode_record(state_refs, {
                                    "event_type": "experience_feel",
                                    "description": (
                                        "Reasoning committed "
                                        f"(conf {_ef_conf:.2f}, gut {_ef_gut:.2f})"),
                                    "metric": _ef_metric,
                                    "epoch_id": _ef_ep,
                                })
                            except Exception as _ef_err:
                                logger.debug(
                                    "[CognitiveWorker] experience_feel episode "
                                    "raised: %s", _ef_err)

                        _cgn_payload = _r_result.get("cgn_reasoning_strategy")
                        if _cgn_payload:
                            try:
                                _cgn_payload["epoch_id"] = (
                                    int(getattr(pi_monitor, "current_epoch_id", 0)
                                        or 0)
                                    if pi_monitor else 0
                                )
                                _cgn_concept = "strategy_" + "_".join(
                                    _cgn_payload.get("chain_signature", []))[:80]
                                _rs_state = _cgn_payload.get(
                                    "state_embedding_tier1") or []
                                _send_msg(
                                    send_queue, "CGN_TRANSITION", name, "cgn", {
                                        "type": "experience",  # complete transition → record_experience → observe_for + IQL train
                                        "consumer": "reasoning_strategy",
                                        "concept_id": _cgn_concept,
                                        "state": _rs_state,
                                        "action": 0,
                                        "action_params": [0.0, 0.0, 0.0, 0.0],
                                        "reward": float(_cgn_payload.get(
                                            "outcome_score", 0.0)),
                                        "outcome_context": _cgn_payload,
                                    })
                                try:
                                    from titan_hcl.logic.cgn_consumer_client import (
                                        emit_chain_outcome_insight)
                                    emit_chain_outcome_insight(
                                        send_queue, name, "reasoning_strategy",
                                        float(_cgn_payload.get("outcome_score",
                                                               0.0)),
                                        ctx={"concept_id": _cgn_concept[:60]})
                                except Exception:
                                    pass
                            except Exception as _cgn_err:
                                if hash(("cgn_rstrat",
                                         _cgn_err.__class__.__name__)) % 50 == 0:
                                    logger.warning(
                                        "[Reasoning/CGN-strat] emit failed: %s",
                                        _cgn_err)
        except Exception as _err:
            _log_driver_err("reasoning_engine.tick", _err)

    if meta_engine is not None and not _epoch_is_dreaming:
        try:
            if (meta_engine.is_subsystem_cache_stale()
                    and not meta_engine.is_subsystem_cache_pending()):
                _send_msg(send_queue, bus.TIMECHAIN_QUERY, name, "timechain",
                          {"limit": 50})
                _send_msg(send_queue, bus.CONTRACT_LIST, name, "timechain",
                          {"status": "active"})
                meta_engine.mark_subsystem_cache_pending()
                logger.info("[META] Subsystem cache refresh dispatched")
        except Exception as _ssrefresh_err:
            logger.warning(
                "[META] Subsystem cache refresh dispatch failed: %s",
                _ssrefresh_err)
        try:
            tick_fn = getattr(meta_engine, "tick", None)
            if callable(tick_fn):
                _meta_neuromods = neuromod_reader() if neuromod_reader else None
                try:
                    _intr_ctx = {"epoch": 0, "msl_data": None,
                                 "reasoning_stats": None,
                                 "language_stats": None,
                                 "coordinator_data": None}
                    if consciousness is not None:
                        _intr_ctx["epoch"] = int(
                            consciousness.get("epoch_number") or 0)
                    _chi = None
                    if coordinator is not None:
                        try:
                            _msl = getattr(coordinator, "_last_msl_data", None)
                            if isinstance(_msl, dict):
                                _chi = _msl.get("chi_coherence")
                        except Exception:
                            pass
                    if _chi is None and coordinator is not None:
                        try:
                            _chi_state = getattr(
                                coordinator, "_last_chi_state", None)
                            if isinstance(_chi_state, dict):
                                _chi = _chi_state.get("coherence")
                        except Exception:
                            pass
                    if _chi is not None:
                        _intr_ctx["msl_data"] = {"chi_coherence": float(_chi)}
                    meta_engine._introspect_context = _intr_ctx
                except Exception as _ctx_err:
                    logger.debug(
                        "[CognitiveWorker] _introspect_context populate "
                        "failed: %s — META INTROSPECT will publish with "
                        "minimal ctx", _ctx_err)
                _meta_result = tick_fn(
                    state_132d=latest.get("state_vector"),
                    neuromods=_meta_neuromods,
                    reasoning_engine=reasoning_engine,
                    chain_archive=state_refs.get("chain_archive"),
                    meta_wisdom=state_refs.get("meta_wisdom"),
                    exp_orchestrator=state_refs.get("exp_orchestrator"),
                    meta_autoencoder=state_refs.get("meta_autoencoder"),
                    episodic_mem=state_refs.get("episodic_mem"),
                )
                if isinstance(_meta_result, dict):
                    _meta_dev_age = float(getattr(
                        pi_monitor, "developmental_age", 1.0) or 1.0) \
                        if pi_monitor else 1.0
                    _meta_neuromods = _meta_neuromods or {}
                    # M9: EUREKA pulse — DA burst (spirit_worker.py:7239-7248).
                    _eureka = _meta_result.get("eureka")
                    if _eureka:
                        _da_burst = float(_eureka.get("da_burst_magnitude", 0.0))
                        if _da_burst > 0.0:
                            _da_now = float(_meta_neuromods.get("DA", 0.5))
                            _da_target = min(1.0, _da_now + _da_burst)
                            _emit_neuromod_nudge(
                                {"DA": _da_target}, max_delta=_da_burst,
                                developmental_age=_meta_dev_age,
                                source="meta_eureka")
                        _send_msg(send_queue, bus.META_EUREKA, name, "all",
                                  _eureka)
                        _has_ss = "SPIRIT_SELF" in str(
                            _meta_result.get("chain_primitives", []))
                        _send_msg(send_queue, bus.SOCIAL_CATALYST, name,
                                  "social_worker", {
                                      "type": "eureka_spirit"
                                              if _has_ss else "eureka",
                                      "significance": 0.95 if _has_ss
                                                     else 0.7,
                                      "content": (
                                          f"{'SPIRIT_SELF ' if _has_ss else ''}"
                                          f"EUREKA: "
                                          f"{_eureka.get('domain', '?')} "
                                          f"novelty="
                                          f"{_eureka.get('novelty', 0):.2f}"),
                                      "data": _eureka,
                                  })
                        bus.emit_experience_record(
                            send_queue, name,
                            domain="meta_reasoning",
                            action_taken=(
                                f"eureka:{str(_eureka.get('domain', '?'))[:40]}"),
                            outcome_score=min(1.0, max(0.0, float(
                                _eureka.get("novelty", 0.5)))),
                            context={
                                "eureka_domain": str(
                                    _eureka.get("domain", "?"))[:40],
                                "novelty": float(_eureka.get("novelty", 0.0)),
                                "spirit_self": bool(_has_ss),
                                "source": "eureka",
                            },
                            coalesce_key="meta_reasoning:eureka",
                        )
                    if _meta_result.get("primitive") == "BREAK":
                        _send_msg(send_queue, bus.SOCIAL_CATALYST, name,
                                  "social_worker", {
                                      "type": "vulnerability",
                                      "significance": 0.4,
                                      "content": (
                                          f"BREAK at step "
                                          f"{_meta_result.get('chain_length', 0)}: "
                                          f"{_meta_result.get('sub_mode', 'restart')}"),
                                      "data": {"chain_length":
                                               _meta_result.get(
                                                   "chain_length", 0)},
                                  })
                    # M8: SPIRIT_SELF nudge (spirit_worker.py:7262-7275).
                    _nudge_req = _meta_result.get("nudge_request")
                    if _nudge_req:
                        _ss_nudges = _nudge_req.get("nudges", {}) or {}
                        for _nm_name, _nm_delta in _ss_nudges.items():
                            _nm_now = float(_meta_neuromods.get(_nm_name, 0.5))
                            _nm_target = max(0.0, min(1.0, _nm_now + float(_nm_delta)))
                            _emit_neuromod_nudge(
                                {_nm_name: _nm_target},
                                max_delta=abs(float(_nm_delta)),
                                developmental_age=_meta_dev_age,
                                source="meta_spirit_self")
                state_refs["_last_meta_result"] = _meta_result
        except Exception as _err:
            _log_driver_err("meta_engine.tick", _err)

    if meta_engine is not None:
        try:
            _p14_pending = getattr(
                meta_engine, "_pending_cgn_coherence_events", None)
            if _p14_pending:
                from titan_hcl.bus import emit_meta_cgn_signal
                from titan_hcl.logic.edge_detector_persistence import (
                    load_edge_detector_state)
                if not getattr(
                        coordinator, "_p14_coherence_init", False):
                    from titan_hcl.logic.meta_cgn import EdgeDetector
                    coordinator._p14_coherence_detector = EdgeDetector()
                    _p14_persisted = load_edge_detector_state().get(
                        "coherence_gain")
                    if _p14_persisted:
                        coordinator._p14_coherence_detector.load_dict(
                            _p14_persisted)
                        logger.info(
                            "[META-CGN] Producer #14 EdgeDetector state "
                            "restored (%d threshold keys known)",
                            len(_p14_persisted.get("crossed", {})))
                    coordinator._p14_coherence_init = True
                _p14_det = coordinator._p14_coherence_detector
                _p14_thresholds = [0.3, 0.5, 0.7, 0.9]
                while _p14_pending:
                    _p14_evt = _p14_pending.pop(0)
                    _p14_chi = float(_p14_evt.get("chi_coh", 0.0))
                    for _p14_thr in _p14_thresholds:
                        _p14_key = f"chi_coh_{_p14_thr}"
                        if _p14_det.observe(_p14_key, _p14_chi, _p14_thr):
                            _p14_sent = emit_meta_cgn_signal(
                                send_queue,
                                src="self_model",
                                consumer="self_model",
                                event_type="coherence_gain",
                                intensity=min(1.0, _p14_chi),
                                domain=f"thr_{_p14_thr}",
                                reason=(
                                    f"chi_coherence crossed threshold "
                                    f"{_p14_thr} (chi={_p14_chi:.3f})"))
                            if _p14_sent:
                                logger.info(
                                    "[META-CGN] self_model.coherence_gain "
                                    "EMIT — threshold=%.1f chi=%.3f",
                                    _p14_thr, _p14_chi)
                            else:
                                logger.warning(
                                    "[META-CGN] Producer #14 "
                                    "self_model.coherence_gain DROPPED by "
                                    "bus — threshold=%.1f chi=%.3f "
                                    "(rate-gate or queue-full)",
                                    _p14_thr, _p14_chi)
                            try:
                                from titan_hcl.logic.meta_service_client import (
                                    send_meta_request as _p14_mrq)
                                from titan_hcl.logic.meta_consumer_contexts import (
                                    build_self_model_meta_context_30d
                                    as _p14_mrq_ctx)
                                _p14_mrq(
                                    consumer_id="self_model",
                                    question_type="spirit_self_nudge",
                                    context_vector=_p14_mrq_ctx(),
                                    time_budget_ms=2000,
                                    send_queue=send_queue,
                                    src="self_model",
                                    grounding_payload={
                                        "concept_id": "self_coherence"},
                                    payload_snippet=(
                                        "self_model.coherence_gain:"
                                        f"thr_{_p14_thr}"),
                                )
                                logger.info(
                                    "self_model.coherence_gain → META_REASON_REQUEST (thr=%.1f)",
                                    _p14_thr)
                            except Exception as _p14_mrq_err:
                                logger.warning(
                                    "self_model coherence_gain meta-request failed: %s", _p14_mrq_err)
                            bus.emit_experience_record(
                                send_queue, name,
                                domain="self_model",
                                action_taken=f"coherence_gain:thr_{_p14_thr}",
                                outcome_score=min(1.0, max(0.0, _p14_chi)),
                                context={"threshold": _p14_thr,
                                         "chi_coherence": _p14_chi,
                                         "source": "coherence_gain"},
                                coalesce_key="self_model:coherence",
                            )
        except Exception as _err:
            _log_driver_err("meta_cgn.p14_coherence_drain", _err)

    msl = state_refs.get("msl")
    if msl is not None:
        try:
            if pi_monitor is not None:
                _set_pi = getattr(msl, "set_pi_value", None)
                if callable(_set_pi):
                    _set_pi(pi_monitor.heartbeat_ratio)
            _collect = getattr(msl, "collect_snapshot", None)
            if callable(_collect):
                try:
                    _nm_fn = state_refs.get("_neuromod_reader")
                    _nm_levels = _nm_fn() if callable(_nm_fn) else None
                    _dev_age_msl = (float(getattr(pi_monitor, "developmental_age",
                                                  0.0) or 0.0)
                                    if pi_monitor is not None else 0.0)
                    _collect(
                        inner_body=state_refs.get("_inner_body_state"),
                        outer_body=state_refs.get("_outer_body_state"),
                        neuromod_levels=_nm_levels,
                        developmental_age=_dev_age_msl,
                    )
                except Exception as _msl_cs_err:
                    _log_driver_err("msl.collect_snapshot", _msl_cs_err)
            _msl_tick_fn = getattr(msl, "tick", None)
            if callable(_msl_tick_fn):
                _msl_output = _msl_tick_fn()
                # Stash latest output on coordinator for downstream consumers
                # (Tier 1 SPEAK_REQUEST + observatory dashboards). None is a
                # valid signal (MSL skipped this tick).
                if coordinator is not None:
                    coordinator._msl_latest_output = _msl_output

                _cg = getattr(msl, "concept_grounder", None)
                if _cg is not None:
                    _msl_dev_age = float(getattr(
                        pi_monitor, "developmental_age", 0.0) or 0.0) \
                        if pi_monitor else 0.0
                    try:
                        _concepts = _cg.get_concept_confidences() or {}
                        for _cname, _cconf in _concepts.items():
                            if _cconf <= 0.01:
                                continue
                            _val = _cg.get_emotional_valence(_cname)
                            if not _val:
                                continue
                            _emit_neuromod_nudge(
                                _val["nudge_map"],
                                max_delta=float(_val["max_delta"]) * min(
                                    1.0, float(_cconf)),
                                developmental_age=_msl_dev_age,
                                source=f"msl_concept_valence:{_cname}")
                        # "I" valence — concept, wiring
                        # (spirit_worker.py:4060-4068).
                        _get_i = getattr(msl, "get_i_confidence", None)
                        _i_conf = float(_get_i()) if callable(_get_i) else 0.0
                        if _i_conf > 0.01:
                            from titan_hcl.logic.msl import ConceptGrounder
                            _i_val = ConceptGrounder.CONCEPT_VALENCE.get("I")
                            if _i_val:
                                _emit_neuromod_nudge(
                                    _i_val["nudge_map"],
                                    max_delta=float(_i_val["max_delta"]) * min(
                                        1.0, _i_conf),
                                    developmental_age=_msl_dev_age,
                                    source="msl_i_valence")
                    except Exception as _msl_n_err:
                        _log_driver_err("msl.concept_valence_nudges", _msl_n_err)
        except Exception as _err:
            _log_driver_err("msl.tick", _err)

    expression_manager = None  # vestigial reference for Block 8.5 SPEAK
    # injection — replaced by bus-fed _speak_pending_from_bus cache below.
    _bus_speak_pending = state_refs.get("_speak_pending_from_bus") or {}
    _spp_ts = float(_bus_speak_pending.get("ts", 0.0) or 0.0)
    # TTL gate — only honor SPEAK_REQUEST_PENDING bus events within last
    # 5s. Stale events (worker restarted, msg outdated) ignored.
    _t2_speak_pending = bool(_bus_speak_pending) and (
        time.time() - _spp_ts <= 5.0)
    _t2_fired: list = []
    _t2_hormones: dict = (
        _bus_speak_pending.get("hormones") or {}) if _t2_speak_pending else {}
    state_refs["_last_t2_speak_pending"] = _t2_speak_pending
    state_refs["_last_t2_hormones"] = _t2_hormones
    state_refs["_last_t2_fired"] = _t2_fired

    if (expression_manager is not None
            and neural_nervous_system is not None
            and getattr(neural_nervous_system, "_hormonal_enabled", False)):
        try:
            social_pressure_meter = state_refs.get("social_pressure_meter")
            exp_orchestrator = state_refs.get("exp_orchestrator")

            if _t2_speak_pending:
                _speak_in_fired = any(
                    f.get("composite") == "SPEAK" for f in _t2_fired)
                if not _speak_in_fired:
                    _bus_speak_urge = float(
                        (_bus_speak_pending or {}).get("urge", 0.5) or 0.5)
                    _t2_fired.append({
                        "composite": "SPEAK",
                        "urge": _bus_speak_urge,
                        "intensity": 1.0,
                        "dominant_hormone": "CREATIVITY",
                        "action_helper": "speak",
                        "total_consumption": 0,
                    })

            if social_pressure_meter is not None:
                for _spf in _t2_fired:
                    if _spf.get("composite") == "SOCIAL":
                        try:
                            social_pressure_meter.on_social_fire(
                                _spf.get("urge", 1.0))
                        except Exception as _sp_err:
                            _log_driver_err(
                                "social_pressure.on_social_fire", _sp_err)

            # SPEAK_REQUEST emission for SPEAK fires.
            for _ef in _t2_fired:
                if _ef.get("composite") != "SPEAK":
                    continue

                _adv_state = state_refs.get("_advisor_state") or {}
                _adv_refrac = (_adv_state.get("action_refractory") or {})
                _adv_speak = _adv_refrac.get("SPEAK") or _adv_refrac.get("speak")
                if isinstance(_adv_speak, dict):
                    _next_allowed = float(_adv_speak.get("next_allowed_ts", 0.0))
                    if _next_allowed > time.time():
                        logger.info(
                            "[SPEAK] gated by advisor refractory — next_allowed_ts=%.1f "
                            "(in %.1fs)", _next_allowed,
                            _next_allowed - time.time())
                        continue  # skip this SPEAK emit; advisor will reopen on cooldown

                _speak_sv = (consciousness or {}).get(
                    "latest_epoch", {}).get("state_vector", []) if consciousness else []
                if hasattr(_speak_sv, "to_list"):
                    _speak_sv = _speak_sv.to_list()
                _speak_sv = list(_speak_sv) if _speak_sv else []
                if len(_speak_sv) < 65:
                    continue

                # Build experience bias via ExperienceOrchestrator.
                _speak_bias_data = None
                if exp_orchestrator is not None:
                    try:
                        _sb_plugin = exp_orchestrator._plugins.get("language")
                        if _sb_plugin:
                            _sb_perc = _sb_plugin.extract_perception_key({
                                "inner_state": _speak_sv,
                                "felt_tensor": _speak_sv[:65],
                                "inner_body": _speak_sv[:5],
                                "inner_mind": _speak_sv[5:20]
                                              if len(_speak_sv) >= 20 else [],
                                "inner_spirit": _speak_sv[20:65]
                                                 if len(_speak_sv) >= 65 else [],
                                "hormonal_snapshot": _t2_hormones,
                                "intent_hormones": _t2_hormones,
                                "spatial_features": [],
                            })
                            _sb_bias = exp_orchestrator.get_experience_bias(
                                domain="language",
                                current_perception=_sb_perc,
                                current_inner_state=_speak_sv,
                                candidate_actions=["self_express"],
                            )
                            if _sb_bias and _sb_bias.confidence >= 0.2:
                                _speak_bias_data = {
                                    "optimal_inner_state": (
                                        list(_sb_bias.optimal_inner_state)
                                        if _sb_bias.optimal_inner_state is not None
                                        else None),
                                    "confidence": _sb_bias.confidence,
                                    "domain": "language",
                                }
                    except Exception as _bias_err:
                        _log_driver_err(
                            "experience_orchestrator.get_experience_bias",
                            _bias_err)

                # Concept confidences (MSL-based).
                _speak_concept_conf = None
                if msl is not None:
                    try:
                        _msl_out = getattr(coordinator,
                                           "_msl_latest_output", None) or {}
                        _msl_concepts = (_msl_out.get(
                            "concept_confidences") if isinstance(
                                _msl_out, dict) else None) or {}
                        _speak_concept_conf = dict(_msl_concepts)
                        _speak_concept_conf["I"] = msl.get_i_confidence()
                    except Exception:
                        _speak_concept_conf = None

                # DA info — under l0_rust=true neuromodulator_system lives
                # in neuromod_worker. Use SHM-read level + setpoint=0.5
                # default (graceful degradation per chi block pattern).
                _nm_levels = neuromod_reader() if neuromod_reader else {}
                _da_level = (_nm_levels or {}).get("DA", 0.5)
                _da_setpoint = 0.5

                # MSL attention for KIN sensory context.
                _speak_msl_attn = None
                if msl is not None:
                    try:
                        _attn_fn = getattr(
                            msl, "get_attention_weights_for_kin", None)
                        if callable(_attn_fn):
                            _speak_msl_attn = _attn_fn()
                    except Exception:
                        pass

                # Social contagion context (coordinator-attached buffer).
                _speak_social_ctx = None
                _sc_buf = getattr(
                    coordinator, "_social_contagion_buffer", []) if coordinator else []
                if _sc_buf:
                    _sc_latest = _sc_buf[-1]
                    _speak_social_ctx = {
                        "contagion_type": _sc_latest.get("contagion_type"),
                        "author": _sc_latest.get("author", ""),
                        "topic": _sc_latest.get("topic", ""),
                        "felt_summary": _sc_latest.get("felt_summary", ""),
                    }

                # Reasoning plan threading (from step 6.5 stash).
                _r_result = state_refs.get("_last_reasoning_result")
                _speak_reasoning = None
                if (_r_result
                        and isinstance(_r_result, dict)
                        and _r_result.get("action") == "COMMIT"
                        and _r_result.get("confidence", 0) >= 0.5):
                    _speak_reasoning = _r_result

                _ch_epoch = (consciousness or {}).get(
                    "latest_epoch", {}).get("epoch_id", 0) if consciousness else 0

                import uuid as _uuid  # local import — keep hot path uncluttered
                _speak_request_id = _uuid.uuid4().hex
                _candidate_words: list[str] = []
                if isinstance(_speak_concept_conf, dict):
                    # Top-K concepts by confidence as candidate words; cap
                    # to avoid pathological inputs.
                    _sorted = sorted(
                        _speak_concept_conf.items(),
                        key=lambda kv: float(kv[1] or 0.0),
                        reverse=True)
                    _candidate_words = [k for k, _ in _sorted[:16]]
                _send_msg(send_queue, bus.SPEAK_REQUEST_PENDING, name, "all", {
                    "request_id": _speak_request_id,
                    "candidate_words": _candidate_words,
                    "epoch_id": _ch_epoch,
                    "ts": time.time(),
                })

                _send_msg(send_queue, bus.SPEAK_REQUEST, name, "language", {
                    "request_id": _speak_request_id,
                    "state_132d": _speak_sv,
                    "neuromods": {
                        "DA": {"level": _da_level, "setpoint": _da_setpoint},
                    },
                    "concept_confidences": _speak_concept_conf,
                    "visual_context": None,  # outer_state not in cognitive_worker scope
                    "experience_bias": _speak_bias_data,
                    "epoch_id": _ch_epoch,
                    "msl_attention": _speak_msl_attn,
                    "social_contagion": _speak_social_ctx,
                    "reasoning_result": _speak_reasoning,
                })
                logger.info(
                    "[SPEAK] SPEAK_REQUEST sent to language_worker "
                    "(epoch=%d, request_id=%s, candidate_words=%d)",
                    _ch_epoch, _speak_request_id[:8], len(_candidate_words))
        except Exception as _t1_err:
            _log_driver_err("expression_manager.tier1_speak", _t1_err)


    # working_mem.decay — per-epoch attention decay (spirit_worker:6012).
    working_mem = state_refs.get("working_mem")
    if working_mem is not None:
        try:
            _wm_decay = getattr(working_mem, "decay", None)
            if callable(_wm_decay):
                _wm_decay(epoch_id)
        except Exception as _err:
            _log_driver_err("working_mem.decay", _err)

    if state_refs.get("episodic_mem") is not None and latest:
        _ep_curv = float(latest.get("curvature", 0.0) or 0.0)
        _ep_drift = float(latest.get("drift_magnitude", 0.0) or 0.0)
        if _ep_curv > 2.9:
            _dispatch_episode_record(state_refs, {
                "event_type": "pi_cluster",
                "description": f"π-curvature {_ep_curv:.3f} at epoch {epoch_id}",
                "metric": _ep_curv,
                "epoch_id": int(epoch_id or 0),
            })
        elif _ep_drift > 3.0:
            _dispatch_episode_record(state_refs, {
                "event_type": "hormonal_spike",
                "description": f"Large drift {_ep_drift:.2f} at epoch {epoch_id}",
                "metric": _ep_drift,
                "epoch_id": int(epoch_id or 0),
            })

    _d6_emem = state_refs.get("e_mem")
    if (_d6_emem is not None and not _epoch_is_dreaming
            and working_mem is not None and latest):
        try:
            _d6_sv = latest.get("state_vector", []) or []
            if hasattr(_d6_sv, "to_list"):
                _d6_sv = _d6_sv.to_list()
            _d6_sv = list(_d6_sv) if _d6_sv else []
            _d6_slice = 65 if len(_d6_sv) >= 65 else 0
            if _d6_slice:
                _d6_recalled = _d6_emem.recall_by_state(
                    _d6_sv[:_d6_slice], top_k=2)
                for _d6_r in (_d6_recalled or []):
                    if float(_d6_r.get("significance", 0) or 0) > 0.5:
                        working_mem.attend(
                            "dream_recall",
                            f"Dream insight: {_d6_r.get('id', '?')}",
                            {"significance": _d6_r.get("significance"),
                             "dream_cycle": _d6_r.get("dream_cycle", 0)},
                            epoch_id)
                # D: REFLECTION bookmarking (e_mem write). Current
                # bookmark_insight signature is (insight_id, reason_tensor=...) —
                # the old `reason=` kwarg was dropped, so it is NOT passed.
                _d6_refl = False
                _d6_nns = state_refs.get("neural_nervous_system")
                if _d6_nns is not None:
                    try:
                        _d6_refl = any(
                            s.get("program") == "REFLECTION"
                            for s in (_d6_nns.get_recent_signals() or []))
                    except Exception:
                        _d6_refl = False
                if _d6_refl:
                    for _d6_d in (_d6_emem.recall_by_recency(limit=5) or []):
                        if float(_d6_d.get("significance", 0) or 0) > 0.7:
                            try:
                                _d6_emem.bookmark_insight(
                                    _d6_d["id"],
                                    reason_tensor=_d6_sv[:_d6_slice])
                            except Exception:
                                pass
        except Exception as _d6_err:
            logger.debug(
                "[CognitiveWorker] D6 waking-recall raised: %s", _d6_err)

    _er_mem = state_refs.get("episodic_mem")
    if (_er_mem is not None and not _epoch_is_dreaming
            and working_mem is not None and latest):
        try:
            _er_sv = latest.get("state_vector", []) or []
            if hasattr(_er_sv, "to_list"):
                _er_sv = _er_sv.to_list()
            _er_sv = list(_er_sv) if _er_sv else []
            if _er_sv:
                for _er in (_er_mem.recall_by_feeling(_er_sv, top_k=3) or []):
                    # Significant + genuinely resonant (the recall is recency-biased,
                    # so require both a real similarity AND episodic significance).
                    if (float(_er.get("significance", 0) or 0) >= 0.5
                            and float(_er.get("similarity", 0) or 0) >= 0.5):
                        working_mem.attend(
                            "episodic_echo",
                            (_er.get("description")
                             or _er.get("event_type", "a past moment")),
                            {"event_type": _er.get("event_type"),
                             "significance": _er.get("significance"),
                             "similarity": _er.get("similarity"),
                             "person_id": _er.get("person_id")},
                            epoch_id)
                        # Verifiability — throttled confirmation the leg fires
                        # live (the Phase-1 lesson: prove recall RETURNS, not just wired).
                        _ec_n = int(state_refs.get("_episodic_echo_n", 0)) + 1
                        state_refs["_episodic_echo_n"] = _ec_n
                        if _ec_n == 1 or _ec_n % 25 == 0:
                            logger.info(
                                "[CognitiveWorker] episodic_echo #%d → working_mem: "
                                "'%s' (sig=%.2f sim=%.2f)", _ec_n,
                                (_er.get("description")
                                 or _er.get("event_type", ""))[:40],
                                float(_er.get("significance", 0) or 0),
                                float(_er.get("similarity", 0) or 0))
                        break  # the single most-resonant significant echo
        except Exception as _er_err:
            logger.debug(
                "[CognitiveWorker] episodic_echo recall raised: %s", _er_err)


    # intuition_convergence.check — per-epoch convergence detection.
    intuition_convergence = state_refs.get("intuition_convergence")
    if intuition_convergence is not None:
        try:
            _ic_check = getattr(intuition_convergence, "check", None)
            if callable(_ic_check):
                # check() signature varies — pass best-effort kwargs and
                # tolerate; spirit_worker has the canonical call site at
                # line ~3200 inside the social-pressure branch.
                _ic_check()
        except TypeError:
            pass  # signature mismatch — non-fatal until consumer migrated
        except Exception as _err:
            _log_driver_err("intuition_convergence.check", _err)

    # wallet_observer.poll — periodic poll, rate-limited by should_poll.
    wallet_observer = state_refs.get("wallet_observer")
    if wallet_observer is not None:
        try:
            _wo_should = getattr(wallet_observer, "should_poll", None)
            _wo_poll = getattr(wallet_observer, "poll", None)
            if callable(_wo_should) and callable(_wo_poll) and _wo_should():
                _wo_poll()
        except Exception as _err:
            _log_driver_err("wallet_observer.poll", _err)

    # meta_recruitment.catalog_health_check — periodic catalog audit.
    meta_recruitment = state_refs.get("meta_recruitment")
    if meta_recruitment is not None and epoch_id and epoch_id % 100 == 0:
        try:
            _mr_check = getattr(
                meta_recruitment, "catalog_health_check", None)
            if callable(_mr_check):
                _mr_check()
        except Exception as _err:
            _log_driver_err("meta_recruitment.catalog_health_check", _err)

    timeseries_store = state_refs.get("timeseries_store")
    if timeseries_store is not None and epoch_id:
        try:
            _ts_should = getattr(timeseries_store, "should_record", None)
            _ts_record = getattr(timeseries_store, "record", None)
            if callable(_ts_should) and callable(_ts_record) and _ts_should():
                # chi via SHM (was: life_force_engine._latest_chi)
                _lf_reader_ts = state_refs.get("_life_force_shm_reader")
                _ts_metrics = {
                    "epoch_id": epoch_id,
                    "curvature": curvature,
                    "chi_total": float(
                        _lf_reader_ts.get_chi_total()
                        if _lf_reader_ts is not None else 0.5),
                }
                _ts_neuromod_stats = state_refs.get("_last_neuromod_stats") or {}
                _ts_mods = _ts_neuromod_stats.get("modulators") or {}
                if not _ts_mods and neuromod_reader:
                    try:
                        _ts_levels = neuromod_reader() or {}
                        _ts_mods = {
                            n: {"level": float(v)} for n, v in _ts_levels.items()
                        }
                    except Exception:
                        pass
                for _nm_name in ("DA", "5HT", "NE", "ACh", "Endorphin", "GABA"):
                    _nm_entry = _ts_mods.get(_nm_name)
                    if isinstance(_nm_entry, dict) and "level" in _nm_entry:
                        _ts_metrics[f"neuromod.{_nm_name}"] = float(
                            _nm_entry["level"])
                _ts_composites = state_refs.get("_expression_composites") or {}
                if isinstance(_ts_composites, dict):
                    for _xc_name, _xc_data in _ts_composites.items():
                        if isinstance(_xc_data, dict) and "urge" in _xc_data:
                            _ts_metrics[f"expression.{_xc_name}.urge"] = float(
                                _xc_data["urge"])
                _ts_msl = state_refs.get("msl")
                if _ts_msl is not None:
                    try:
                        _conf = getattr(_ts_msl, "confidence", None)
                        if _conf is not None:
                            _ts_metrics["msl.i_confidence"] = float(
                                getattr(_conf, "confidence", 0.0) or 0.0)
                            _ts_metrics["msl.convergence_count"] = float(
                                getattr(_conf, "_convergence_count", 0) or 0)
                        _idp = getattr(_ts_msl, "i_depth", None)
                        if _idp is not None:
                            _ts_metrics["msl.i_depth"] = float(
                                getattr(_idp, "depth", 0.0) or 0.0)
                    except Exception:
                        pass
                _ts_pi = state_refs.get("pi_monitor")
                if _ts_pi is not None:
                    try:
                        _ps = _ts_pi.get_stats() if hasattr(_ts_pi, "get_stats") else {}
                        _ts_metrics["pi.heartbeat_ratio"] = float(
                            _ps.get("heartbeat_ratio", getattr(_ts_pi, "heartbeat_ratio", 0.0)) or 0.0)
                        _ts_metrics["pi.cluster_count"] = float(_ps.get("cluster_count", 0) or 0)
                        _ts_metrics["pi.dev_age"] = float(
                            _ps.get("developmental_age", getattr(_ts_pi, "developmental_age", 0)) or 0)
                        # NEW — the ≈π "value" + streak/total raw signals:
                        _ts_metrics["pi.avg_cluster_size"] = float(
                            _ps.get("avg_cluster_size", getattr(_ts_pi, "avg_cluster_size", 0)) or 0)
                        _ts_metrics["pi.pi_streak"] = float(_ps.get("current_pi_streak", 0) or 0)
                        _ts_metrics["pi.zero_streak"] = float(_ps.get("current_zero_streak", 0) or 0)
                        _ts_metrics["pi.total_pi_epochs"] = float(_ps.get("total_pi_epochs", 0) or 0)
                        _ts_metrics["pi.total_epochs"] = float(_ps.get("total_epochs_observed", 0) or 0)
                        _ts_metrics["pi.in_cluster"] = 1.0 if _ps.get("in_cluster") else 0.0
                    except Exception:
                        pass
                _ts_reas = state_refs.get("reasoning_engine")
                if _ts_reas is not None:
                    try:
                        _ts_metrics["reasoning.total_chains"] = float(
                            getattr(_ts_reas, "total_chains", 0) or 0)
                    except Exception:
                        pass
                _ts_meta = state_refs.get("meta_engine")
                if _ts_meta is not None:
                    try:
                        _ts_metrics["meta.total_chains"] = float(
                            getattr(_ts_meta, "_total_meta_chains", 0) or 0)
                        _ts_metrics["meta.total_eurekas"] = float(
                            getattr(_ts_meta, "_total_eurekas", 0) or 0)
                        _ts_metrics["meta.total_wisdom"] = float(
                            getattr(_ts_meta, "_total_wisdom_saved", 0) or 0)
                    except Exception:
                        pass
                _ts_nns = state_refs.get("neural_nervous_system")
                if _ts_nns is not None:
                    try:
                        _ts_hrm = getattr(_ts_nns, "_hormonal", None)
                        if _ts_hrm is not None:
                            _ts_metrics["ns.maturity"] = float(
                                getattr(_ts_hrm, "maturity", 0.0) or 0.0)
                    except Exception:
                        pass
                _ts_bank = state_refs.get("_shm_reader_bank")
                if _ts_bank is not None:
                    def _ts_put(_name, _d, _key):
                        try:
                            _v = (_d or {}).get(_key)
                            if isinstance(_v, bool):
                                _ts_metrics[_name] = 1.0 if _v else 0.0
                            elif isinstance(_v, (int, float)):
                                _ts_metrics[_name] = float(_v)
                        except Exception:
                            pass
                    try:
                        _m = _ts_bank.read_memory_state()
                        _ts_put("memory.mempool", _m, "mempool_size")
                        _ts_put("memory.persistent", _m, "persistent_count")
                        _ts_put("memory.learning_velocity", _m, "learning_velocity")
                        _ts_put("memory.kg_nodes", _m, "kg_node_count")
                    except Exception:
                        pass
                    try:
                        _ts_put("sovereignty.ratio", _ts_bank.read_expression_state(), "sovereignty_ratio")
                    except Exception:
                        pass
                    try:
                        _mb = _ts_bank.read_metabolism_state()
                        _ts_put("metabolic.balance_pct", _mb, "balance_pct")
                        _ts_put("metabolic.social_gravity", _mb, "social_gravity_score")
                    except Exception:
                        pass
                    try:
                        _bd = _ts_bank.read_body_state()
                        _ts_put("metabolic.sol_balance", _bd, "sol_balance")
                        _ts_put("body.health", _bd, "body_health")
                    except Exception:
                        pass
                    try:
                        _ts_put("life_force.total", _ts_bank.read_life_force_state(), "total")
                    except Exception:
                        pass
                    try:
                        _cg = _ts_bank.read_cgn_engine_state()
                        _ts_put("cgn.groundings", _cg, "total_groundings")
                        _ts_put("cgn.avg_reward", _cg, "avg_reward")
                        _ts_put("cgn.consolidations", _cg, "consolidations")
                    except Exception:
                        pass
                    try:
                        _lg = _ts_bank.read_language_state()
                        _ts_put("vocab.total", _lg, "vocab_total")
                        _ts_put("vocab.producible", _lg, "vocab_producible")
                    except Exception:
                        pass
                    try:
                        _sr = _ts_bank.read_self_reflection_state()
                        _sr_stats = _sr.get("stats") if isinstance(_sr, dict) else None
                        if isinstance(_sr_stats, dict):
                            _ts_put("selfref.introspections", _sr_stats, "total_introspections")
                            _ts_put("selfref.predictions", _sr_stats, "total_predictions")
                            _ts_put("selfref.observed_chains", _sr_stats, "observed_chains")
                            _ts_put("selfref.prediction_accuracy", _sr_stats, "prediction_accuracy_ema")
                    except Exception:
                        pass
                # `chi.total` alias — IDepthTab queries the dotted name; the
                # base dict already records `chi_total` (underscore) consumed
                # by other charts. Record both so each consumer resolves.
                if "chi_total" in _ts_metrics:
                    _ts_metrics["chi.total"] = _ts_metrics["chi_total"]
                _ts_record(_ts_metrics)
        except Exception as _err:
            _log_driver_err("timeseries_store.record", _err)

    mini_registry = state_refs.get("mini_registry")
    if mini_registry is not None and not _epoch_is_dreaming:
        try:
            _mri_tick = getattr(mini_registry, "tick_all", None)
            if callable(_mri_tick):
                _mri_ctx = {
                    "neuromod_levels": (
                        neuromod_reader() if neuromod_reader else {}),
                    "fatigue": float(_nn_exp_p) if "_nn_exp_p" in dir() else 0.3,
                }
                for _tier in ("body", "mind", "spirit"):
                    _mri_tick(_mri_ctx, _tier)
        except Exception as _err:
            _log_driver_err("mini_registry.tick_all", _err)

    interpreter = state_refs.get("interpreter")
    _ = interpreter  # parity-anchor; future commit wires concrete drivers

    # med_watchdog.check — per-epoch meditation cadence + alerts.
    med_watchdog = state_refs.get("med_watchdog")
    if med_watchdog is not None and epoch_id and epoch_id % 60 == 0:
        try:
            _mw_check = getattr(med_watchdog, "check", None)
            if callable(_mw_check):
                _mw_check()
        except Exception as _err:
            _log_driver_err("med_watchdog.check", _err)


    neuromod_reward_observer = state_refs.get("neuromod_reward_observer")
    if neuromod_reward_observer is not None:
        try:
            neuromod_reward_observer.tick()
        except Exception as _err:
            _log_driver_err("neuromod_reward_observer.tick", _err)

    _reasoning_pub = state_refs.get("_reasoning_state_publisher")
    if _reasoning_pub is not None:
        _reasoning_pub.publish(reasoning_engine)
    _meta_reasoning_pub = state_refs.get("_meta_reasoning_state_publisher")
    if _meta_reasoning_pub is not None:
        _meta_reasoning_pub.publish(
            meta_engine,
            nns=state_refs.get("neural_nervous_system"),
            pi_monitor=state_refs.get("pi_monitor"),
            neuromod_stats=state_refs.get("_last_neuromod_stats"))
    _msl_pub = state_refs.get("_msl_state_publisher")
    if _msl_pub is not None:
        _msl_pub.publish(state_refs.get("msl"))
    _msl_for_ctx = state_refs.get("msl")
    def _msl_ctx_diag(reason: str) -> None:
        _seen = state_refs.setdefault("_msl_ctx_diag_seen", set())
        if reason not in _seen:
            _seen.add(reason)
            logger.warning(
                "[CognitiveWorker] MSL context[20] slot NOT published — %s "
                "(agno DECIDE reads zeros for the 20-D MSL block until fixed)",
                reason)
    if _msl_for_ctx is None:
        _msl_ctx_diag("state_refs['msl'] is None")
    else:
        try:
            _lo = getattr(_msl_for_ctx, "_last_output", None)
            if _lo is None:
                _msl_ctx_diag("msl._last_output is None (tick returned early — "
                              "buffer not ready / tick not run this epoch)")
            elif not isinstance(_lo, dict):
                _msl_ctx_diag(f"msl._last_output is {type(_lo).__name__}, not dict")
            _ctx = _lo.get("distilled_context") if isinstance(_lo, dict) else None
            if _lo is not None and isinstance(_lo, dict) and _ctx is None:
                _msl_ctx_diag("_last_output lacks 'distilled_context' key")
            if _ctx is not None:
                from titan_hcl.synthesis.outer_meta_policy import (
                    OUTER_MSL_CONTEXT_STATE_SPEC, msl_context_to_fixed)
                _ctx_writer = state_refs.get("_msl_context_writer")
                if _ctx_writer is None:
                    from titan_hcl.core.state_registry import (
                        StateRegistryWriter, ensure_shm_root, resolve_titan_id)
                    _ctx_writer = StateRegistryWriter(
                        OUTER_MSL_CONTEXT_STATE_SPEC,
                        ensure_shm_root(resolve_titan_id()))
                    state_refs["_msl_context_writer"] = _ctx_writer
                    logger.info(
                        "[CognitiveWorker] outer_msl_context_state.bin writer attached (full MSL context[20] for the agno DECIDE path, "
                        "O(1) read)")
                _ctx_writer.write(msl_context_to_fixed(_ctx))
        except Exception as _msl_ctx_err:
            _msl_ctx_diag(f"publish raised: {_msl_ctx_err!r}")
            logger.debug(
                "[CognitiveWorker] msl_context publish soft-fail: %s",
                _msl_ctx_err, exc_info=True)
    _conscage_pub = state_refs.get("_consciousness_age_publisher")
    if _conscage_pub is not None:
        _conscage_pub.publish(consciousness)


def _persist_engine_state(state_refs: dict) -> None:
    """Persist all cognitive engine state to disk ( atomic-write)."""
    reasoning_engine = state_refs.get("reasoning_engine")
    pi_monitor = state_refs.get("pi_monitor")
    neural_nervous_system = state_refs.get("neural_nervous_system")
    meta_engine = state_refs.get("meta_engine")
    coordinator = state_refs.get("coordinator")
    intuition_convergence = state_refs.get("intuition_convergence")
    msl = state_refs.get("msl")
    meta_service = state_refs.get("_meta_service")

    for engine, name_, method in (
        (reasoning_engine, "reasoning_engine", "save_all"),
        (pi_monitor, "pi_monitor", "_save_state"),
        (neural_nervous_system, "neural_nervous_system", "save_all"),
        (meta_engine, "meta_engine", "save_all"),
        (intuition_convergence, "intuition_convergence", "save_state"),
        # MSL loaded at boot via msl.load_all() but was absent from this persist
        # list → its mutations were lost on respawn (AUDIT secondary). Added.
        (msl, "msl", "save_all"),
        (meta_service, "_meta_service", "save_all"),
    ):
        if engine is None:
            continue
        fn = getattr(engine, method, None)
        if not callable(fn):
            continue
        try:
            fn()
        except Exception as _err:
            logger.warning(
                "[CognitiveWorker] persist %s.%s failed: %s",
                name_, method, _err)

    # Coordinator's dreaming engine also has its own persist path.
    if coordinator is not None:
        dreaming = getattr(coordinator, "dreaming", None) or getattr(
            coordinator, "dreaming_engine", None)
        if dreaming is not None:
            persist = getattr(dreaming, "_persist", None) or getattr(
                dreaming, "save_state", None)
            if callable(persist):
                try:
                    persist()
                except Exception as _err:
                    logger.warning(
                        "[CognitiveWorker] persist dreaming failed: %s", _err)


def _load_toml_section(section: str) -> dict:
    """Load a single top-level config section from the SHM slot."""
    try:
        from titan_hcl.params import get_params
        return get_params(section)
    except Exception:
        return {}


def _merge_per_titan_dna(section: str, titan_id: str) -> dict:
    """Load a flat DNA section + apply its per-Titan override sub-table."""
    raw = _load_toml_section(section)
    if not isinstance(raw, dict):
        return {}
    base = {k: v for k, v in raw.items() if not isinstance(v, dict)}
    override = raw.get(titan_id, {}) or {}
    return {**base, **override}




def _heartbeat_loop(recv_queue, send_queue, name: str, *, flag_off: bool) -> None:
    """Heartbeat-only loop for the l0_rust_enabled=false defensive branch."""
    last_heartbeat_ts = 0.0
    while True:
        now = time.time()
        if now - last_heartbeat_ts >= _HEARTBEAT_INTERVAL_S:
            _send_heartbeat(send_queue, name, extra={"flag_off_noop": flag_off})
            last_heartbeat_ts = now
        try:
            msg = recv_queue.get(timeout=_POLL_INTERVAL_S)
        except Empty:
            continue
        except Exception:
            continue
        msg_type = msg.get("type") if isinstance(msg, dict) else None
        if msg_type == bus.MODULE_PROBE_REQUEST and _STATE_WRITER is not None:
            try:
                from titan_hcl.core.probe_dispatcher import (
                    handle_module_probe_request,
                )
                handle_module_probe_request(
                    msg, probe_fn=None, send_queue=send_queue,
                    module_name=name, state_writer=_STATE_WRITER,
                )
            except Exception as _phb_err:  # noqa: BLE001
                logger.warning(
                    "[CognitiveWorker] Phase 11 probe handler (flag_off) "
                    "raised: %s", _phb_err)
            continue
        if msg_type == bus.MODULE_SHUTDOWN:
            logger.info("[CognitiveWorker] Shutdown received (flag_off branch)")
            return


def _send_heartbeat(send_queue, name: str, extra: dict | None = None) -> None:
    """Emit MODULE_HEARTBEAT to guardian_HCL with current RSS."""
    try:
        import resource
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        rss_mb = 0.0
    payload = {"alive": True, "ts": time.time(), "rss_mb": round(rss_mb, 1),
               "chunk": "8E"}
    if extra:
        payload.update(extra)
    _send_msg(send_queue, bus.MODULE_HEARTBEAT, name, "guardian", payload)
    if _STATE_WRITER is not None:
        try:
            # During boot we still refresh last_heartbeat (state stays
            # "starting" until _WORKER_READY flips); republishes current state.
            _STATE_WRITER.heartbeat()
        except Exception:
            pass


def _send_msg(send_queue, msg_type: str, src: str, dst: str, payload: dict,
              rid=None) -> None:
    """Best-effort enqueue helper — never raises (heartbeat path)."""
    try:
        msg = {"type": msg_type, "src": src, "dst": dst, "payload": payload,
               "ts": time.time()}
        if rid is not None:
            msg["rid"] = rid
        send_queue.put(msg)
    except Exception:
        pass
