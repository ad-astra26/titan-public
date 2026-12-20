"""CGN Cognitive Kernel Worker — Guardian-supervised process."""

import logging
import os
import sys
import threading
import time
from queue import Empty
from titan_hcl.utils.silent_swallow import swallow_warn
from titan_hcl import bus
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev

logger = logging.getLogger(__name__)


from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)
from titan_hcl.params import load_titan_params

_WORKER_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace


CODE_AUTHORITATIVE_CONSUMERS = frozenset({
    "reasoning",
    "self_model",
    "coding",
    "reasoning_strategy",
    "emotional",
    "language",
    "social",
    "knowledge",
    "meta",
    # Inner↔Outer Felt-Teaching Bridge — the felt_teaching_worker consumer
    # Pre-registered below + self-registers
    # via CGN_REGISTER; listed here so it is code-authoritative (no schema-drift warn).
    "felt_teaching",
})


_HAOV_DEST_MAP = {
    "language": "language",
    "knowledge": "knowledge",
    "emotional": "emot_cgn",
}


def _local_haov_verify(cgn, tracker, consumer, reward=None):
    """Verify a tracker's active HAOV test IN-PROCESS when no live bus verifier applies. Returns True if handled here
    (caller must NOT emit a bus verify).
    """
    at = tracker._active_test
    if not at or not isinstance(at, dict):
        return False
    h = at.get("hypothesis")
    if h is None:
        return False
    if getattr(h, "source", "") == "soar_impasse":
        imp_type = ""
        if isinstance(getattr(h, "action_context", None), dict):
            imp_type = h.action_context.get("impasse_type", "")
        if not imp_type and "_impasse_" in getattr(h, "rule", ""):
            imp_type = h.rule.split("_impasse_", 1)[1]
        _confirmed, reward = cgn.verify_impasse_resolution(consumer, imp_type)
        tracker.verify(getattr(h, "action_context", {}), {}, reward)
        return True
    if consumer in _HAOV_DEST_MAP:
        return False  # live specialist verifier — caller routes via bus
    # Concept-grounding hypothesis, no specialist verifier → reward-based local.
    if reward is None:
        tracker.abandon_test()
        return True
    tracker.verify(getattr(h, "action_context", {}), {}, float(reward))
    return True


def _run_haov_pump(cgn, send_queue, name, stuck_timeout_s):
    """periodic HAOV test pump."""
    expired = 0
    attempted = 0
    sent = 0
    now = time.time()
    for consumer_name, tracker in cgn._haov_trackers.items():
        try:
            # 1. Expire stuck active_test
            at = tracker._active_test
            if at and isinstance(at, dict) and at.get("ts"):
                if now - float(at["ts"]) > stuck_timeout_s:
                    tracker._active_test = None
                    expired += 1

            # 2. Attempt a new test
            attempted += 1
            test_ctx = tracker.select_test({"available_actions": []})
            if not test_ctx:
                continue

            if _local_haov_verify(cgn, tracker, consumer_name):
                continue

            # 3. Concept-grounding hypothesis → route to a LIVE specialist verifier.
            dest = _HAOV_DEST_MAP.get(consumer_name)
            if dest is None:
                continue  # no specialist verifier; local path handles these
            if tracker._active_test is not None:
                tracker._active_test["ts"] = now

            if consumer_name == "knowledge":
                _has_topic = bool(
                    isinstance(test_ctx, dict) and
                    (test_ctx.get("topic") or test_ctx.get("concept")))
                if not _has_topic:
                    logger.debug(
                        "[CGNWorker] HAOV verify skipped for knowledge: no topic/concept in test_ctx — hypothesis lacks topic field "
                        "(plan follow-up needed)")
                    continue

            _send_msg(send_queue, bus.CGN_HAOV_VERIFY_REQ, name, dest, {
                "consumer": consumer_name,
                "test_ctx": test_ctx,
                "obs_before": {},  # no outcome context — pump-driven
                "hypothesis": (
                    tracker._active_test["hypothesis"].rule
                    if tracker._active_test else ""),
            })
            sent += 1
        except Exception as _pump_err:
            logger.debug(
                "[CGNWorker] HAOV pump error for '%s': %s",
                consumer_name, _pump_err)
    return (expired, attempted, sent)


@with_error_envelope(module_name="cgn", subsystem="entry", severity=_phase11_sev.FATAL)
def cgn_worker_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """Main loop for the CGN Cognitive Kernel process."""
    # module-level readiness flag reset on
    # every entry (fork-mode re-entries inherit parent's True; spawn-mode
    # re-spawns get fresh False; explicit reset covers both).
    global _WORKER_READY, _BOOT_DEADLINE
    _WORKER_READY = False
    _BOOT_DEADLINE = boot_deadline_from_now()

    project_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    logger.info("[CGNWorker] Initializing Cognitive Kernel...")
    init_start = time.time()

    _state_writer = None
    try:
        from titan_hcl.core.module_state import (
            BootPriority,
            ModuleStateWriter,
        )
        _state_writer = ModuleStateWriter(
            module_name="cgn",
            layer="L2",
            boot_priority=BootPriority.OPTIONAL_POST_BOOT,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[CGNWorker] Phase 11 ModuleStateWriter init failed "
            "(continuing on legacy path): %s", _sw_err)

    # ── Load CGN ────────────────────────────────────────────────────────
    from titan_hcl.logic.cgn import (
        ConceptGroundingNetwork, CGNConsumerConfig, CGNTransition)
    from titan_hcl.logic.cgn_shm_protocol import ShmWeightWriter

    state_dir = config.get("state_dir", "data/cgn")
    db_path = config.get("db_path", "data/inner_memory.db")
    shm_path = config.get("shm_path", "/dev/shm/cgn_live_weights.bin")

    haov_config = {}
    try:
        import json as _hc_json
        _params = load_titan_params()
        _haov_raw = _params.get("cgn", {}).get("haov", {})
        # Base config: all non-dict values from [cgn.haov]
        haov_config = {k: v for k, v in _haov_raw.items()
                       if not isinstance(v, dict)}
        # Per-Titan overrides: merge from [cgn.haov.profiles.{titan_id}]
        _tid_path = os.path.join(project_root, "data", "titan_identity.json")
        if os.path.exists(_tid_path):
            with open(_tid_path) as _tid_f:
                _titan_id = _hc_json.load(_tid_f).get("titan_id", "T1")
        else:
            _titan_id = "T1"
        _profiles = _haov_raw.get("profiles", {})
        _titan_profile = _profiles.get(_titan_id, {})
        haov_config.update(_titan_profile)
        logger.info("[CGNWorker] HAOV config for %s: %s", _titan_id, haov_config)
    except Exception as _hc_err:
        logger.info("[CGNWorker] Using default HAOV config: %s", _hc_err)

    causal_generator_config: dict = {}
    try:
        _cg_cfg = config.get("causal_generator", {}) or {}
        causal_generator_config = {
            "enabled": bool(_cg_cfg.get("enabled", False)),
            "defaults": {
                "window_size": int(_cg_cfg.get("window_size", 30)),
                "min_n": int(_cg_cfg.get("min_n", 5)),
                "magnitude_threshold": float(_cg_cfg.get("magnitude_threshold", 0.05)),
                "anti_pattern_enabled": bool(_cg_cfg.get("anti_pattern_enabled", True)),
                "staleness_decay_per_tick": float(
                    _cg_cfg.get("staleness_decay_per_tick", 0.999)),
                "stale_grace_ticks": int(
                    _cg_cfg.get("stale_grace_ticks", 30)),
            },
            "per_consumer": dict(_cg_cfg.get("per_consumer", {}) or {}),
        }
        logger.info(
            "[CGNWorker] Causal generator config: enabled=%s, defaults=%s, "
            "per_consumer=%s",
            causal_generator_config["enabled"],
            causal_generator_config["defaults"],
            sorted(causal_generator_config["per_consumer"].keys()),
        )
    except Exception as _cg_err:
        logger.info("[CGNWorker] Using default causal_generator config: %s", _cg_err)
        causal_generator_config = {"enabled": False}

    # Canonical IQL learner config.
    # Flag-default-false: legacy advantage-REINFORCE until soak-green.
    iql_config: dict = {}
    try:
        iql_config = {
            "enabled": bool(config.get("cgn_iql_enabled", False)),
            "tau": float(config.get("cgn_iql_tau", 0.7)),
            "beta": float(config.get("cgn_iql_beta", 3.0)),
            "adv_clip": float(config.get("cgn_iql_adv_clip", 100.0)),
            "polyak": float(config.get("cgn_iql_polyak", 0.005)),
            "gamma": float(config.get("cgn_iql_gamma", 0.99)),
        }
        logger.info("[CGNWorker] IQL learner: enabled=%s (tau=%.2f beta=%.2f "
                    "gamma=%.2f polyak=%.4f)", iql_config["enabled"],
                    iql_config["tau"], iql_config["beta"],
                    iql_config["gamma"], iql_config["polyak"])
    except Exception as _iq_err:
        logger.info("[CGNWorker] Using default (disabled) IQL config: %s", _iq_err)
        iql_config = {"enabled": False}

    cgn = ConceptGroundingNetwork(
        db_path=db_path, state_dir=state_dir, haov_config=haov_config,
        causal_generator_config=causal_generator_config,
        iql_config=iql_config)
    # _load_state() called in __init__

    # bus-INDEPENDENT save of the
    # CGN's learned IQL state on any shutdown (SIGTERM/control-group/PDEATHSIG).
    # _save_state is idempotent + atomic (also called periodically in-loop).
    from titan_hcl.core.worker_shutdown import register_shutdown_save
    register_shutdown_save(name, lambda: cgn._save_state())

    if "reasoning" not in cgn._consumers:
        cgn.register_consumer(CGNConsumerConfig(
            name="reasoning",
            feature_dims=30,
            action_dims=8,
            action_names=["explore", "exploit", "rotate", "flip",
                          "translate", "scale", "color_map", "compose"],
            reward_source="arc_episode_score",
            max_buffer_size=500,
            consolidation_priority=3,
        ))
        logger.info("[CGNWorker] Pre-registered 'reasoning' consumer for ARC")

    # ── Pre-register "self_model" consumer for Self-Reasoning ──
    if "self_model" not in cgn._consumers:
        cgn.register_consumer(CGNConsumerConfig(
            name="self_model",
            feature_dims=30,
            action_dims=6,
            action_names=["deepen_awareness", "predict_transition",
                          "compare_profile", "cross_reference",
                          "consolidate_identity", "kin_reflect"],
            reward_source="prediction_accuracy",
            max_buffer_size=500,
            consolidation_priority=2,
        ))
        logger.info("[CGNWorker] Pre-registered 'self_model' consumer for Self-Reasoning")

    # ── Pre-register "coding" consumer for Self-Directed Development ──
    if "coding" not in cgn._consumers:
        cgn.register_consumer(CGNConsumerConfig(
            name="coding",
            feature_dims=30,
            action_dims=6,
            action_names=["decompose", "abstract", "implement",
                          "test", "refactor", "compose"],
            reward_source="sandbox_execution_success",
            max_buffer_size=500,
            consolidation_priority=3,
        ))
        logger.info("[CGNWorker] Pre-registered 'coding' consumer for Self-Directed Development")

    if "reasoning_strategy" not in cgn._consumers:
        cgn.register_consumer(CGNConsumerConfig(
            name="reasoning_strategy",
            feature_dims=30,
            action_dims=1,
            action_names=["observe"],
            reward_source="reasoning_chain_outcome",
            max_buffer_size=500,
            consolidation_priority=2,
        ))
        logger.info("[CGNWorker] Pre-registered 'reasoning_strategy' consumer for plan α")

    if "emotional" not in cgn._consumers:
        cgn.register_consumer(CGNConsumerConfig(
            name="emotional",
            feature_dims=30,
            action_dims=9,
            action_names=[
                "FLOW", "IMPASSE_TENSION", "RESOLUTION",
                "PEACE", "CURIOSITY", "GRIEF", "WONDER", "LOVE",
                "MAKER_PRESENCE",
            ],
            # v1 uses chain terminal_reward as reward signal. True
            # emotional_coherence metric (e.g., 1 - variance(V_across_primitives))
            # is TUNING-EMOT-COHERENCE in TUNING_DATABASE.md, v1.6+.
            reward_source="terminal_reward",
            max_buffer_size=500,
            consolidation_priority=2,
        ))
        logger.info("[CGNWorker] Pre-registered 'emotional' consumer")

    if "language" not in cgn._consumers:
        cgn.register_consumer(CGNConsumerConfig(
            name="language",
            feature_dims=30,
            action_dims=8,
            action_names=["reinforce", "explore", "differentiate",
                          "consolidate", "associate", "dissociate",
                          "deepen", "stabilize"],
            reward_source="language_chain_outcome",
            max_buffer_size=500,
            consolidation_priority=2,
        ))
        logger.info("[CGNWorker] Pre-registered 'language' consumer (A5 cross-Titan symmetry)")

    if "social" not in cgn._consumers:
        cgn.register_consumer(CGNConsumerConfig(
            name="social",
            feature_dims=30,
            action_dims=6,
            action_names=["engage_warmly", "engage_cautiously",
                          "respond_briefly", "disengage",
                          "deepen_bond", "protect"],
            reward_source="engagement_reciprocity",
            max_buffer_size=500,
            consolidation_priority=2,
        ))
        logger.info("[CGNWorker] Pre-registered 'social' consumer (A5 cross-Titan symmetry)")

    if "felt_teaching" not in cgn._consumers:
        cgn.register_consumer(CGNConsumerConfig(
            name="felt_teaching",
            feature_dims=30,
            action_dims=8,
            action_names=["reinforce", "explore", "differentiate",
                          "consolidate", "associate", "dissociate",
                          "deepen", "stabilize"],
            reward_source="felt_grounding_evidence",
            max_buffer_size=500,
            consolidation_priority=2,
        ))
        logger.info("[CGNWorker] Pre-registered 'felt_teaching' consumer")

    try:
        disk_consumers = set(cgn._consumers.keys())
        unexpected = disk_consumers - CODE_AUTHORITATIVE_CONSUMERS
        missing_static = (
            CODE_AUTHORITATIVE_CONSUMERS
            - disk_consumers
            - {"knowledge", "meta"}  # Dynamic — registered later via CGN_REGISTER
        )
        if unexpected:
            logger.warning(
                "[CGNWorker] Consumer schema drift — on disk but NOT in CODE_AUTHORITATIVE_CONSUMERS manifest: %s. This is the "
                "pattern. Decide: add to manifest OR purge from disk via controlled reset.",
                sorted(unexpected))
        if missing_static:
            logger.warning(
                "[CGNWorker] Consumers in manifest expected statically but "
                "not yet registered: %s. This should not happen post-A5 "
                "boot — investigate pre-registration block above.",
                sorted(missing_static))
        logger.info(
            "[CGNWorker] Consumer manifest audit: %d registered, "
            "%d unexpected, %d expected-but-absent-static.",
            len(disk_consumers), len(unexpected), len(missing_static))
    except Exception as _audit_err:
        logger.warning("[CGNWorker] Consumer manifest audit failed: %s",
                       _audit_err)

    _cgn_titan_id = _titan_id  # resolved above from data/titan_identity.json
    _shm_arg = shm_path if shm_path != "/dev/shm/cgn_live_weights.bin" else None
    shm_writer = ShmWeightWriter(
        shm_path=_shm_arg, titan_id=_cgn_titan_id, config=config)
    _write_full_shm(cgn, shm_writer)
    logger.info("[CGNWorker] SHM weights written to %s (v=%d, sr=%s)",
                shm_writer._path, shm_writer.get_version(),
                shm_writer._use_stateregistry)

    # ── Stats ──────────────────────────────────────────────────────────
    _stats = {
        "transitions_received": 0,
        "outcomes_recorded": 0,
        "consolidations": 0,
        "shm_writes": 1,  # Initial write counts
        "impasses_detected": 0,
        "haov_verifications": 0,
    }
    _last_heartbeat = time.time()
    _heartbeat_interval = 5.0
    _last_cgn_stats_pub = 0.0
    _online_consolidation_counter = 0
    _online_consolidation_threshold = config.get(
        "online_consolidation_every", 50)
    cgn_beta_state_writer = None
    cgn_engine_state_publisher = None
    try:
        from titan_hcl.logic.cgn_engine_state_publisher import (
            CGNEngineStatePublisher,
        )
        from titan_hcl.core.state_registry import resolve_titan_id as _resolve_tid_cgn
        cgn_engine_state_publisher = CGNEngineStatePublisher(
            titan_id=_resolve_tid_cgn())
        logger.info(
            "[CGNWorker] cgn_engine_state publisher attached")
    except Exception as _err:
        logger.warning(
            "[CGNWorker] cgn_engine_state publisher init failed: %s — "
            "api_subprocess will read cold-boot stubs from cgn_engine_state",
            _err)

    HAOV_TEST_PUMP_INTERVAL_S = float(
        config.get("haov_test_pump_interval_s", 30.0))
    HAOV_ACTIVE_TEST_TIMEOUT_S = float(
        config.get("haov_active_test_timeout_s", 300.0))  # 5 min
    _last_haov_pump_ts = 0.0

    CAUSAL_DECAY_INTERVAL_S = float(
        config.get("causal_decay_interval_s", 60.0))
    _last_causal_decay_ts = 0.0

    _snapshot_counter = 0
    _snapshot_interval = int(config.get("vm_snapshot_every_n_transitions", 10))

    init_ms = (time.time() - init_start) * 1000
    logger.info("[CGNWorker] Ready in %.0fms (consumers=%s, buffer=%d, "
                "shm=%s)", init_ms,
                list(cgn._consumers.keys()),
                cgn._buffer.size(), shm_path)

    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
            logger.info(
                "[CGNWorker] SHM slot state=booted (awaiting MODULE_PROBE_REQUEST from titan_hcl)")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[CGNWorker] Phase 11 write_state(booted) failed: %s", _swb_err)

    # ── Main loop ──────────────────────────────────────────────────────
    # ── Microkernel — readiness/hibernate reporter ──
    from titan_hcl.core.readiness_reporter import trivial_reporter
    def _b1_save_state():
        return []
    _b1_reporter = trivial_reporter(
        worker_name=name, layer="L2", send_queue=send_queue,
        save_state_cb=_b1_save_state,
    )

    _LEXICON_EXPORT_INTERVAL_S = 300.0  # 5 minutes
    _last_lexicon_export = 0.0

    _STATE_CHECKPOINT_INTERVAL_S = 300.0  # 5 min
    _last_state_checkpoint = time.time()  # first checkpoint ~5min after boot
    _ckpt_thread = [None]                 # single-slot non-blocking writer

    def _maybe_export_lexicon_snapshot() -> None:
        nonlocal _last_lexicon_export
        now_ts = time.time()
        if now_ts - _last_lexicon_export < _LEXICON_EXPORT_INTERVAL_S:
            return
        _last_lexicon_export = now_ts
        try:
            from titan_hcl.cgn.lexicon_exporter import export_lexicon
            payload = export_lexicon()
            if payload is None:
                return
            _send_msg(send_queue, bus.CGN_LEXICON_UPDATED, name, "all", {
                "ts": payload.get("ts", now_ts),
                "lexicon_size": payload.get("lexicon_size", 0),
            })
            logger.debug(
                "[CGNWorker] cgn_lexicon_snapshot exported — size=%d",
                payload.get("lexicon_size", 0),
            )
        except Exception as e:
            logger.debug("[CGNWorker] lexicon export failed: %s", e)

    def _maybe_publish_cgn_stats() -> None:
        """Periodic (30s) publish of CGN_STATS_UPDATED + cgn_engine_state SHM."""
        nonlocal _last_cgn_stats_pub
        now = time.time()
        if now - _last_cgn_stats_pub < 30.0:
            return
        try:
            _cs = cgn.get_stats()
            _cs["worker"] = _stats
            try:
                _vm = cgn.get_vm_snapshot()
                if isinstance(_vm, dict):
                    _cs.setdefault("grounded_density",
                                   _vm.get("grounded_density", 0.0))
            except Exception:
                pass
            _send_msg(send_queue, bus.CGN_STATS_UPDATED, name, "all", _cs)
            if cgn_engine_state_publisher is not None:
                try:
                    cgn_engine_state_publisher.publish(cgn)
                except Exception as _ces_err:
                    logger.debug(
                        "[CGNWorker] cgn_engine_state periodic publish: %s",
                        _ces_err)
            _last_cgn_stats_pub = now
        except Exception as _csp_err:
            logger.debug("[CGNWorker] CGN_STATS_UPDATED publish: %s", _csp_err)

    def _maybe_checkpoint_state() -> None:
        """Periodic cgn_state.pt disk checkpoint (every _STATE_CHECKPOINT_INTERVAL_S). Called from BOTH the idle (Empty)
        path AND the message path so it fires regardless of inbound traffic (avoids the recv_queue_except_empty trap).
        This is the robust persistence guarantee: cgn survives an ungraceful (shm_pid_dead / SIGKILL) death losing at
        most one interval, rather than reverting to the last dream-consolidation snapshot.
        """
        nonlocal _last_state_checkpoint
        now_ts = time.time()
        if now_ts - _last_state_checkpoint < _STATE_CHECKPOINT_INTERVAL_S:
            return
        if _ckpt_thread[0] is not None and _ckpt_thread[0].is_alive():
            return  # prior checkpoint still writing — skip, retry next tick
        _last_state_checkpoint = now_ts

        def _do_ckpt():
            try:
                cgn._save_state()
            except Exception as _ckpt_err:  # noqa: BLE001
                logger.warning(
                    "[CGNWorker] periodic state checkpoint failed: %s",
                    _ckpt_err)
        _ckpt_thread[0] = threading.Thread(
            target=_do_ckpt, daemon=True, name="cgn-checkpoint")
        _ckpt_thread[0].start()

    while True:
        _now_pump = time.time()
        if _now_pump - _last_haov_pump_ts >= HAOV_TEST_PUMP_INTERVAL_S:
            _last_haov_pump_ts = _now_pump
            try:
                _exp, _att, _snt = _run_haov_pump(
                    cgn, send_queue, name, HAOV_ACTIVE_TEST_TIMEOUT_S)
                if _exp or _snt:
                    logger.info(
                        "[CGNWorker] HAOV pump: expired=%d attempted=%d sent=%d",
                        _exp, _att, _snt)
            except Exception as _pump_outer_err:
                logger.warning(
                    "[CGNWorker] HAOV pump outer error: %s", _pump_outer_err)

        # (v1) — staleness decay for causal-generator candidates.
        # No-op when cgn.causal_generator.enabled = false (cgn returns 0).
        if _now_pump - _last_causal_decay_ts >= CAUSAL_DECAY_INTERVAL_S:
            _last_causal_decay_ts = _now_pump
            try:
                _evicted = cgn.decay_stale_haov()
                if _evicted:
                    logger.info(
                        "[CGNWorker] causal decay: evicted=%d stale candidates",
                        _evicted)
            except Exception as _decay_err:
                logger.warning(
                    "[CGNWorker] causal decay outer error: %s", _decay_err)

        try:
            msg = recv_queue.get(timeout=_heartbeat_interval)
        except Empty:
            # Heartbeat on idle
            _send_heartbeat(send_queue, name)
            # SHM-slot heartbeat sidecar (guardian_hcl
            # staleness detector + observatory /v6/readiness consume this).
            # Suppressed until _WORKER_READY so slot stays starting/booted.
            if _state_writer is not None and _WORKER_READY:
                try:
                    _state_writer.heartbeat()
                except Exception:  # noqa: BLE001
                    pass
            _last_heartbeat = time.time()
            # Periodic stats publish ALSO on the idle path (
            # _maybe_publish_cgn_stats docstring; idle is the common case on a
            # low-traffic Titan, where the in-message-path block never ran).
            _maybe_publish_cgn_stats()
            _maybe_export_lexicon_snapshot()
            _maybe_checkpoint_state()
            continue

        msg_type = msg.get("type", "")
        payload = msg.get("payload", {})

        if msg_type == bus.MODULE_PROBE_REQUEST and _state_writer is not None:
            try:
                from titan_hcl.core.probe_dispatcher import (
                    handle_module_probe_request,
                )
                handle_module_probe_request(
                    msg,
                    probe_fn=None,
                    send_queue=send_queue,
                    module_name=name,
                    state_writer=_state_writer,
                )
            except Exception as _probe_err:  # noqa: BLE001
                logger.warning(
                    "[CGNWorker] MODULE_PROBE_REQUEST handler failed: %s",
                    _probe_err)
            continue

        # ── Heartbeat check ──
        now = time.time()
        if now - _last_heartbeat > _heartbeat_interval:
            _send_heartbeat(send_queue, name)
            if _state_writer is not None and shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE):
                try:
                    _state_writer.heartbeat()
                except Exception:  # noqa: BLE001
                    pass
            _last_heartbeat = now

        # CGN_STATS_UPDATED + cgn_engine_state periodic publish (30s) — also on
        # the message path (high-traffic case). See _maybe_publish_cgn_stats.
        _maybe_publish_cgn_stats()
        # fold-in: lexicon snapshot export on 5-min cadence
        _maybe_export_lexicon_snapshot()
        # CRITICAL persistence: periodic cgn_state.pt disk checkpoint
        _maybe_checkpoint_state()

        # ── CGN_TRANSITION — experience from any consumer ──────────
        if msg_type == "CGN_TRANSITION":
            try:
                _ptype = payload.get("type")
                if _ptype in ("outcome", "experience"):
                    if _ptype == "experience":
                        cgn.record_experience(
                            consumer=payload["consumer"],
                            concept_id=payload["concept_id"],
                            reward=payload["reward"],
                            action=payload.get("action", 0),
                            state=payload.get("state"),
                            action_params=payload.get("action_params"),
                            outcome_context=payload.get("outcome_context"),
                            metadata=payload.get("metadata", {}))
                    else:
                        # Delayed reward for an existing pending transition
                        cgn.record_outcome(
                            consumer=payload["consumer"],
                            concept_id=payload["concept_id"],
                            reward=payload["reward"],
                            outcome_context=payload.get("outcome_context"))
                    _stats["outcomes_recorded"] += 1

                    # Sigma micro-update happened inside record_outcome()
                    # Write updated V(s) to /dev/shm
                    if config.get("shm_write_on_every_outcome", True):
                        _write_incremental_shm(cgn, shm_writer)
                        _stats["shm_writes"] += 1

                    try:
                        for _mat in cgn.pop_matured_concepts():
                            _send_msg(send_queue, bus.CGN_CONCEPT_GROUNDED, name,
                                      "cognitive_worker", {
                                          "concept_id": _mat["concept_id"],
                                          "consumers": _mat["consumers"],
                                          "first_consumer": _mat["first_consumer"],
                                          "felt_centroid": cgn.concept_felt_centroid(
                                              _mat["concept_id"]),
                                      })
                            logger.info(
                                "[CGN] CGN_CONCEPT_GROUNDED — concept=%s consumers=%s",
                                _mat["concept_id"], _mat["consumers"])
                    except Exception as _cg_mat_err:
                        swallow_warn('[CGNWorker] CGN_CONCEPT_GROUNDED emit', _cg_mat_err,
                                     key="modules.cgn_worker.concept_grounded_emit",
                                     throttle=100)

                    # SOAR impasse check (every 10 outcomes)
                    if _stats["outcomes_recorded"] % 10 == 0:
                        _check_impasses(cgn, send_queue, name)

                    # HAOV: try to select and trigger a hypothesis test
                    _haov_consumer = payload["consumer"]
                    _haov_tracker = cgn._haov_trackers.get(_haov_consumer)
                    if _haov_tracker:
                        _test_ctx = _haov_tracker.select_test({
                            "available_actions": [],
                            "observation": payload.get("outcome_context", {}),
                        })
                        if _test_ctx:
                            # In-process verify first (impasse hypotheses + no-
                            # specialist consumers) — fixes F4 dead-routing.
                            if _local_haov_verify(
                                    cgn, _haov_tracker, _haov_consumer,
                                    reward=payload.get("reward")):
                                pass  # verified locally; no bus emit
                            else:
                                # Concept-grounding → live specialist verifier only.
                                _haov_dest = _HAOV_DEST_MAP.get(_haov_consumer)
                                if _haov_dest is not None:
                                    if _haov_tracker._active_test is not None:
                                        _haov_tracker._active_test["ts"] = time.time()
                                    _send_msg(send_queue, bus.CGN_HAOV_VERIFY_REQ,
                                              name, _haov_dest, {
                                        "consumer": _haov_consumer,
                                        "test_ctx": _test_ctx,
                                        "obs_before": payload.get("outcome_context", {}),
                                        "hypothesis": _haov_tracker._active_test[
                                            "hypothesis"].rule if _haov_tracker._active_test else "",
                                    })
                                    logger.debug("[CGNWorker] HAOV test → %s: %s",
                                                 _haov_dest, _test_ctx)
                else:
                    # New transition — buffer it
                    t = CGNTransition(
                        consumer=payload.get("consumer", "?"),
                        concept_id=payload.get("concept_id", "?"),
                        state=__import__("numpy").array(
                            payload.get("state", [0.0] * 30),
                            dtype=__import__("numpy").float32),
                        action=payload.get("action", 0),
                        action_params=__import__("numpy").array(
                            payload.get("action_params", [0.0] * 4),
                            dtype=__import__("numpy").float32),
                        reward=payload.get("reward", 0.0),
                        timestamp=payload.get("timestamp", time.time()),
                        epoch=payload.get("epoch", 0),
                        metadata=payload.get("metadata", {}),
                    )
                    cgn._buffer.add(t)
                    _stats["transitions_received"] += 1

                    # Online consolidation check
                    _online_consolidation_counter += 1
                    if (_online_consolidation_counter >=
                            _online_consolidation_threshold):
                        _online_consolidation_counter = 0
                        cgn.consolidate(dream_phase=False)
                        _write_incremental_shm(cgn, shm_writer)
                        _stats["shm_writes"] += 1

                _snapshot_counter += 1
                if _snapshot_counter >= _snapshot_interval:
                    _snapshot_counter = 0
                    try:
                        _snap = cgn.get_vm_snapshot()
                        _send_msg(send_queue, bus.CGN_STATE_SNAPSHOT,
                                  name, "cognitive_worker", _snap)
                    except Exception as _e:
                        swallow_warn('[CGNWorker] snapshot emit failed', _e,
                                     key="modules.cgn_worker.snapshot_emit_failed", throttle=100)
                    try:
                        if cgn_beta_state_writer is None:
                            from titan_hcl.core.state_registry import (
                                CGN_BETA_STATE, StateRegistryWriter,
                                ensure_shm_root, resolve_titan_id)
                            _titan_id_beta = resolve_titan_id()
                            cgn_beta_state_writer = StateRegistryWriter(
                                CGN_BETA_STATE,
                                ensure_shm_root(_titan_id_beta))
                            logger.info(
                                "[CGNWorker] cgn_beta_state.bin writer attached")
                        from titan_hcl.logic.emot_bundle_protocol import (
                            CGN_CONSUMERS as _CGN_CONSUMERS)
                        import numpy as _np_beta
                        _beta_vec = _np_beta.array(
                            [float(_snap.get(f"{c}_reward_ema", 0.5))
                             for c in _CGN_CONSUMERS],
                            dtype=_np_beta.float32)
                        cgn_beta_state_writer.write(_beta_vec)
                    except Exception as _e:
                        swallow_warn('[CGNWorker] cgn_beta_state write failed', _e,
                                     key="modules.cgn_worker.cgn_beta_state_write_failed", throttle=100)

                    # publish engine-level stats slot at same
                    # cadence as cgn_beta_state (per snapshot tick).
                    if cgn_engine_state_publisher is not None:
                        cgn_engine_state_publisher.publish(cgn)

            except Exception as e:
                logger.warning("[CGNWorker] CGN_TRANSITION error: %s", e)

        # ── CGN_REGISTER — new consumer registration ──────────────
        elif msg_type == "CGN_REGISTER":
            try:
                cfg = CGNConsumerConfig(
                    name=payload["name"],
                    feature_dims=payload.get("feature_dims", 30),
                    action_dims=payload.get("action_dims", 8),
                    action_names=payload.get("action_names", []),
                    reward_source=payload.get("reward_source", ""),
                    max_buffer_size=payload.get("max_buffer_size", 500),
                    consolidation_priority=payload.get(
                        "consolidation_priority", 5),
                )
                handle = cgn.register_consumer(cfg)
                _write_full_shm(cgn, shm_writer)
                logger.info("[CGNWorker] Registered consumer '%s' "
                            "(actions=%d)", handle, cfg.action_dims)
            except Exception as e:
                logger.warning("[CGNWorker] CGN_REGISTER error: %s", e)

        # ── CGN_CONSOLIDATE — dream phase full training ───────────
        elif msg_type == "CGN_CONSOLIDATE":
            try:
                logger.info("[CGNWorker] Dream consolidation starting...")
                t0 = time.time()
                stats = cgn.consolidate(dream_phase=True)
                cgn._save_state()
                _write_full_shm(cgn, shm_writer)
                _stats["consolidations"] += 1
                _stats["shm_writes"] += 1

                # Compute consumer affinity matrix (reward correlations)
                affinity = _compute_affinity_matrix(cgn)

                duration_ms = (time.time() - t0) * 1000
                logger.info("[CGNWorker] Consolidation #%d complete (%.0fms): "
                            "v_loss=%.4f consumers=%s affinity_pairs=%d",
                            _stats["consolidations"], duration_ms,
                            stats.get("v_loss", 0),
                            list(stats.get("consumers", {}).keys()),
                            len(affinity))

                # Broadcast to all consumers: weights updated
                _send_msg(send_queue, bus.CGN_WEIGHTS_MAJOR, name, "all", {
                    "consolidation": _stats["consolidations"],
                    "v_loss": stats.get("v_loss", 0),
                    "consumers": {
                        k: v.get("q_loss", 0) if isinstance(v, dict) else 0
                        for k, v in stats.get("consumers", {}).items()
                    },
                    "shm_version": shm_writer.get_version(),
                    "affinity_matrix": affinity,
                })
                # TimeChain: dream consolidation → procedural fork
                send_queue.put({"type": bus.TIMECHAIN_COMMIT, "src": name,
                    "dst": "timechain", "ts": time.time(), "payload": {
                    "fork": "procedural", "thought_type": "procedural",
                    "source": "cgn_dream_consolidation",
                    "content": {
                        "consolidation_num": _stats["consolidations"],
                        "v_loss": round(stats.get("v_loss", 0), 6),
                        "consumers": list(stats.get("consumers", {}).keys()),
                        "buffer_size": stats.get("buffer_used", 0),
                        "affinity_pairs": len(affinity),
                    },
                    "significance": 0.5, "novelty": 0.3,
                    "coherence": 0.8,
                    "tags": ["dream_consolidation", "cgn", "iql"],
                    "neuromods": {}, "chi_available": 0.5,
                    "attention": 0.5, "i_confidence": 0.5,
                    "chi_coherence": 0.3,
                }})
            except Exception as e:
                logger.error("[CGNWorker] Consolidation error: %s", e)

        # ── CGN_SURPRISE — cross-consumer surprise event ──────────
        elif msg_type == "CGN_SURPRISE":
            try:
                cgn.record_surprise(
                    consumer=payload.get("consumer", "?"),
                    concept_id=payload.get("concept_id", "?"),
                    magnitude=payload.get("magnitude", 0.0),
                    context=payload.get("context"))
            except Exception as e:
                swallow_warn('[CGNWorker] Surprise error', e,
                             key="modules.cgn_worker.surprise_error", throttle=100)

        # ── CGN_HAOV_VERIFY_RSP — verification from consumer ─────
        elif msg_type == bus.CGN_HAOV_VERIFY_RSP:
            try:
                consumer = payload["consumer"]
                tracker = cgn._haov_trackers.get(consumer)
                if tracker and payload.get("test_ctx"):
                    tracker.verify(
                        payload["test_ctx"],
                        payload.get("obs_after", {}),
                        payload.get("reward", 0.0))
                    _stats["haov_verifications"] += 1
                    # Sigma micro-update for verified hypothesis
                    _write_incremental_shm(cgn, shm_writer)
                    # TimeChain: HAOV hypothesis verified → procedural fork
                    _tc_hypothesis = payload.get("hypothesis", "")
                    _tc_reward = payload.get("reward", 0.0)
                    _tc_confirmed = _tc_reward > 0
                    send_queue.put({"type": bus.TIMECHAIN_COMMIT, "src": name,
                        "dst": "timechain", "ts": time.time(), "payload": {
                        "fork": "procedural", "thought_type": "procedural",
                        "source": "haov_verification",
                        "content": {"consumer": consumer,
                            "hypothesis": str(_tc_hypothesis)[:200],
                            "reward": round(_tc_reward, 4),
                            "confirmed": _tc_confirmed,
                            "test_ctx": str(payload.get("test_ctx", ""))[:100]},
                        "significance": 0.7 if _tc_confirmed else 0.4,
                        "novelty": 0.6, "coherence": 0.7,
                        "tags": [consumer, "haov",
                                 "confirmed" if _tc_confirmed else "falsified"],
                        "neuromods": {},
                        "chi_available": 0.5, "attention": 0.5,
                        "i_confidence": 0.5, "chi_coherence": 0.3,
                    }})
            except Exception as e:
                swallow_warn('[CGNWorker] HAOV verify error', e,
                             key="modules.cgn_worker.haov_verify_error", throttle=100)

        elif msg_type == bus.CGN_HAOV_RULE_APPLIED:
            try:
                _src = payload.get("source_consumer") or payload.get("consumer")
                _tracker = cgn._haov_trackers.get(_src) if _src else None
                if _tracker is not None:
                    _n = max(1, int(payload.get("count", 1) or 1))
                    _new_total = _tracker.mark_used_for_action(_n)
                    _stats["haov_rules_applied"] = (
                        _stats.get("haov_rules_applied", 0) + _n)
                    _write_incremental_shm(cgn, shm_writer)
                    logger.info(
                        "[CGNWorker] HAOV rule APPLIED — source=%s by=%s "
                        "used_for_action=%d (rule=%s)", _src,
                        payload.get("applying_consumer", "?"), _new_total,
                        str(payload.get("rule", ""))[:60])
                else:
                    logger.debug(
                        "[CGNWorker] CGN_HAOV_RULE_APPLIED for unknown source "
                        "consumer=%s — dropped", _src)
            except Exception as e:
                swallow_warn('[CGNWorker] HAOV rule-applied error', e,
                             key="modules.cgn_worker.haov_rule_applied_error", throttle=100)

        elif msg_type == bus.CGN_MODEL_CORROBORATION:
            try:
                _consumer = str(payload.get("consumer", "") or "")
                _tracker = cgn._haov_trackers.get(_consumer) if _consumer else None
                _strength = float(payload.get("strength", 0.0) or 0.0)
                if _tracker is not None and _strength > 0.0:
                    _rules = [str(r) for r in (payload.get("rules") or []) if r]
                    _hit = sum(1 for _r in _rules if _tracker.corroborate(_r, _strength))
                    if _hit:
                        _stats["haov_corroborations"] = (
                            _stats.get("haov_corroborations", 0) + _hit)
                        _write_incremental_shm(cgn, shm_writer)
                        logger.info(
                            "[CGNWorker] cross-substrate corroboration — consumer=%s "
                            "rules_hit=%d/%d strength=%.3f", _consumer, _hit,
                            len(_rules), _strength)
                else:
                    logger.debug(
                        "[CGNWorker] CGN_MODEL_CORROBORATION unknown consumer=%s or "
                        "zero strength — dropped", _consumer)
            except Exception as e:
                swallow_warn('[CGNWorker] model-corroboration error', e,
                             key="modules.cgn_worker.model_corroboration_error", throttle=100)

        elif msg_type == bus.CGN_INFERENCE_REQ:
            try:
                result = cgn.infer_social_action(
                    __import__("titan_hcl.logic.cgn",
                               fromlist=["SensoryContext"]).SensoryContext(
                        neuromods=payload.get("neuromods", {}),
                        epoch=payload.get("epoch", 0)),
                    user_features=payload.get("user_features"))
                _send_response(send_queue, name, msg.get("src", ""),
                               result, msg.get("rid"))
            except Exception as e:
                swallow_warn('[CGNWorker] Inference error', e,
                             key="modules.cgn_worker.inference_error", throttle=100)

        # ── CGN_KNOWLEDGE_REQ — route to knowledge worker ─────────
        elif msg_type == bus.CGN_KNOWLEDGE_REQ:
            # Forward to knowledge worker (when it exists)
            _send_msg(send_queue, bus.CGN_KNOWLEDGE_REQ, name,
                      "knowledge", payload)

        # ── QUERY — stats and diagnostics ─────────────────────────
        elif msg_type == bus.QUERY:
            from titan_hcl.core.profiler import handle_memory_profile_query
            if handle_memory_profile_query(msg, send_queue, name):
                continue
            action = payload.get("action", "")
            if action == "get_stats":
                cgn_stats = cgn.get_stats()
                cgn_stats["worker"] = _stats
                cgn_stats["shm_version"] = shm_writer.get_version()
                cgn_stats["affinity_matrix"] = _compute_affinity_matrix(cgn)
                _send_response(send_queue, name, msg.get("src", ""),
                               cgn_stats, msg.get("rid"))
            elif action == "get_cross_insights":
                consumer = payload.get("consumer", "")
                insights = cgn.get_cross_insights(consumer)
                _send_msg(send_queue, bus.QUERY_RESPONSE, name,
                          msg.get("src", ""),
                          {"action": "get_cross_insights",
                           "consumer": consumer, "insights": insights},
                          msg.get("rid"))

        # ── MODULE_SHUTDOWN ───────────────────────────────────────
        # ── Microkernel — shadow swap dispatch ────
        if _b1_reporter.handles(msg_type):
            _b1_reporter.handle(msg)
            if _b1_reporter.should_exit():
                break
            continue

        # ── Microkernel — supervision-transfer dispatch ──
        from titan_hcl.core import worker_swap_handler as _swap
        if _swap.maybe_dispatch_swap_msg(msg):
            continue

        elif msg_type == bus.SAVE_NOW:
            _save_rid = (payload or {}).get("request_id")
            _save_t0 = time.time()
            _save_ok, _save_errs = True, 0
            try:
                cgn._save_state()
                _write_full_shm(cgn, shm_writer)
            except Exception as _save_now_err:  # noqa: BLE001
                _save_ok, _save_errs = False, 1
                logger.warning(
                    "[CGNWorker] SAVE_NOW checkpoint failed: %s", _save_now_err)
            try:
                _send_msg(send_queue, bus.SAVE_DONE, name, "guardian", {
                    "module": name, "request_id": _save_rid,
                    "saved": _save_ok, "errors": _save_errs,
                    "duration_ms": int((time.time() - _save_t0) * 1000),
                })
            except Exception:  # noqa: BLE001
                pass
            continue

        elif msg_type == bus.MODULE_SHUTDOWN:
            logger.info("[CGNWorker] Shutdown requested: %s",
                        payload.get("reason", "?"))
            # Final save before exit
            try:
                cgn._save_state()
                _write_full_shm(cgn, shm_writer)
                logger.info("[CGNWorker] Final state saved")
            except Exception as _swallow_exc:
                swallow_warn('[modules.cgn_worker] cgn_worker_main: cgn._save_state()', _swallow_exc,
                             key='modules.cgn_worker.cgn_worker_main.line645', throttle=100)
            break


# ── Helpers ────────────────────────────────────────────────────────────

def _serialize_verified_action_rules(cgn, top_k: int = 8) -> bytes:
    """pack each consumer's verified, ACTION-BEARING HAOV rules (confidence > 0.5, an action in action_context) into
    the SHM weights `extra` blob so the consumer process can apply them as a bounded prior on its learned policy.
    Impasse/concept-only rules (no ``action``) are excluded — those still flow via the C2/C3 text channel. Compact
    msgpack {consumer: [[action_idx, conf, predicted_magnitude, rule_name], ...]}; top-K per consumer by
    conf·magnitude. Returns b"" if nothing qualifies.
    """
    try:
        import msgpack
        out: dict = {}
        for name, tracker in getattr(cgn, "_haov_trackers", {}).items():
            rules = []
            for h in getattr(tracker, "_verified_rules", []):
                ac = h.action_context or {}
                if h.confidence > 0.5 and "action" in ac:
                    rules.append([int(ac["action"]),
                                  round(float(h.confidence), 4),
                                  round(float(h.predicted_magnitude), 4),
                                  str(h.rule)])
            if rules:
                rules.sort(key=lambda r: r[1] * r[2], reverse=True)
                out[name] = rules[:top_k]
        return msgpack.packb(out, use_bin_type=True) if out else b""
    except Exception as e:
        swallow_warn('[CGNWorker] verified-rule serialize failed', e,
                     key="modules.cgn_worker.verified_rule_serialize_failed", throttle=100)
        return b""


def _write_full_shm(cgn, shm_writer):
    """Write complete weight snapshot to /dev/shm."""
    try:
        consumer_nets = {
            name: net.state_dict()
            for name, net in cgn._action_nets.items()
        }
        shm_writer.write_full(
            cgn._value_net.state_dict(),
            consumer_nets,
            extra=_serialize_verified_action_rules(cgn))
    except Exception as e:
        swallow_warn('[CGNWorker] SHM write failed', e,
                     key="modules.cgn_worker.shm_write_failed", throttle=100)


def _write_incremental_shm(cgn, shm_writer):
    """Write V(s) + consumer nets to /dev/shm (same as full for now)."""
    _write_full_shm(cgn, shm_writer)


def _compute_affinity_matrix(cgn) -> dict:
    """Compute consumer affinity matrix from reward correlations."""
    affinity = {}
    consumers = list(cgn._consumers.keys())
    if len(consumers) < 2:
        return affinity

    # Collect reward timeseries per consumer
    reward_series = {}
    for c in consumers:
        transitions = cgn._buffer.get_consumer_transitions(c, max_count=100)
        rewarded = [t.reward for t in transitions if t.reward != 0.0]
        if len(rewarded) >= 5:
            reward_series[c] = rewarded

    # Compute pairwise correlation
    for i, c1 in enumerate(consumers):
        for c2 in consumers[i + 1:]:
            if c1 not in reward_series or c2 not in reward_series:
                continue
            r1 = reward_series[c1]
            r2 = reward_series[c2]
            # Align to same length (truncate to shorter)
            min_len = min(len(r1), len(r2))
            if min_len < 5:
                continue
            r1 = r1[:min_len]
            r2 = r2[:min_len]
            # Pearson correlation (manual — avoid numpy dependency)
            mean1 = sum(r1) / len(r1)
            mean2 = sum(r2) / len(r2)
            cov = sum((a - mean1) * (b - mean2) for a, b in zip(r1, r2))
            std1 = (sum((a - mean1) ** 2 for a in r1)) ** 0.5
            std2 = (sum((b - mean2) ** 2 for b in r2)) ** 0.5
            if std1 > 0 and std2 > 0:
                corr = round(cov / (std1 * std2), 3)
            else:
                corr = 0.0
            affinity[f"{c1}:{c2}"] = corr

    if affinity:
        # Persist to telemetry
        try:
            import json
            entry = {
                "type": "affinity_matrix",
                "ts": time.time(),
                "pairs": affinity,
            }
            with open("./data/cgn/affinity_history.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as _swallow_exc:
            swallow_warn('[modules.cgn_worker] _compute_affinity_matrix: import json', _swallow_exc,
                         key='modules.cgn_worker._compute_affinity_matrix.line735', throttle=100)

    return affinity


def _check_impasses(cgn, send_queue, name):
    """Run SOAR impasse detection for all consumers."""
    for consumer_name in cgn._consumers:
        try:
            impasse = cgn.detect_impasse(consumer_name)
            if impasse and float(impasse.get("severity", 0.0) or 0.0) <= 0.0:
                logger.debug(
                    "[CGNWorker] Impasse %s %s suppressed at emission "
                    "(sev=0.00 — every transition cleared the liveness bar); "
                    "detection unchanged",
                    consumer_name, impasse.get("type"))
                continue
            if impasse:
                # INTENTIONAL_BROADCAST: dst=all telemetry consumed by
                # frontend WebSocket (/v4/events stream). I-004 verified.
                _send_msg(send_queue, "CGN_IMPASSE", name, "all", impasse)
                logger.info("[CGNWorker] Impasse detected: %s %s (sev=%.2f)",
                            consumer_name, impasse.get("type"),
                            impasse.get("severity", 0))
                if consumer_name == "knowledge":
                    try:
                        from titan_hcl.bus import emit_meta_cgn_signal
                        _p9_sev = float(impasse.get("severity", 0.5))
                        _p9_type = str(impasse.get("type", "stuck"))
                        _p9_sent = emit_meta_cgn_signal(
                            send_queue,
                            src="knowledge",
                            consumer="knowledge",
                            event_type="impasse_resolved",
                            intensity=min(1.0, max(0.1, _p9_sev)),
                            domain=_p9_type,
                            reason=f"SOAR impasse on knowledge path: {_p9_type} (severity={_p9_sev:.2f}) "
                                   f"— HAOV subgoal hypothesis generated",
                        )
                        if _p9_sent:
                            logger.info(
                                "[META-CGN] knowledge.impasse_resolved EMIT — type=%s severity=%.2f",
                                _p9_type, _p9_sev)
                        else:
                            logger.warning(
                                "[META-CGN] Producer #9 knowledge.impasse_resolved DROPPED by bus "
                                "— type=%s severity=%.2f (rate-gate or queue-full)",
                                _p9_type, _p9_sev)
                        from titan_hcl.bus import emit_experience_record
                        emit_experience_record(
                            send_queue, "knowledge",
                            domain="knowledge",
                            action_taken=f"impasse:{_p9_type}",
                            outcome_score=min(1.0, max(0.5, _p9_sev)),
                            context={"type": _p9_type, "severity": _p9_sev,
                                     "impasse_resolved": True,
                                     "source": "impasse_resolved"},
                            coalesce_key="knowledge:impasse",
                        )
                    except Exception as _p9_err:
                        logger.warning(
                            "[META-CGN] Producer #9 knowledge.impasse_resolved emit FAILED "
                            "— type=%s err=%s (signal missed)",
                            impasse.get("type", "?"), _p9_err)
        except Exception as _swallow_exc:
            swallow_warn('[modules.cgn_worker] _check_impasses: impasse = cgn.detect_impasse(consumer_name)', _swallow_exc,
                         key='modules.cgn_worker._check_impasses.line789', throttle=100)


def _send_msg(send_queue, msg_type, src, dst, payload, rid=None):
    try:
        send_queue.put_nowait({
            "type": msg_type, "src": src, "dst": dst,
            "ts": time.time(), "rid": rid, "payload": payload,
        })
    except Exception:
        from titan_hcl.bus import record_send_drop
        record_send_drop(src, dst, msg_type)


def _send_response(send_queue, src, dst, payload, rid):
    _send_msg(send_queue, bus.RESPONSE, src, dst, payload, rid)


_last_hb_ts: float = 0.0


def _send_heartbeat(send_queue, name):
    global _last_hb_ts
    now = time.time()
    if now - _last_hb_ts < 3.0:
        return
    _last_hb_ts = now
    try:
        import psutil
        rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        rss_mb = 0
    _send_msg(send_queue, bus.MODULE_HEARTBEAT, name, "guardian",
              {"rss_mb": round(rss_mb, 1)})
