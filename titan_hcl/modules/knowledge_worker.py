"""Knowledge Worker — Guardian-supervised CGN consumer for knowledge acquisition."""

import asyncio
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from queue import Empty
from titan_hcl import bus
from titan_hcl.synthesis.outer_memory_writer import (
    OuterMemoryEvent,
    OuterMemoryWriter,
)
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev

logger = logging.getLogger(__name__)


from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)

_WORKER_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace


# ── Knowledge concepts table schema ──────────────────────────────────

_KNOWLEDGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge_concepts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    felt_tensor TEXT DEFAULT '[]',
    confidence REAL DEFAULT 0.0,
    source TEXT DEFAULT 'unknown',
    source_url TEXT,
    summary TEXT,
    encounter_count INTEGER DEFAULT 1,
    times_used INTEGER DEFAULT 0,
    quality_score REAL DEFAULT 0.0,
    associations TEXT DEFAULT '[]',
    neuromod_at_acquisition TEXT DEFAULT '{}',
    requesting_consumer TEXT,
    created_at REAL NOT NULL,
    last_used_at REAL,
    UNIQUE(topic)
);
CREATE INDEX IF NOT EXISTS idx_knowledge_topic ON knowledge_concepts(topic);
CREATE INDEX IF NOT EXISTS idx_knowledge_conf ON knowledge_concepts(confidence DESC);
"""

# ── Quality gate heuristic thresholds ────────────────────────────────

_MIN_SUMMARY_LENGTH = 30       # Reject trivially short distillations
_MIN_KEYWORD_OVERLAP = 0.15    # At least 15% of query words in summary
_MAX_SUMMARY_LENGTH = 3000     # Reject overly long (likely garbage)


@with_error_envelope(module_name="knowledge", subsystem="entry", severity=_phase11_sev.FATAL)
def knowledge_worker_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """Main loop for the Knowledge Worker process."""
    global _WORKER_READY, _BOOT_DEADLINE
    _WORKER_READY = False
    _BOOT_DEADLINE = boot_deadline_from_now()

    project_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    logger.info("[KnowledgeWorker] Initializing Knowledge Gatherer...")
    init_start = time.time()

    _state_writer = None
    try:
        from titan_hcl.core.module_state import (
            BootPriority,
            ModuleStateWriter,
        )
        _state_writer = ModuleStateWriter(
            module_name=name,
            layer="L3",
            boot_priority=BootPriority.OPTIONAL_POST_BOOT,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[KnowledgeWorker] Phase 11 ModuleStateWriter init failed: %s",
            _sw_err)

    # ── Database setup (auto-migration) ────────────────────────────────
    db_path = config.get("db_path", "data/inner_memory.db")
    _ensure_schema(db_path)

    # ── CGN consumer client (for policy inference) ─────────────────────
    from titan_hcl.logic.cgn_consumer_client import CGNConsumerClient
    cgn_client = CGNConsumerClient(
        "knowledge", send_queue=send_queue, module_name=name,
        state_dir=config.get("cgn_state_dir", "data/cgn"),
        shm_path=config.get("shm_path", "/dev/shm/cgn_live_weights.bin"))

    # ── Register "knowledge" consumer with CGN Worker ──────────────────
    _send_msg(send_queue, "CGN_REGISTER", name, "cgn", {
        "name": "knowledge",
        "feature_dims": 30,
        "action_dims": 6,
        "action_names": [
            "recall_internal",
            "research_shallow",
            "research_deep",
            "consolidate",
            "distribute",
            "defer",
        ],
        "reward_source": "downstream_usage",
        "max_buffer_size": 500,
        "consolidation_priority": 2,
    })

    # ── Stealth Sage researcher (async) ────────────────────────────────
    sage = None
    sage_config = _build_sage_config(config)
    try:
        from titan_hcl.logic.sage.researcher import StealthSageResearcher
        sage = StealthSageResearcher(sage_config)
        # Wire Ollama Cloud for distillation
        _wire_ollama_cloud(sage, config)
        logger.info("[KnowledgeWorker] Stealth Sage initialized "
                    "(searxng=%s)", sage._searxng_host)
    except Exception as e:
        logger.warning("[KnowledgeWorker] Stealth Sage init failed: %s "
                       "(internal recall only)", e)

    # ── Async event loop for Sage research (runs in thread) ────────────
    _async_loop = asyncio.new_event_loop()
    _async_thread = threading.Thread(
        target=_async_loop.run_forever, daemon=True, name="knowledge-async")
    _async_thread.start()

    from titan_hcl.logic.knowledge_cache import KnowledgeCache
    from titan_hcl.logic.knowledge_dispatcher import (
        dispatch_sync, DispatchResult)
    from titan_hcl.logic.knowledge_health import HealthTracker
    from titan_hcl.logic.knowledge_router import (
        QueryType, classify_query)
    from titan_hcl.logic.knowledge_routing_learner import RoutingLearner
    _cache_path = config.get("search_cache_path", "data/search_cache.db")
    _cache_size_cap = int(config.get("search_cache_size_cap", 10_000))
    _knowledge_cache = KnowledgeCache(
        db_path=_cache_path, size_cap=_cache_size_cap)
    _health_path = config.get(
        "pipeline_health_path", "data/knowledge_pipeline_health.json")
    _decision_log_path = config.get(
        "pipeline_decision_log_path",
        "data/logs/knowledge_router_decisions.jsonl")
    _budgets_cfg = dict(config.get("budgets", {})) if config.get("budgets") else {}
    # budgets are stored as MB in config; HealthTracker wants bytes
    _budgets_bytes = {k: int(v) * 1024 * 1024 for k, v in _budgets_cfg.items()
                      if isinstance(v, (int, float))}
    _telegram_alerts_enabled = bool(
        config.get("telegram_alerts_enabled", True))

    def _kp_alert_callback(_kind: str, _backend: str, _ctx: dict) -> None:
        try:
            _evt_type = {
                "budget_warning": "SEARCH_PIPELINE_BUDGET_WARNING",
                "budget_exceeded": "SEARCH_PIPELINE_BUDGET_EXCEEDED",
                "circuit_open": "SEARCH_PIPELINE_DEGRADED",
            }.get(_kind, "SEARCH_PIPELINE_ALERT")
            _send_msg(send_queue, _evt_type, name, "core", {
                "kind": _kind, "backend": _backend, **_ctx,
            })
        except Exception as _bus_err:
            logger.debug("[KnowledgePipeline] alert bus publish: %s", _bus_err)
        # Telegram via maker_notify (dedup at-most-daily per class) — KP-7
        # kill-switch: [knowledge_pipeline].telegram_alerts_enabled = false
        # mutes Telegram without suppressing the bus event.
        if not _telegram_alerts_enabled:
            return
        try:
            from titan_hcl.utils.maker_notify import notify_maker
            _titan_id = config.get("titan_id",
                                   os.environ.get("TITAN_ID", "T?"))
            _pct = _ctx.get("pct", 0.0)
            _bytes_mb = _ctx.get("bytes_consumed", 0) / (1024 * 1024)
            _budget_mb = _ctx.get("budget_bytes", 0) / (1024 * 1024)
            if _kind == "budget_warning":
                _txt = (f"⚠ *Search pipeline* backend `{_backend}` at "
                        f"{_pct:.0f}% of daily budget "
                        f"({_bytes_mb:.1f}MB / {_budget_mb:.0f}MB). "
                        f"Will hard-stop at 100%.")
                notify_maker(f"search_budget_warn_{_backend}", _titan_id, _txt)
            elif _kind == "budget_exceeded":
                _txt = (f"🚨 *Search pipeline* backend `{_backend}` "
                        f"BUDGET EXCEEDED — {_bytes_mb:.1f}MB used, "
                        f"pipeline blocked until reset. "
                        f"POST /v4/search-pipeline/budget-reset to override.")
                notify_maker(f"search_budget_exceed_{_backend}", _titan_id,
                             _txt, force=False)
            elif _kind == "circuit_open":
                _txt = (f"⚠ *Search pipeline* backend `{_backend}` circuit "
                        f"OPENED — {_ctx.get('consecutive_errors', 0)} "
                        f"consecutive errors (last: "
                        f"`{_ctx.get('last_error_type', '?')}`). "
                        f"Auto-probe in 5 min.")
                notify_maker(f"search_circuit_{_backend}", _titan_id, _txt)
        except Exception as _tg_err:
            logger.debug(
                "[KnowledgePipeline] Telegram notify failed: %s", _tg_err)

    _health = HealthTracker(
        health_path=_health_path,
        decision_log_path=_decision_log_path,
        budgets=_budgets_bytes,
        on_alert=_kp_alert_callback,
    )
    def _kp_routing_event_callback(_kind: str, _ctx: dict) -> None:
        try:
            _evt_type = {
                "chain_reordered": "SEARCH_PIPELINE_CHAIN_REORDERED",
            }.get(_kind, "SEARCH_PIPELINE_LEARNER_EVENT")
            # INTENTIONAL_BROADCAST: observability-only; observatory + arch_map
            # subscribe. Payload includes static/reordered chains + demoted list.
            _send_msg(send_queue, _evt_type, name, "core", {
                "kind": _kind, **_ctx,
            })
        except Exception as _re_err:
            logger.debug(
                "[KnowledgePipeline] routing event publish: %s", _re_err)

    _routing_learner = RoutingLearner(
        db_path=config.get("routing_stats_path",
                            "data/knowledge_routing_stats.db"),
        window_days=int(config.get("routing_learner_window_days", 7)),
        min_samples=int(config.get("routing_learner_min_samples", 10)),
        demote_threshold=float(config.get(
            "routing_learner_demote_threshold", 0.10)),
        enabled=bool(config.get("routing_learner_enabled", True)),
        on_event=_kp_routing_event_callback,
    )
    _dispatch_inflight: dict = {}

    # ── Stats ──────────────────────────────────────────────────────────
    _stats = {
        "requests_received": 0,
        "internal_recalls": 0,
        "external_researches": 0,
        "concepts_grounded": 0,
        "quality_rejected": 0,
        "deferred": 0,
        "cache_hits": 0,                    # from router cache, not Stage A
        "rejected_internal_names": 0,       # from router.INTERNAL_REJECTED
        "backend_attempts": {},             # {backend_name: int} per-session
    }
    _last_heartbeat = time.time()
    _heartbeat_interval = 5.0

    _p10_edge_detector = None
    try:
        from titan_hcl.logic.meta_cgn import EdgeDetector as _P10EdgeDet
        _p10_edge_detector = _P10EdgeDet()
        _p10_primed = 0
        try:
            _p10_conn = sqlite3.connect(db_path, timeout=5.0)
            for _p10_row in _p10_conn.execute(
                    "SELECT topic FROM knowledge_concepts"):
                _p10_edge_detector._seen.add(str(_p10_row[0]))
                _p10_primed += 1
            _p10_conn.close()
        except Exception as _p10_prime_err:
            logger.debug("[META-CGN] Producer #10 prime query: %s", _p10_prime_err)
        logger.info(
            "[META-CGN] Producer #10 EdgeDetector primed (%d topics already grounded)",
            _p10_primed)
    except Exception as _p10_init_err:
        logger.warning(
            "[META-CGN] Producer #10 EdgeDetector init failed: %s — "
            "knowledge.concept_grounded will not emit", _p10_init_err)


    # ── Background heartbeat thread (keeps Guardian alive during long Sage research) ──
    _hb_stop = threading.Event()

    def _heartbeat_loop():
        while not _hb_stop.is_set():
            _send_heartbeat(send_queue, name)
            # SHM heartbeat once worker is ready.
            if _state_writer is not None and shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE):
                try:
                    _state_writer.heartbeat()
                except Exception:  # noqa: BLE001 — never crash the heartbeat
                    pass
            _hb_stop.wait(15.0)

    _hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True,
                                  name="knowledge-heartbeat")
    _hb_thread.start()

    init_ms = (time.time() - init_start) * 1000
    logger.info("[KnowledgeWorker] Ready in %.0fms (sage=%s, db=%s)",
                init_ms, "OK" if sage else "DISABLED", db_path)

    # ── — slot transition: starting → booted ──
    # (legacy boot-signal bus emit deleted per / no-shim policy)
    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[KnowledgeWorker] Phase 11 write_state(booted) failed: %s",
                _swb_err)

    _kn_meta_pending: dict = {}  # request_id → (t_sent, topic, pre_conf)
    try:
        from titan_hcl.logic.meta_service_client import (
            register_response_handler as _kn_register_mrh,
        )

        def _kn_meta_response_handler(payload: dict) -> None:
            req_id = payload.get("request_id", "")
            failure = payload.get("failure_mode")
            if failure:
                logger.info(
                    "[KnMeta] response req_id=%s failure=%s "
                    "(dry-run expected)", req_id[:8], failure)
            else:
                insight = payload.get("insight") or {}
                # Resolver insight may be a list/str (e.g. recall_context returns
                # a list of recalled items); only dicts carry suggested_action.
                if not isinstance(insight, dict):
                    insight = {}
                logger.info(
                    "[KnMeta] response req_id=%s sugg=%s",
                    req_id[:8],
                    insight.get("suggested_action") if insight else None)
            _kn_meta_pending.pop(req_id, None)

        _kn_register_mrh("knowledge", _kn_meta_response_handler)
        logger.info("[KnowledgeWorker] F-phase meta response handler registered")
    except Exception as _knh_err:
        logger.warning(
            "[KnowledgeWorker] Meta response handler registration: %s",
            _knh_err)

    # ── Main loop ──────────────────────────────────────────────────────
    # ── Microkernel — readiness/hibernate reporter ──
    from titan_hcl.core.readiness_reporter import trivial_reporter
    def _b1_save_state():
        return []
    _b1_reporter = trivial_reporter(
        worker_name=name, layer="L3", send_queue=send_queue,
        save_state_cb=_b1_save_state,
    )

    while True:
        try:
            msg = recv_queue.get(timeout=_heartbeat_interval)
        except Empty:
            _send_heartbeat(send_queue, name)
            _last_heartbeat = time.time()
            continue

        msg_type = msg.get("type", "")
        payload = msg.get("payload", {})

        # ── — MODULE_PROBE_REQUEST handler ──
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
                    "[KnowledgeWorker] MODULE_PROBE_REQUEST handler failed: %s",
                    _probe_err)
            continue

        # Heartbeat
        now = time.time()
        if now - _last_heartbeat > _heartbeat_interval:
            _send_heartbeat(send_queue, name)
            _last_heartbeat = now

        # ── CGN_KNOWLEDGE_REQ — knowledge gap request ─────────────
        if msg_type == bus.CGN_KNOWLEDGE_REQ:
            # Heartbeat immediately — this handler can take 30s+
            _send_heartbeat(send_queue, name)
            _last_heartbeat = time.time()
            try:
                # P8 compat: accept both "topic" and "query" (META-CGN emits query)
                topic = (payload.get("topic") or payload.get("query")
                         or "").strip()
                requestor = payload.get("requestor", msg.get("src", "?"))
                urgency = float(payload.get("urgency", 0.5))
                neuromods = payload.get("neuromods", {})
                # P8 I-: correlate responses to pending requests via request_id
                _request_id = str(payload.get("request_id", ""))

                if not topic:
                    logger.debug("[KnowledgeWorker] Empty topic, skipping")
                    continue

                _qt = classify_query(topic)
                if _qt == QueryType.INTERNAL_REJECTED:
                    logger.warning(
                        "[KnowledgeWorker] Rejected internal-name query: '%s' "
                        "(requestor=%s) — Titan-internal names not searchable "
                        "externally.", topic[:60], requestor)
                    _stats["rejected_internal_names"] = (
                        _stats.get("rejected_internal_names", 0) + 1)
                    continue

                _stats["requests_received"] += 1
                logger.info("[KnowledgeWorker] Request: '%s' from %s "
                            "(urgency=%.2f, type=%s)", topic[:60], requestor,
                            urgency, _qt.value)

                # Internal recall (always first)
                internal = _search_internal(db_path, topic)

                if internal and internal[0]["confidence"] > 0.4:
                    # Known with decent confidence — distribute
                    _stats["internal_recalls"] += 1
                    _distribute(send_queue, name, requestor, topic,
                                internal[0], source="internal_recall",
                                request_id=_request_id)
                    _send_transition(send_queue, name, cgn_client,
                                     topic, 0, neuromods,
                                     reward=float(internal[0]["confidence"]))
                    logger.info("[KnowledgeWorker] Internal recall: '%s' "
                                "(conf=%.2f)", topic[:40],
                                internal[0]["confidence"])
                    continue

                # CGN policy decides action
                action_result = {}
                try:
                    action_result = cgn_client.infer_action(
                        sensory_ctx={
                            "neuromods": neuromods,
                            "epoch": payload.get("epoch", 0),
                        },
                        features={
                            "topic_novelty": 1.0 - (
                                internal[0]["confidence"]
                                if internal else 0.0),
                            "urgency": urgency,
                        })
                except Exception:
                    pass  # New consumer, no weights yet

                action_name = action_result.get("action_name", "research_shallow")
                action_idx = action_result.get("action_index", 1)

                _kn_req_id = ""
                try:
                    from titan_hcl.logic.meta_service_client import (
                        send_meta_request as _kn_send,
                    )
                    from titan_hcl.logic.meta_consumer_contexts import (
                        build_knowledge_meta_context_30d as _kn_ctx,
                    )
                    _kn_pre_conf = (internal[0]["confidence"]
                                    if internal else 0.0)
                    _kn_req_id = _kn_send(
                        consumer_id="knowledge",
                        question_type="formulate_strategy",
                        context_vector=_kn_ctx(
                            topic=topic,
                            confidence={"internal": _kn_pre_conf},
                            urgency=urgency,
                            neuromods=neuromods),
                        time_budget_ms=3000,
                        constraints={
                            "confidence_threshold": 0.3,
                            "allow_timechain_query": True,
                        },
                        payload_snippet=f"topic={topic[:40]} action={action_name}",
                        send_queue=send_queue, src=name)
                    _kn_meta_pending[_kn_req_id] = (
                        time.time(), topic[:40], _kn_pre_conf)
                except Exception as _kn_err:
                    logger.debug("[KnMeta] pre-research request skipped: %s",
                                 _kn_err)

                if action_name == "defer":
                    _stats["deferred"] += 1
                    logger.info("[KnowledgeWorker] Deferred: '%s'",
                                topic[:40])
                    _send_transition(send_queue, name, cgn_client,
                                     topic, 5, neuromods, reward=0.0)
                    continue

                if action_name in ("research_shallow", "research_deep"):
                    _stats["external_researches"] += 1
                    _send_heartbeat(send_queue, name)
                    try:
                        dispatch_res: DispatchResult = dispatch_sync(
                            topic=topic,
                            async_loop=_async_loop,
                            cache=_knowledge_cache,
                            sage=sage,
                            timeout=45.0,
                            timeout_per_backend=10.0,
                            inflight=_dispatch_inflight,
                            health=_health,
                            learner=_routing_learner,
                            requestor=requestor,
                        )
                    except Exception as _disp_err:
                        logger.warning("[KnowledgeWorker] Dispatch error: %s",
                                       _disp_err)
                        dispatch_res = None

                    # Track per-backend attempt telemetry (feeds KP-4 health)
                    if dispatch_res is not None:
                        for _bk, _outcome in dispatch_res.attempts:
                            _stats["backend_attempts"][_bk] = (
                                _stats["backend_attempts"].get(_bk, 0) + 1)
                        if dispatch_res.cache_hit:
                            _stats["cache_hits"] += 1

                    # Translate DispatchResult → legacy (findings, source) form
                    findings = ""
                    _source_backend = "dispatcher"
                    if (dispatch_res is not None
                            and dispatch_res.result is not None
                            and dispatch_res.result.success):
                        findings = dispatch_res.result.raw_text
                        _source_backend = dispatch_res.backend_used or "dispatcher"

                    if findings:
                        # Heartbeat after research completes
                        _send_heartbeat(send_queue, name)
                        _last_heartbeat = time.time()

                        summary = findings

                        # Quality gate
                        quality = _quality_score(topic, summary)
                        if quality < 0.3:
                            _stats["quality_rejected"] += 1
                            logger.info("[KnowledgeWorker] Quality rejected "
                                        "'%s' (score=%.2f, backend=%s)",
                                        topic[:40], quality, _source_backend)
                            _send_transition(
                                send_queue, name, cgn_client,
                                topic, action_idx, neuromods,
                                reward=-0.05, quality=quality)
                            continue

                        # Ground as concept — `source` field records the
                        # actual backend used so downstream analytics see
                        # wiktionary/wikipedia_direct/searxng_* distinctly.
                        concept = _ground_concept(
                            db_path, topic, summary, quality,
                            source=_source_backend,
                            requestor=requestor,
                            neuromods=neuromods)
                        _stats["concepts_grounded"] += 1
                        # KP-8 — feed quality back to routing learner so
                        # reputation reflects real downstream-usable signal.
                        if (_source_backend
                                and _source_backend != "dispatcher"
                                and dispatch_res is not None):
                            _routing_learner.record_quality(
                                dispatch_res.query_type,
                                _source_backend, quality)

                        try:
                            if _p10_edge_detector is not None and \
                                    _p10_edge_detector.observe_first_time(str(topic)):
                                from titan_hcl.bus import emit_meta_cgn_signal
                                _p10_sent = emit_meta_cgn_signal(
                                    send_queue,
                                    src="knowledge",
                                    consumer="knowledge",
                                    event_type="concept_grounded",
                                    intensity=min(1.0, max(0.1, float(quality))),
                                    domain=str(topic)[:40],
                                    reason=f"first grounding of topic '{topic}' "
                                           f"(quality={quality:.2f}, requestor={requestor})",
                                )
                                try:
                                    from titan_hcl.logic.meta_service_client import (
                                        send_meta_request as _kn_mrq)
                                    from titan_hcl.logic.meta_consumer_contexts import (
                                        build_knowledge_meta_context_30d as _kn_mrq_ctx)
                                    _kn_mrq(
                                        consumer_id="knowledge",
                                        question_type="hypothesize_cause",
                                        context_vector=_kn_mrq_ctx(),
                                        time_budget_ms=2000,
                                        send_queue=send_queue,
                                        src="knowledge",
                                        grounding_payload={"concept_id": str(topic)[:128]},
                                        payload_snippet=f"know.concept_grounded:{str(topic)[:40]}",
                                    )
                                    logger.info(
                                        "knowledge.concept_grounded → META_REASON_REQUEST (concept=%s)", str(topic)[:40])
                                except Exception as _kn_mrq_err:
                                    logger.warning(
                                        "knowledge concept_grounded meta-request failed: %s", _kn_mrq_err)
                                if _p10_sent:
                                    logger.info(
                                        "[META-CGN] knowledge.concept_grounded EMIT — "
                                        "topic=%s quality=%.2f requestor=%s",
                                        topic, quality, requestor)
                                else:
                                    logger.warning(
                                        "[META-CGN] Producer #10 knowledge.concept_grounded DROPPED by bus "
                                        "— topic=%s (rate-gate or queue-full; signal missed)",
                                        topic)
                                from titan_hcl.bus import (
                                    emit_experience_record)
                                emit_experience_record(
                                    send_queue, "knowledge",
                                    domain="knowledge",
                                    action_taken=f"ground:{str(topic)[:60]}",
                                    outcome_score=min(1.0, max(0.0, float(quality))),
                                    context={"topic": str(topic)[:60],
                                             "requestor": str(requestor)[:40],
                                             "source": "concept_grounded"},
                                    coalesce_key="knowledge:ground",
                                )
                        except Exception as _p10_err:
                            logger.warning(
                                "[META-CGN] Producer #10 knowledge.concept_grounded emit FAILED "
                                "— topic=%s err=%s (signal missed)",
                                topic, _p10_err)

                        # Cache persistence is owned by knowledge_cache (KP-2),
                        # populated inside dispatch_sync above. No inline
                        # cache write needed here.

                        # ── CONCEPT RESONANCE CASCADE ──
                        # Immediate cross-consumer effects:
                        # 1. Distribute to requestor
                        _distribute(send_queue, name, requestor, topic,
                                    concept, source="external_research",
                                    request_id=_request_id)
                        # 2. Broadcast to language → priority teaching
                        if requestor != "language":
                            _distribute(send_queue, name, "language",
                                        topic, concept,
                                        source="knowledge_cascade")
                        # 3. CGN_SURPRISE → Sigma micro-update on V(s)
                        #    All consumers' value landscapes shift
                        _send_msg(send_queue, "CGN_SURPRISE", name,
                                  "cgn", {
                            "consumer": "knowledge",
                            "concept_id": topic[:50],
                            "magnitude": quality,
                            "context": {
                                "type": "knowledge_grounded",
                                "source": _source_backend,
                                "summary_len": len(summary),
                                "requestor": requestor,
                            },
                        })
                        # 4. Concept lifecycle: birth event
                        _log_concept_lifecycle(
                            send_queue, name, topic,
                            "grounded", quality, requestor)
                        # 5. TimeChain: knowledge acquired → declarative fork
                        # 0C: routed through the single canonical write path.
                        OuterMemoryWriter(send_queue, name).emit(OuterMemoryEvent(
                            fork="declarative", thought_type="declarative",
                            source="knowledge_research",
                            content={"topic": topic[:100],
                                "summary_len": len(summary),
                                "quality": round(quality, 3),
                                "search_source": _source_backend,
                                "requestor": requestor},
                            significance=quality,
                            novelty=0.9,
                            coherence=0.5,
                            tags=[t.strip() for t in topic.lower().split()[:3]] + ["knowledge"],
                            db_ref=f"knowledge_concepts:{topic[:50]}",
                            neuromods=neuromods or {},
                            chi_available=0.5, attention=0.5,
                            i_confidence=0.5, chi_coherence=0.3,
                        ))

                        # Positive transition (reward delayed from usage)
                        _send_transition(
                            send_queue, name, cgn_client,
                            topic, action_idx, neuromods,
                            reward=0.1, quality=quality)

                        logger.info("[KnowledgeWorker] Grounded '%s' "
                                    "(quality=%.2f, %d chars)",
                                    topic[:40], quality, len(summary))
                    else:
                        logger.info("[KnowledgeWorker] No findings for '%s'",
                                    topic[:40])
                        _send_transition(
                            send_queue, name, cgn_client,
                            topic, action_idx, neuromods,
                            reward=-0.02)

                elif action_name == "consolidate" and internal:
                    # Merge with existing — bump encounter count
                    _consolidate_existing(db_path, topic)
                    _stats["internal_recalls"] += 1
                    # The consolidate branch only has one _distribute call;
                    # request_id propagation handled at line-level below.
                    _distribute(send_queue, name, requestor, topic,
                                internal[0], source="consolidated",
                                request_id=_request_id)

                else:
                    _stats["external_researches"] += 1
                    _send_heartbeat(send_queue, name)
                    try:
                        dispatch_res = dispatch_sync(
                            topic=topic,
                            async_loop=_async_loop,
                            cache=_knowledge_cache,
                            sage=sage,
                            timeout=45.0,
                            timeout_per_backend=10.0,
                            inflight=_dispatch_inflight,
                            health=_health,
                            learner=_routing_learner,
                            requestor=requestor,
                        )
                    except Exception:
                        dispatch_res = None

                    if (dispatch_res is not None
                            and dispatch_res.result is not None
                            and dispatch_res.result.success):
                        # Track per-backend attempts + cache hits here too
                        for _bk, _outcome in dispatch_res.attempts:
                            _stats["backend_attempts"][_bk] = (
                                _stats["backend_attempts"].get(_bk, 0) + 1)
                        if dispatch_res.cache_hit:
                            _stats["cache_hits"] += 1
                        _source_backend = (
                            dispatch_res.backend_used or "dispatcher")
                        summary = dispatch_res.result.raw_text
                        quality = _quality_score(topic, summary)
                        if quality >= 0.3:
                            concept = _ground_concept(
                                db_path, topic, summary, quality,
                                source=_source_backend,
                                requestor=requestor,
                                neuromods=neuromods)
                            _stats["concepts_grounded"] += 1
                            # KP-8 — quality feedback into routing learner
                            if (_source_backend
                                    and _source_backend != "dispatcher"
                                    and dispatch_res is not None):
                                _routing_learner.record_quality(
                                    dispatch_res.query_type,
                                    _source_backend, quality)
                            # Resonance cascade (same as primary path)
                            _distribute(
                                send_queue, name, requestor, topic,
                                concept, source="external_research",
                                request_id=_request_id)
                            if requestor != "language":
                                _distribute(send_queue, name,
                                            "language", topic, concept,
                                            source="knowledge_cascade")
                            _send_msg(send_queue, "CGN_SURPRISE",
                                      name, "cgn", {
                                "consumer": "knowledge",
                                "concept_id": topic[:50],
                                "magnitude": quality,
                                "context": {
                                    "type": "knowledge_grounded",
                                    "source": _source_backend,
                                    "requestor": requestor,
                                },
                            })
                            _log_concept_lifecycle(
                                send_queue, name, topic,
                                "grounded", quality, requestor)
                            # TimeChain: fallback research → declarative
                            # 0C: routed through the single canonical write path.
                            OuterMemoryWriter(send_queue, name).emit(OuterMemoryEvent(
                                fork="declarative",
                                thought_type="declarative",
                                source="knowledge_research",
                                content={"topic": topic[:100],
                                    "quality": round(quality, 3),
                                    "search_source": _source_backend,
                                    "requestor": requestor},
                                significance=quality,
                                novelty=0.9, coherence=0.5,
                                tags=[t.strip() for t in topic.lower().split()[:3]] + ["knowledge"],
                                db_ref=f"knowledge_concepts:{topic[:50]}",
                                neuromods=neuromods or {},
                                chi_available=0.5, attention=0.5,
                                i_confidence=0.5, chi_coherence=0.3,
                            ))

                if _kn_req_id:
                    try:
                        from titan_hcl.logic.meta_service_client import (
                            send_meta_outcome as _kn_out,
                        )
                        _kn_out(
                            request_id=_kn_req_id,
                            consumer_id="knowledge",
                            outcome_reward=0.0,
                            actual_primitive_used=None,
                            context=f"session_2_dry action={action_name}",
                            send_queue=send_queue, src=name)
                        _kn_meta_pending.pop(_kn_req_id, None)
                    except Exception as _kn_out_err:
                        logger.debug(
                            "[KnMeta] outcome skipped: %s", _kn_out_err)

            except Exception as e:
                logger.warning("[KnowledgeWorker] Request error: %s", e)

        # ── META_REASON_RESPONSE (F-phase) ────────────────
        # Routed here per [meta_service_interface.consumer_home_worker]
        # knowledge = "knowledge".
        elif msg_type == bus.META_REASON_RESPONSE:
            try:
                from titan_hcl.logic.meta_service_client import (
                    dispatch_meta_response as _kn_dispatch,
                )
                _kn_dispatch(msg, logger_obj=logger)
            except Exception as _kn_disp_err:
                logger.warning(
                    "[KnMeta] response dispatch error: %s", _kn_disp_err)

        elif msg_type == bus.CGN_KNOWLEDGE_USAGE:
            try:
                topic = payload.get("topic", "")
                reward = float(payload.get("reward", 0.1))
                if topic:
                    _record_usage(db_path, topic)
                    _send_transition(send_queue, name, cgn_client,
                                     topic, 4, {}, reward=reward)
                    # KP-8 — usage is the strongest signal that a routing
                    # decision landed a useful concept. Look up the source
                    # backend that grounded this topic + feed the learner.
                    try:
                        _usage_source = ""
                        _usage_conn = sqlite3.connect(db_path, timeout=2.0)
                        _usage_row = _usage_conn.execute(
                            "SELECT source FROM knowledge_concepts "
                            "WHERE topic LIKE ? LIMIT 1",
                            (f"%{topic}%",)).fetchone()
                        _usage_conn.close()
                        if _usage_row and _usage_row[0]:
                            _usage_source = str(_usage_row[0])
                        if _usage_source and _usage_source != "dispatcher":
                            _qt_usage = classify_query(topic)
                            if _qt_usage != QueryType.INTERNAL_REJECTED:
                                _routing_learner.record_usage(
                                    _qt_usage, _usage_source)
                    except Exception as _lu_err:
                        logger.debug(
                            "[KnowledgeWorker] Learner usage update: %s",
                            _lu_err)
                    logger.info("[KnowledgeWorker] Usage reward: '%s' → %.2f",
                                topic[:40], reward)
            except Exception as e:
                logger.debug("[KnowledgeWorker] Usage error: %s", e)

        elif msg_type == bus.CGN_HAOV_VERIFY_REQ:
            try:
                _haov_p = msg.get("payload", {})
                _haov_consumer = _haov_p.get("consumer", "")
                if _haov_consumer == "knowledge":
                    _obs_b = _haov_p.get("obs_before", {})
                    _topic = _haov_p.get("test_ctx", {}).get("topic",
                             _haov_p.get("test_ctx", {}).get("concept", ""))
                    _conf_b = float(_obs_b.get("confidence", 0))
                    _usage_b = int(_obs_b.get("usage", 0))

                    # Query current state from DB
                    _conf_a = _conf_b
                    _usage_a = _usage_b
                    try:
                        import sqlite3 as _hv_sql
                        _hv_db = _hv_sql.connect(db_path, timeout=2.0)
                        _hv_db.execute("PRAGMA journal_mode=WAL")
                        if _topic:
                            _hv_row = _hv_db.execute(
                                "SELECT confidence, times_used FROM knowledge_concepts "
                                "WHERE topic = ? ORDER BY updated_at DESC LIMIT 1",
                                (_topic,)
                            ).fetchone()
                            if _hv_row:
                                _conf_a = float(_hv_row[0])
                                _usage_a = int(_hv_row[1])
                        _hv_db.close()
                    except Exception:
                        pass

                    _confirmed = (_conf_a > _conf_b + 0.05) or (_usage_a > _usage_b)
                    _error = abs(_conf_a - _conf_b)
                    _send_msg(send_queue, bus.CGN_HAOV_VERIFY_RSP, name, "cgn", {
                        "consumer": "knowledge",
                        "test_ctx": _haov_p.get("test_ctx"),
                        "obs_after": {"confidence": _conf_a, "usage": _usage_a},
                        "reward": min(1.0, _conf_a) if _confirmed else 0.0,
                        "confirmed": _confirmed,
                        "error": _error,
                    })
                    if _topic:
                        logger.info(
                            "[HAOV] Knowledge verify: topic='%s' conf %.3f→%.3f "
                            "usage %d→%d confirmed=%s",
                            _topic[:40], _conf_b, _conf_a,
                            _usage_b, _usage_a, _confirmed)
                    else:
                        logger.debug(
                            "[HAOV] Knowledge verify skipped: no topic in test_ctx (producer gap, plan pending)")
            except Exception as _haov_err:
                logger.debug("[HAOV] Knowledge verification error: %s", _haov_err)

        # ── QUERY — stats and diagnostics ─────────────────────────
        elif msg_type == bus.QUERY:
            from titan_hcl.core.profiler import handle_memory_profile_query
            if handle_memory_profile_query(msg, send_queue, name):
                continue
            action = payload.get("action", "")
            if action == "get_knowledge_stats":
                stats = _get_stats(db_path, _stats)
                _send_response(send_queue, name, msg.get("src", ""),
                               stats, msg.get("rid"))
            elif action == "knowledge_search":
                topic = payload.get("topic", "")
                results = _search_internal(db_path, topic)
                _send_response(send_queue, name, msg.get("src", ""),
                               {"results": results}, msg.get("rid"))

        # ── SEARCH_PIPELINE_BUDGET_RESET — Maker override (KP-5) ──
        elif msg_type == bus.SEARCH_PIPELINE_BUDGET_RESET:
            try:
                _rb_backend = (payload.get("backend") or "").strip() or None
                _health.reset_budget(_rb_backend)
                logger.info(
                    "[KnowledgeWorker] Budget reset by Maker (backend=%s)",
                    _rb_backend or "ALL")
            except Exception as _rb_err:
                logger.warning(
                    "[KnowledgeWorker] Budget reset error: %s", _rb_err)

        # ── CGN_WEIGHTS_MAJOR — weights updated (client auto-reloads from SHM)
        elif msg_type == bus.CGN_WEIGHTS_MAJOR:
            logger.debug("[KnowledgeWorker] Weights updated (v=%s)",
                         payload.get("shm_version", "?"))

        elif msg_type == bus.CGN_CROSS_INSIGHT:
            try:
                if cgn_client is not None:
                    cgn_client.note_incoming_cross_insight(
                        msg.get("payload", {}))
            except Exception as _ci_err:
                logger.debug("[KnowledgeWorker] cross-insight note error: %s",
                             _ci_err)

        elif msg_type == bus.KNOWLEDGE_QUERY_CONCEPT:
            try:
                topic = payload.get("topic", "")
                rid = msg.get("rid") or payload.get("rid", "")
                requestor = msg.get("src", "unknown")
                if topic:
                    rows = _search_internal(db_path, str(topic), max_results=1)
                    concept = rows[0] if rows else None
                else:
                    concept = None
                _send_response(send_queue, name, requestor,
                               {"concept": concept,
                                "confidence": (concept or {}).get(
                                    "confidence", 0.0) if concept else 0.0},
                               rid)
            except Exception as _kq_err:
                logger.debug("[KnowledgeWorker] KNOWLEDGE_QUERY_CONCEPT err: %s",
                             _kq_err)
        elif msg_type == bus.KNOWLEDGE_SEARCH:
            try:
                query = payload.get("query", "")
                rid = msg.get("rid") or payload.get("rid", "")
                requestor = msg.get("src", "unknown")
                max_r = int(payload.get("max_results", 5))
                rows = _search_internal(db_path, str(query),
                                         max_results=max(1, min(max_r, 20)))
                _send_response(send_queue, name, requestor,
                               {"results": rows}, rid)
            except Exception as _ks_err:
                logger.debug("[KnowledgeWorker] KNOWLEDGE_SEARCH err: %s",
                             _ks_err)
        elif msg_type == bus.KNOWLEDGE_CONCEPTS_FOR_PERSON:
            try:
                person_id = payload.get("person_id", "")
                rid = msg.get("rid") or payload.get("rid", "")
                requestor = msg.get("src", "unknown")
                limit = int(payload.get("limit", 5))
                # v1 heuristic: find concepts whose topic appears in the
                # person's felt_experiences. Walk events_teacher.db then
                # intersect with knowledge_concepts. Bounded to limit rows.
                concepts: list = []
                try:
                    ev_db = "data/events_teacher.db"
                    if os.path.exists(ev_db):
                        ev_conn = sqlite3.connect(
                            f"file:{ev_db}?mode=ro", uri=True, timeout=2.0)
                        ev_conn.row_factory = sqlite3.Row
                        topics = [r[0] for r in ev_conn.execute(
                            "SELECT DISTINCT topic FROM felt_experiences "
                            "WHERE author = ? ORDER BY created_at DESC LIMIT ?",
                            (person_id, max(1, min(limit * 3, 30)))
                        ).fetchall()]
                        ev_conn.close()
                        for t in topics:
                            rows = _search_internal(db_path, str(t),
                                                     max_results=1)
                            if rows:
                                concepts.append(rows[0])
                                if len(concepts) >= limit:
                                    break
                except Exception as _cfp_err:
                    logger.debug("[KnowledgeWorker] CFP probe err: %s",
                                 _cfp_err)
                _send_response(send_queue, name, requestor,
                               {"concepts": concepts}, rid)
            except Exception as _cfp_err:
                logger.debug(
                    "[KnowledgeWorker] KNOWLEDGE_CONCEPTS_FOR_PERSON err: %s",
                    _cfp_err)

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

        elif msg_type == bus.MODULE_SHUTDOWN:
            logger.info("[KnowledgeWorker] Shutdown: %s",
                        payload.get("reason", "?"))
            _async_loop.call_soon_threadsafe(_async_loop.stop)
            break


# ── Internal Recall ───────────────────────────────────────────────────

def _search_internal(db_path: str, topic: str, max_results: int = 5) -> list:
    """Search internal memory for a topic. Returns list of dicts."""
    results = []
    try:
        conn = sqlite3.connect(db_path, timeout=2.0)
        conn.row_factory = sqlite3.Row

        # 1. Check knowledge_concepts first
        try:
            rows = conn.execute(
                "SELECT * FROM knowledge_concepts "
                "WHERE topic LIKE ? ORDER BY confidence DESC LIMIT ?",
                (f"%{topic}%", max_results)
            ).fetchall()
            for r in rows:
                results.append({
                    "source": "knowledge_concepts",
                    "topic": r["topic"],
                    "summary": r["summary"] or "",
                    "confidence": r["confidence"],
                    "times_used": r["times_used"],
                    "quality_score": r["quality_score"],
                })
        except sqlite3.OperationalError:
            pass  # Table may not exist on first run

        # 2. Check vocabulary (word-level knowledge)
        try:
            words = topic.lower().split()
            for word in words[:3]:  # Check first 3 words
                row = conn.execute(
                    "SELECT word, confidence, word_type, learning_phase "
                    "FROM vocabulary WHERE word = ?", (word,)
                ).fetchone()
                if row:
                    results.append({
                        "source": "vocabulary",
                        "topic": row["word"],
                        "summary": f"{row['word_type']} word, "
                                   f"phase={row['learning_phase']}",
                        "confidence": row["confidence"],
                        "times_used": 0,
                        "quality_score": row["confidence"],
                    })
        except Exception:
            pass

        # 3. Check meta_wisdom (crystallized reasoning insights)
        try:
            wisdom_rows = conn.execute(
                "SELECT pattern_type, pattern_description, confidence "
                "FROM meta_wisdom "
                "WHERE pattern_description LIKE ? "
                "ORDER BY confidence DESC LIMIT 3",
                (f"%{topic}%",)
            ).fetchall()
            for r in wisdom_rows:
                results.append({
                    "source": "meta_wisdom",
                    "topic": r["pattern_type"],
                    "summary": r["pattern_description"],
                    "confidence": r["confidence"],
                    "times_used": 0,
                    "quality_score": r["confidence"],
                })
        except Exception:
            pass

        conn.close()
    except Exception as e:
        logger.debug("[KnowledgeWorker] Internal search error: %s", e)

    return results


# ── Concept Grounding ─────────────────────────────────────────────────

_KC_ASSOC_STOPWORDS = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and",
    "or", "but", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "can", "by", "with", "from",
    "as", "if", "then", "than", "that", "this", "these", "those",
    "it", "its", "he", "she", "they", "them", "their", "there",
    "here", "where", "when", "what", "which", "who", "whom",
})


def _extract_concept_associations(topic: str, summary: str = "") -> list[str]:
    """"""
    import re as _re
    seen: set[str] = set()
    out: list[str] = []
    blob = f"{topic} {summary or ''}"
    # Split on non-alphanumeric, keep hyphens within tokens.
    for raw in _re.split(r"[^A-Za-z0-9\-]+", blob):
        tok = raw.strip("-").lower()
        if len(tok) < 3 or tok in _KC_ASSOC_STOPWORDS:
            continue
        if tok in seen:
            continue
        # Skip pure-numeric tokens (years, ids etc.)
        if tok.isdigit():
            continue
        seen.add(tok)
        out.append(tok)
        if len(out) >= 12:
            break
    return out


def _merge_associations(db_path: str, topic: str,
                        fresh: list[str]) -> str:
    """Return JSON-encoded union of existing-row associations + ``fresh``, deduped (first-seen order preserved),
    capped at 12 tokens. Used by the UPDATE branch of `_ground_concept` so re-encountering a known topic grows its
    association set instead of overwriting it. Tolerates legacy rows with NULL / invalid-JSON associations.
    """
    existing: list[str] = []
    try:
        conn = sqlite3.connect(db_path, timeout=2.0)
        row = conn.execute(
            "SELECT associations FROM knowledge_concepts WHERE topic = ?",
            (topic,)
        ).fetchone()
        conn.close()
        if row and row[0]:
            try:
                parsed = json.loads(row[0])
                if isinstance(parsed, list):
                    existing = [str(x) for x in parsed if isinstance(x, str)]
            except Exception:
                existing = []
    except Exception:
        existing = []
    seen: set[str] = set()
    out: list[str] = []
    for tok in existing + list(fresh):
        if not tok or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
        if len(out) >= 12:
            break
    return json.dumps(out)


def _ground_concept(db_path: str, topic: str, summary: str,
                    quality: float, source: str = "unknown",
                    requestor: str = "", neuromods: dict = None) -> dict:
    """Ground a new knowledge concept in inner_memory.db."""
    now = time.time()
    associations = _extract_concept_associations(topic, summary)
    concept = {
        "topic": topic,
        "summary": summary,
        "confidence": min(0.5, quality),  # Start modest, grows with usage
        "quality_score": quality,
        "source": source,
        "requesting_consumer": requestor,
        "associations": json.dumps(associations),
        "neuromod_at_acquisition": json.dumps(
            {k: round(v, 3) for k, v in (neuromods or {}).items()}),
        "created_at": now,
    }

    try:
        conn = sqlite3.connect(db_path, timeout=2.0)
        conn.execute("PRAGMA journal_mode=WAL")

        # Upsert: insert or update if topic exists
        existing = conn.execute(
            "SELECT id, encounter_count, confidence FROM knowledge_concepts "
            "WHERE topic = ?", (topic,)
        ).fetchone()

        conn.close()
        from titan_hcl.persistence import get_client
        client = get_client(caller_name="knowledge_worker")
        if existing:
            new_conf = min(1.0, existing[2] + 0.05)
            client.write(
                "UPDATE knowledge_concepts SET "
                "summary = CASE WHEN length(?) > length(summary) THEN ? "
                "  ELSE summary END, "
                "confidence = ?, quality_score = ?, "
                "encounter_count = encounter_count + 1, "
                "neuromod_at_acquisition = ?, "
                "associations = ?, "
                "last_used_at = ? "
                "WHERE topic = ?",
                (summary, summary, new_conf, quality,
                 concept["neuromod_at_acquisition"],
                 _merge_associations(db_path, topic, associations),
                 now, topic),
                table="knowledge_concepts",
            )
            concept["confidence"] = new_conf
        else:
            client.write(
                "INSERT INTO knowledge_concepts "
                "(topic, summary, confidence, source, quality_score, "
                "requesting_consumer, associations, "
                "neuromod_at_acquisition, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (topic, summary, concept["confidence"], source,
                 quality, requestor,
                 concept["associations"],
                 concept["neuromod_at_acquisition"], now),
                table="knowledge_concepts",
            )
    except Exception as e:
        logger.warning("[KnowledgeWorker] Ground concept error: %s", e)

    return concept


def _consolidate_existing(db_path: str, topic: str) -> None:
    """Bump encounter count for an existing concept."""
    try:
        from titan_hcl.persistence import get_client
        get_client(caller_name="knowledge_worker").write(
            "UPDATE knowledge_concepts SET encounter_count = encounter_count + 1, "
            "last_used_at = ? WHERE topic = ?", (time.time(), topic),
            table="knowledge_concepts")
    except Exception:
        pass


def _record_usage(db_path: str, topic: str) -> None:
    """Record downstream usage of a knowledge concept."""
    try:
        from titan_hcl.persistence import get_client
        get_client(caller_name="knowledge_worker").write(
            "UPDATE knowledge_concepts SET times_used = times_used + 1, "
            "confidence = MIN(1.0, confidence + 0.02), "
            "last_used_at = ? WHERE topic LIKE ?",
            (time.time(), f"%{topic}%"),
            table="knowledge_concepts")
    except Exception:
        pass


# ── Quality Gate (Heuristic) ──────────────────────────────────────────

def _quality_score(topic: str, summary: str) -> float:
    """Heuristic quality score for research results (0.0-1.0)."""
    if not summary or len(summary) < _MIN_SUMMARY_LENGTH:
        return 0.0
    if len(summary) > _MAX_SUMMARY_LENGTH:
        return 0.1  # Suspiciously long

    score = 0.3  # Base score for non-empty summary

    # Keyword overlap with topic
    topic_words = set(topic.lower().split())
    summary_words = set(summary.lower().split())
    if topic_words:
        overlap = len(topic_words & summary_words) / len(topic_words)
        score += min(0.3, overlap)

    # Length bonus (prefer 100-500 char summaries)
    if 100 <= len(summary) <= 500:
        score += 0.2
    elif 50 <= len(summary) <= 1000:
        score += 0.1

    # Penalty for boilerplate indicators
    boilerplate = ["click here", "subscribe", "cookie", "javascript",
                   "enable javascript", "403", "404", "access denied"]
    for b in boilerplate:
        if b in summary.lower():
            score -= 0.15

    return max(0.0, min(1.0, score))


# ── Distribution ──────────────────────────────────────────────────────

def _distribute(send_queue, name: str, requestor: str, topic: str,
                concept: dict, source: str = "",
                request_id: str = "") -> None:
    """Distribute grounded knowledge to requestor and broadcast."""
    payload = {
        "topic": topic,
        "summary": concept.get("summary", ""),
        "confidence": concept.get("confidence", 0.0),
        "quality_score": concept.get("quality_score", 0.0),
        "source": source,
        "requestor": requestor,
    }
    if request_id:
        payload["request_id"] = request_id
    _send_msg(send_queue, bus.CGN_KNOWLEDGE_RESP, name, requestor, payload)


# ── Concept Lifecycle Telemetry ────────────────────────────────────────

def _log_concept_lifecycle(send_queue, name: str, topic: str,
                           event: str, quality: float,
                           consumer: str) -> None:
    """Log a concept lifecycle event for observatory visualization."""
    try:
        import json
        entry = {
            "topic": topic[:100],
            "event": event,
            "consumer": consumer,
            "quality": quality,
            "ts": time.time(),
        }
        path = "./data/concept_lifecycle.jsonl"
        with open(path, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


# ── CGN Transition ────────────────────────────────────────────────────

_KNOWLEDGE_PRIOR_QUALITY: dict = {}


def _send_transition(send_queue, name: str, cgn_client,
                     topic: str, action_idx: int,
                     neuromods: dict, reward: float = 0.0,
                     quality=None) -> None:
    """Send a CGN transition for the knowledge consumer."""
    try:
        import numpy as np
        # Build minimal 30D state vector from neuromods
        state = np.zeros(30, dtype=np.float32)
        nm_keys = ["DA", "5HT", "NE", "ACh", "GABA", "Endorphin"]
        for i, k in enumerate(nm_keys):
            state[i] = float(neuromods.get(k, 0.5))
        # Topic hash as feature (deterministic)
        state[6] = (hash(topic) % 1000) / 1000.0

        _md = {"topic": topic[:100]}
        if quality is not None:
            _prior_q = _KNOWLEDGE_PRIOR_QUALITY.get(topic)
            _md["quality_delta"] = round(
                (float(quality) - _prior_q) if _prior_q is not None else 0.0, 4)
            _KNOWLEDGE_PRIOR_QUALITY[topic] = float(quality)

        _send_msg(send_queue, "CGN_TRANSITION", name, "cgn", {
            "type": "experience",  # (b) complete transition → record_experience → observe_for (DEFERRED)
            "consumer": "knowledge",
            "concept_id": topic[:50],
            "state": state.tolist(),
            "action": action_idx,
            "action_params": [0.0, 0.0, 0.0, 0.0],
            "reward": reward,
            "timestamp": time.time(),
            "epoch": 0,
            "metadata": _md,
        })
        try:
            from titan_hcl.logic.cgn_consumer_client import (
                emit_chain_outcome_insight)
            emit_chain_outcome_insight(
                send_queue, name, "knowledge", float(reward),
                ctx={"topic": topic[:60]})
        except Exception:
            pass
    except Exception as e:
        logger.debug("[KnowledgeWorker] Transition error: %s", e)


# ── Stats ─────────────────────────────────────────────────────────────

def _get_stats(db_path: str, worker_stats: dict) -> dict:
    """Get comprehensive knowledge stats."""
    stats = dict(worker_stats)
    try:
        conn = sqlite3.connect(db_path, timeout=2.0)
        row = conn.execute(
            "SELECT COUNT(*), AVG(confidence), SUM(times_used) "
            "FROM knowledge_concepts"
        ).fetchone()
        stats["total_concepts"] = row[0] or 0
        stats["avg_confidence"] = round(row[1] or 0, 3)
        stats["total_usage"] = row[2] or 0

        # Recent concepts
        recent = conn.execute(
            "SELECT topic, confidence, source, times_used "
            "FROM knowledge_concepts ORDER BY created_at DESC LIMIT 5"
        ).fetchall()
        stats["recent_concepts"] = [
            {"topic": r[0], "confidence": r[1],
             "source": r[2], "times_used": r[3]}
            for r in recent
        ]
        conn.close()
    except Exception:
        stats["total_concepts"] = 0
        stats["avg_confidence"] = 0.0
        stats["total_usage"] = 0
        stats["recent_concepts"] = []

    return stats


# ── Schema Migration ──────────────────────────────────────────────────

def _ensure_schema(db_path: str) -> None:
    """Create knowledge_concepts table if it doesn't exist."""
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_KNOWLEDGE_SCHEMA)
        conn.close()
        logger.info("[KnowledgeWorker] Schema OK (knowledge_concepts)")
    except Exception as e:
        logger.error("[KnowledgeWorker] Schema migration failed: %s", e)


# ── Sage Config Builder ──────────────────────────────────────────────

def _build_sage_config(config: dict) -> dict:
    """Build config dict for StealthSageResearcher from our merged config."""
    firecrawl_key = config.get("firecrawl_api_key", "").strip()
    default_strategy = "firecrawl" if firecrawl_key else "fast"
    return {
        "searxng_host": config.get("searxng_host", "http://localhost:8080"),
        "searxng_top_num_urls": config.get("searxng_top_num_urls", 3),
        "research_timeout_seconds": config.get("research_timeout_seconds", 30),
        "webshare_rotating_url": config.get("webshare_rotating_url", ""),
        "twitterapi_io_key": config.get("twitterapi_io_key", ""),
        "firecrawl_api_key": firecrawl_key,
        "scrape_strategy": config.get("scrape_strategy", default_strategy),
        "_inference": {
            "inference_provider": config.get("inference_provider", "ollama_cloud"),
            "ollama_cloud_base_url": config.get("ollama_cloud_base_url", ""),
            "ollama_cloud_api_key": config.get("ollama_cloud_api_key", ""),
        },
    }


def _wire_ollama_cloud(sage, config: dict) -> None:
    """Wire Ollama Cloud client into Sage for distillation."""
    # Sage uses cloud distillation via its own httpx calls when
    # _cloud_api_key is set. For Ollama Cloud, we override directly.
    base_url = config.get("ollama_cloud_base_url", "")
    api_key = config.get("ollama_cloud_api_key", "")
    model = config.get("ollama_cloud_chat_model", config.get("ollama_cloud_heavy_model", "gemma4:31b"))

    if base_url and api_key:
        # Override Sage's cloud inference to use Ollama Cloud
        sage._cloud_api_key = api_key
        sage._cloud_base_url = f"{base_url.rstrip('/')}/chat/completions"
        sage._cloud_model = model
        logger.info("[KnowledgeWorker] Sage distillation via Ollama Cloud "
                    "(%s)", model)


# ── Bus Helpers ───────────────────────────────────────────────────────

def _send_msg(send_queue, msg_type: str, src: str, dst: str,
              payload: dict) -> None:
    """Send a bus message."""
    send_queue.put({
        "type": msg_type, "src": src, "dst": dst,
        "payload": payload, "ts": time.time(),
    })


_last_hb_ts: float = 0.0


def _send_heartbeat(send_queue, name: str) -> None:
    """Send heartbeat to Guardian (throttled to ≤1 per 3s)."""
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
    _send_msg(send_queue, bus.MODULE_HEARTBEAT, name, "guardian", {"rss_mb": round(rss_mb, 1)})


def _send_response(send_queue, name: str, dst: str,
                   data: dict, rid: str = None) -> None:
    """Send a QUERY response."""
    msg = {
        "type": "QUERY_RESPONSE", "src": name, "dst": dst,
        "payload": data, "ts": time.time(),
    }
    if rid:
        msg["rid"] = rid
    send_queue.put(msg)
