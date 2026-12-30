"""Memory Module Worker — runs TieredMemoryGraph in its own supervised process."""
import asyncio
import hashlib
import json
import logging
import os
import sys
import threading
import time
from titan_hcl import bus
from titan_hcl.modules._memory_dispatch import (
    ActionRouter,
    InFlightRegistry,
    QueryCache,
    WorkerContext,
    ensure_thread_loop,
)
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev

logger = logging.getLogger(__name__)

# module-level readiness sentinel; SHM heartbeat
# is suppressed until the worker has finished in-process scaffolding.
from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)
from titan_hcl.params import get_params

_WORKER_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace

# process-lifetime ThoughtSidecar
# (sqlite-WAL tx_hash→thought content), keyed by data_dir. Constructed lazily on
# the first promotion; one persistent writer per memory_worker process.
_THOUGHT_SIDECAR: dict = {}


def _phase11_hb_loop(send_queue, name: str, stop_event: threading.Event,
                     state_writer) -> None:
    """bus + SHM heartbeat (boot-window cover)."""
    while not stop_event.is_set():
        try:
            send_queue.put_nowait({
                "type": bus.MODULE_HEARTBEAT, "src": name, "dst": "guardian",
                "payload": {"alive": True, "boot_cover": True},
                "ts": time.time(),
            })
        except Exception:
            pass
        if state_writer is not None and shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE):
            try:
                state_writer.heartbeat()
            except Exception:
                pass
        elif state_writer is not None:
            # During boot we still want the SHM slot's last_heartbeat refreshed
            # (state stays "starting"); heartbeat() republishes the current
            # state value which is "starting" here.
            try:
                state_writer.heartbeat()
            except Exception:
                pass
        stop_event.wait(10.0)


@with_error_envelope(module_name="memory", subsystem="entry", severity=_phase11_sev.FATAL)
def memory_worker_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """Main loop for the Memory module process."""
    from queue import Empty

    project_root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    logger.info("[MemoryWorker] Initializing TieredMemoryGraph...")
    init_start = time.time()

    global _WORKER_READY, _BOOT_DEADLINE
    _WORKER_READY = False
    _BOOT_DEADLINE = boot_deadline_from_now()

    _state_writer = None
    try:
        from titan_hcl.core.module_state import BootPriority, ModuleStateWriter
        _state_writer = ModuleStateWriter(
            module_name="memory",
            layer="L2",
            boot_priority=BootPriority.MANDATORY,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[MemoryWorker] Phase 11 ModuleStateWriter init failed: %s",
            _sw_err)

    # boot-cover heartbeat thread (started BEFORE slow init).
    _phase11_hb_stop = threading.Event()
    _phase11_hb_thread = threading.Thread(
        target=_phase11_hb_loop,
        args=(send_queue, name, _phase11_hb_stop, _state_writer),
        daemon=True, name=f"memory-phase11-hb-{name}")
    _phase11_hb_thread.start()

    def _synth_bus_emit(msg_type: str, payload: dict) -> None:
        try:
            from titan_hcl.bus import make_msg
            send_queue.put_nowait(
                make_msg(msg_type, name, "all", payload))
        except Exception as _emit_err:
            logger.debug(
                "[MemoryWorker] synth bus_emit failed for %s: %s",
                msg_type, _emit_err)

    # Retry with backoff — DuckDB lock may be held briefly by a dying sibling process
    memory = None
    max_retries = 3
    for attempt in range(max_retries):
        try:
            from titan_hcl.core.memory import TieredMemoryGraph
            memory = TieredMemoryGraph(
                config=dict(config), bus_emit=_synth_bus_emit)
            init_ms = (time.time() - init_start) * 1000
            logger.info("[MemoryWorker] TieredMemoryGraph ready in %.0fms", init_ms)
            break
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)  # 2s, 4s
                logger.warning("[MemoryWorker] Init attempt %d/%d failed (retrying in %ds): %s",
                               attempt + 1, max_retries, wait, e)
                time.sleep(wait)
            else:
                logger.error("[MemoryWorker] Failed to init TieredMemoryGraph after %d attempts: %s",
                             max_retries, e, exc_info=True)
                sys.exit(1)  # non-zero exit so Guardian knows this was a failure

    # MODULE_READY bus-emit deleted.
    # The SHM slot state=booted transition below is the contract now.

    # Main message loop with async support
    import asyncio
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    # Initialize direct memory backend (FAISS + DuckDB + Kuzu)
    try:
        backend_ok = loop.run_until_complete(memory._ensure_cognee())
        logger.info("[MemoryWorker] Memory backend initialized: %s", "ready" if backend_ok else "unavailable")
    except Exception as e:
        logger.warning("[MemoryWorker] Memory backend init failed: %s", e)

    # slot transition: starting → booted (in-process
    # scaffolding complete, backend init attempted).
    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
            logger.info(
                "[MemoryWorker] SHM slot state=booted (awaiting MODULE_PROBE_REQUEST from titan_hcl)")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[MemoryWorker] Phase 11 write_state(booted) failed: %s",
                _swb_err)

    last_heartbeat = time.time()
    last_status_publish = 0.0
    last_topology_publish = 0.0
    STATUS_PUBLISH_INTERVAL_S = 5.0
    TOPOLOGY_PUBLISH_INTERVAL_S = 10.0

    # Topic clusters for the Cognitive Heatmap (mirrors dashboard.py keywords;
    # kept in sync — the worker now owns the classification so the endpoint
    # is a pure cache read).
    _TOPIC_KEYWORDS = {
        "Solana Architecture": {
            "solana", "sol", "blockchain", "transaction", "wallet", "rpc", "zk",
            "nft", "anchor", "keypair",
        },
        "Social Pulse": {
            "tweet", "social", "mention", "reply", "like", "engagement", "x",
            "twitter", "post",
        },
        "Maker Directives": {
            "directive", "maker", "divine", "inspiration", "soul", "evolve",
            "prime", "sovereignty",
        },
        "Research & Knowledge": {
            "research", "learn", "knowledge", "search", "document", "analysis",
            "discovery", "sage",
        },
        "Memory & Identity": {
            "memory", "remember", "cognee", "persist", "forget", "identity",
            "growth", "neuron",
        },
        "Metabolic & Energy": {
            "balance", "energy", "starvation", "metabolism", "health", "reserve",
            "governance",
        },
    }

    import re as _re
    _INTERNAL_INJECTION_RE = _re.compile(r"^\[[A-Z_]+_INJECTION\]")

    def _is_internal_injection(prompt: str) -> bool:
        return bool(prompt) and _INTERNAL_INJECTION_RE.match(prompt) is not None

    def _publish_memory_status() -> None:
        """Periodic publish — populates memory.status / memory.mempool / memory.top cache keys consumed by /status/memory
        + Memory tab. Microkernel v2 pattern: worker publishes, api_subprocess BusSubscriber maps to CachedState,
        endpoints read in O(1). Without this, the API endpoints' `_cache.get(...) or {}` reads return empty regardless
        of how many nodes the worker has loaded.
        """
        try:
            pcount = memory.get_persistent_count()
        except Exception as _pc_err:
            logger.warning("[MemoryWorker] get_persistent_count failed: %s", _pc_err)
            pcount = 0
        try:
            mempool_items = memory.fetch_mempool_sync() or []
        except Exception as _mp_err:
            logger.warning("[MemoryWorker] fetch_mempool_sync failed: %s", _mp_err)
            mempool_items = []
        try:
            # Fetch enough rows that 250 user-facing memories survive the
            # injection filter even when injections dominate the top.
            raw_top = memory.get_top_memories(n=max(pcount, 1000)) or []
            top_items = [
                m for m in raw_top
                if not _is_internal_injection(m.get("user_prompt", ""))
            ][:250]
        except Exception as _tm_err:
            logger.warning("[MemoryWorker] get_top_memories failed: %s", _tm_err,
                           exc_info=True)
            top_items = []
        try:
            now = time.time()
            _send_msg(send_queue, bus.MEMORY_STATUS_UPDATED, name, "all", {
                "persistent_count": pcount,
                "mempool_size": len(mempool_items),
                "cognee_ready": True,
                "memory_backend_ready": True,
                "updated_at": now,
            })
            _send_msg(send_queue, bus.MEMORY_MEMPOOL_UPDATED, name, "all", {
                "updated_at": now,
                "count": len(mempool_items),
            })
            _send_msg(send_queue, bus.MEMORY_TOP_UPDATED, name, "all", {
                "updated_at": now,
                "count": len(top_items),
                "last_id": str(top_items[0].get("id", "")) if top_items else None,
            })
        except Exception as _pub_err:
            logger.warning(
                "[MemoryWorker] memory.status publish failed: %s", _pub_err)

    def _classify_topology(top_items: list) -> dict:
        """Bucket recent persistent memories by topic cluster keyword. Returns clusters with counts + sample texts."""
        clusters: dict[str, dict] = {
            name: {"count": 0, "samples": []}
            for name in _TOPIC_KEYWORDS
        }
        clusters["Other"] = {"count": 0, "samples": []}
        for item in top_items[:200]:
            text = (item.get("text") if isinstance(item, dict) else str(item)) or ""
            tokens = set(text.lower().split())
            matched = False
            for cluster_name, keywords in _TOPIC_KEYWORDS.items():
                if tokens & keywords:
                    clusters[cluster_name]["count"] += 1
                    if len(clusters[cluster_name]["samples"]) < 3:
                        clusters[cluster_name]["samples"].append(text[:120])
                    matched = True
                    break
            if not matched:
                clusters["Other"]["count"] += 1
                if len(clusters["Other"]["samples"]) < 3:
                    clusters["Other"]["samples"].append(text[:120])
        return clusters

    def _publish_memory_topology() -> None:
        """Periodic publish — emits NOTIFICATION events for topology + knowledge graph state changes. Bulk data fetched
        on demand via memory_proxy RPC.
        """
        # Topology event — cluster counts only
        try:
            top_items = memory.get_top_memories(n=200) or []
            clusters = _classify_topology(top_items)
            cluster_counts = {
                name: int(data.get("count", 0))
                for name, data in clusters.items()
            }
            _send_msg(send_queue, bus.MEMORY_TOPOLOGY_UPDATED, name, "all", {
                "updated_at": time.time(),
                "total_classified": sum(cluster_counts.values()),
                "cluster_counts": cluster_counts,
            })
        except Exception as _topo_err:
            logger.warning(
                "[MemoryWorker] memory.topology publish failed: %s", _topo_err)

        # Knowledge graph event — node/edge counts + entity-type histogram
        try:
            graph = getattr(memory, "_graph", None)
            node_count = 0
            edge_count = 0
            entity_types: dict[str, int] = {}
            if graph is not None:
                try:
                    stats = graph.get_stats() or {}
                    # stats may have shape: {"node_count": N, "edge_count": N,
                    # "by_entity_type": {...}} or similar — defensive lookup.
                    node_count = int(stats.get("node_count", 0) or 0)
                    edge_count = int(stats.get("edge_count", 0) or 0)
                    bt = stats.get("by_entity_type") or stats.get("entity_types") or {}
                    if isinstance(bt, dict):
                        entity_types = {str(k): int(v) for k, v in bt.items()
                                        if isinstance(v, (int, float))}
                except Exception:
                    pass
            _send_msg(send_queue, bus.MEMORY_KNOWLEDGE_GRAPH_UPDATED, name, "all", {
                "updated_at": time.time(),
                "node_count": node_count,
                "edge_count": edge_count,
                "entity_types": entity_types,
            })
        except Exception as _kg_err:
            logger.warning(
                "[MemoryWorker] memory.knowledge_graph publish failed: %s",
                _kg_err)

    # ── Microkernel — readiness/hibernate reporter ──
    from titan_hcl.core.readiness_reporter import trivial_reporter
    def _b1_save_state():
        return []
    _b1_reporter = trivial_reporter(
        worker_name=name, layer="L2", send_queue=send_queue,
        save_state_cb=_b1_save_state,
    )

    _periodic_stop = threading.Event()

    in_flight = InFlightRegistry()
    write_lock = threading.RLock()

    _memory_state_pub = None
    try:
        from titan_hcl.core.state_registry import resolve_titan_id
        from titan_hcl.logic.memory_state_publisher import (
            MemoryStatePublisher)
        _memory_state_pub = MemoryStatePublisher(titan_id=resolve_titan_id())
    except Exception as _pub_init_err:
        # Boot-time failure is non-fatal: existing bus.request RPC paths
        # still serve memory_proxy callers (with deadlock surface intact)
        # while we recover. Log loudly so health checks surface it.
        logger.error(
            "[MemoryWorker] MemoryStatePublisher BOOT FAILED — "
            "consumers fall back to sync bus.request path (deadlock "
            "surface remains until publisher recovers): %s",
            _pub_init_err, exc_info=True)

    INFLIGHT_LOG_INTERVAL_S = 30.0
    INFLIGHT_ORPHAN_THRESHOLD = 2

    def _periodic_publish_loop():
        last_status = 0.0
        last_topology = 0.0
        last_inflight_log = 0.0
        while not _periodic_stop.is_set():
            try:
                now = time.time()
                if now - last_status > STATUS_PUBLISH_INTERVAL_S:
                    _publish_memory_status()
                    last_status = now
                if now - last_topology > TOPOLOGY_PUBLISH_INTERVAL_S:
                    _publish_memory_topology()
                    last_topology = now
                # orphan-count instrumentation (PLAN).
                # Log at INFO under threshold (sample observability);
                # WARN at-or-above threshold (regression signal).
                if now - last_inflight_log > INFLIGHT_LOG_INTERVAL_S:
                    try:
                        orphans = in_flight.in_flight_count()
                        if orphans > INFLIGHT_ORPHAN_THRESHOLD:
                            logger.warning(
                                "[MemoryWorker] in_flight registry orphan count %d > threshold %d — bus-bridge Future leak suspected",
                                orphans, INFLIGHT_ORPHAN_THRESHOLD)
                        else:
                            logger.info(
                                "[MemoryWorker] in_flight registry orphan count=%d "
                                "(threshold=%d)",
                                orphans, INFLIGHT_ORPHAN_THRESHOLD)
                    except Exception as _of_err:
                        logger.warning(
                            "[MemoryWorker] orphan-count instrumentation "
                            "raised: %s", _of_err)
                    last_inflight_log = now
                # SHM-direct memory_state.bin — every loop tick (~1 Hz).
                # Failure isolated per-publish; never blocks the legacy
                # bus-publish paths above.
                if _memory_state_pub is not None:
                    try:
                        _memory_state_pub.publish(memory)
                    except Exception as _shm_err:
                        # Already logged with exc_info inside publisher;
                        # this top-level catch only prevents the
                        # periodic loop from dying on a publisher bug.
                        logger.warning(
                            "[MemoryWorker] memory_state SHM publish "
                            "raised at top level: %s",
                            _shm_err, exc_info=True)
            except Exception as _per_err:
                logger.warning(
                    "[MemoryWorker] periodic publish thread error: %s",
                    _per_err)
            # Sleep ~1s but wake early if stop event set (clean shutdown).
            _periodic_stop.wait(1.0)

    _periodic_thread = threading.Thread(
        target=_periodic_publish_loop,
        daemon=True,
        name="memory-periodic-publish",
    )
    _periodic_thread.start()

    _cache_cfg = get_params("memory_and_storage") if config else {}
    query_cache = QueryCache(
        maxsize=int(_cache_cfg.get("query_cache_maxsize", 256)),
        ttl_s=float(_cache_cfg.get("query_cache_ttl_s", 60.0)),
    )
    ctx = WorkerContext(
        memory=memory,
        send_queue=send_queue,
        name=name,
        config=dict(config) if config else {},
        in_flight=in_flight,
        write_lock=write_lock,
        query_cache=query_cache,
    )
    router = ActionRouter(
        ctx,
        handle_query=_handle_query,
        handle_memory_add=_handle_memory_add,
        handle_mempool_add=_handle_mempool_add,
        handle_memory_ingest_request=_handle_memory_ingest_request,
        handle_reinforce_node=_handle_reinforce_node,
        handle_tick_confirmation=_handle_tick_confirmation,
    )
    from titan_hcl.core.worker_shutdown import register_shutdown_save
    register_shutdown_save("memory", router.shutdown)
    logger.info(
        "[MemoryWorker] dispatch router ready — read_pool=8 writer_pool=1 "
        "meditation_thread=lazy")

    try:
        from titan_hcl.chain.he_knows import not_remembered_yet
        for what in not_remembered_yet(memory, ctx.config.get("data_dir")):
            router.dispatch({"type": bus.MEMORY_ADD, "src": name, "dst": name, "payload": what})
    except Exception as e:  # noqa: BLE001 — his memory starts all the same; the next start tries again
        logger.error("[MemoryWorker] his new key could not be remembered: %s", e, exc_info=True)

    threading.Thread(
        target=_backfill_thought_sidecar, args=(ctx,),
        daemon=True, name=f"memory-spine-backfill-{name}").start()
    threading.Thread(
        target=_refill_vectors, args=(ctx,),
        daemon=True, name=f"memory-vector-refill-{name}").start()

    while True:
        # Heartbeat stays on main loop (cheap; needs to fire even during
        # recv_queue idle). Bulk periodic publishes happen in dedicated
        # thread above so RPC response latency stays bounded.
        now = time.time()
        if now - last_heartbeat > 10.0:
            _send_heartbeat(send_queue, name)
            last_heartbeat = now

        try:
            msg = recv_queue.get(timeout=1.0)
        except Empty:
            continue
        except (KeyboardInterrupt, SystemExit):
            _periodic_stop.set()
            break

        if in_flight.resolve(msg):
            continue

        msg_type = msg.get("type", "")

        # ── — MODULE_PROBE_REQUEST handler ─────────
        if msg_type == bus.MODULE_PROBE_REQUEST and _state_writer is not None:
            try:
                from titan_hcl.core.probe_dispatcher import (
                    handle_module_probe_request,
                )
                handle_module_probe_request(
                    msg,
                    probe_fn=None,  # trivial pass-through
                    send_queue=send_queue,
                    module_name=name,
                    state_writer=_state_writer,
                )
            except Exception as _phb_err:  # noqa: BLE001
                logger.warning(
                    "[MemoryWorker] Phase 11 probe handler raised: %s",
                    _phb_err)
            continue

        # ── Microkernel — shadow swap dispatch ────────
        if _b1_reporter.handles(msg_type):
            _b1_reporter.handle(msg)
            if _b1_reporter.should_exit():
                break
            continue

        # ── Microkernel — supervision-transfer dispatch ─
        from titan_hcl.core import worker_swap_handler as _swap
        if _swap.maybe_dispatch_swap_msg(msg):
            continue

        if msg_type == bus.MODULE_SHUTDOWN:
            logger.info("[MemoryWorker] Shutdown: %s",
                        msg.get("payload", {}).get("reason"))
            break

        if msg_type == bus.CGN_KNOWLEDGE_REQ:
            _mwk_p = msg.get("payload", {}) or {}
            _mwk_corr = _mwk_p.get("correlation_id")
            _mwk_kind = _mwk_p.get("kind", "")
            if _mwk_corr and _mwk_kind in ("episodic_memory",
                                            "semantic_graph"):
                _mwk_name = _mwk_p.get("name", "")
                _mwk_src = msg.get("src", "meta_service")
                _mwk_output: dict
                _mwk_failure = None
                try:
                    if _mwk_kind == "episodic_memory":
                        _mwk_output = _build_episodic_memory_response(
                            memory, _mwk_name, _mwk_p)
                    elif _mwk_kind == "semantic_graph":
                        _mwk_output = _build_semantic_graph_response(
                            memory, _mwk_name, _mwk_p)
                    else:  # defense-in-depth
                        _mwk_output = {}
                        _mwk_failure = "unknown_kind"
                except Exception as _mwk_err:
                    logger.warning(
                        "[MemoryWorker] CGN_KNOWLEDGE_REQ kind=%s "
                        "handler error: %s", _mwk_kind, _mwk_err)
                    _mwk_output = {"error": str(_mwk_err)}
                    _mwk_failure = "handler_error"
                _mwk_resp_payload = {
                    "correlation_id": _mwk_corr,
                    "kind": _mwk_kind,
                    "name": _mwk_name,
                    "output": _mwk_output,
                    "ts": time.time(),
                }
                if _mwk_failure:
                    _mwk_resp_payload["failure"] = _mwk_failure
                _send_msg(send_queue, bus.CGN_KNOWLEDGE_RESP, name,
                          _mwk_src, _mwk_resp_payload)
                continue
            continue

        if msg_type == bus.RESEARCH_CONFIRMED:
            _rp = msg.get("payload", {}) or {}
            try:
                from titan_hcl.synthesis.research_volatility import is_volatile
                _felt = _rp.get("felt") if isinstance(_rp.get("felt"), dict) else {}
                _src = str(_rp.get("acquired_source", "") or "")
                _node = {
                    "id": _rp.get("node_id"),
                    "user_prompt": str(_rp.get("user_prompt", "") or ""),
                    "agent_response": str(_rp.get("agent_response", "") or ""),
                    "tags": ["acquired:research"],
                    "acquired_source": _src or None,
                    "source_id": _src or "research",
                    "neuromod_context": _felt,
                }
                _content = (_node["user_prompt"] + "\n"
                            + _node["agent_response"]).strip()
                if not _content:
                    continue
                _volatile = is_volatile(_content)
                _seed_tx = ""
                if _volatile:
                    _vid = _node.get("id")
                    if _vid is not None:
                        try:
                            with ctx.write_lock:
                                ctx.memory.mark_node_volatile(int(_vid))
                        except Exception as _mv_err:  # noqa: BLE001
                            logger.debug(
                                "[MemoryWorker] mark_node_volatile soft-fail: %s",
                                _mv_err)
                else:
                    # Durable → anchor now (the deref target for the DK.1 concept).
                    _sidecar = _get_thought_sidecar(
                        os.environ.get("TITAN_DATA_DIR", "data"))
                    with ctx.write_lock:
                        _seed_tx = _anchor_promoted_node(
                            _node, now=time.time(), sidecar=_sidecar, ctx=ctx) or ""
                # Emit to synthesis: durable → concept seed (tx_hash) + DK.5 recipe;
                # volatile → DK.5 recipe only (no tx_hash → synthesis skips concept).
                _synth_bus_emit(bus.RESEARCH_CONCEPT_SEED, {
                    "tx_hash": _seed_tx,
                    "content": _content,
                    "domain_hint": "",
                    "source": _src,
                    "volatile": bool(_volatile),
                    "felt_coverage": 0.0,
                    "ts": time.time(),
                })
                logger.info(
                    "[MemoryWorker] DK research-confirm: %s (anchored=%s, src=%s)",
                    "VOLATILE→recipe-only" if _volatile else "DURABLE→concept+recipe",
                    bool(_seed_tx), (_src or "-")[:40])
            except Exception as _rc_err:  # noqa: BLE001
                logger.warning(
                    "[MemoryWorker] RESEARCH_CONFIRMED handler failed: %s",
                    _rc_err)
            continue

        if msg_type == bus.RESEARCH_CURIOSITY_GROUNDED:
            _rp = msg.get("payload", {}) or {}
            try:
                _content = (str(_rp.get("query", "")) + "\n"
                            + str(_rp.get("content", ""))).strip()
                if not _content:
                    continue
                from titan_hcl.synthesis.research_volatility import is_volatile
                if is_volatile(_content):
                    logger.debug("[MemoryWorker] curiosity-grounded: volatile "
                                 "content → no concept (FC-3)")
                    continue
                _rt = _rp.get("_research_target") or {}
                # Synthetic negative id (NOT a stored node): build_promotion_tx hashes
                # the dict; set_timechain_tx_hash(_nid) → node_store miss skip +
                # update_node 0-row no-op. The durable artifact is the seeded Engram.
                _nid = -(int(hashlib.sha256(_content.encode()).hexdigest()[:12], 16))
                _node = {
                    "id": _nid,
                    "user_prompt": str(_rp.get("query", "")),
                    "agent_response": str(_rp.get("content", "")),
                    "tags": ["acquired:research"],
                    "source_id": "research",
                    "neuromod_context": {},
                }
                _sidecar = _get_thought_sidecar(
                    os.environ.get("TITAN_DATA_DIR", "data"))
                with ctx.write_lock:
                    _tx = _anchor_promoted_node(
                        _node, now=time.time(), sidecar=_sidecar, ctx=ctx) or ""
                if _tx:
                    _synth_bus_emit(bus.RESEARCH_CONCEPT_SEED, {
                        "tx_hash": _tx,
                        "content": _content,
                        "domain_hint": _rt.get("domain_hint", ""),
                        "source": "autonomous_curiosity",
                        "_research_target": _rt,
                        "volatile": False,
                        "felt_coverage": 0.0,
                        "ts": time.time(),
                    })
                    logger.info(
                        "[MemoryWorker] curiosity-grounded: anchored Z=%s → "
                        "RESEARCH_CONCEPT_SEED (autonomous)",
                        _rt.get("concept_id", "?"))
            except Exception as _cg_err:  # noqa: BLE001
                logger.warning(
                    "[MemoryWorker] RESEARCH_CURIOSITY_GROUNDED handler failed: %s",
                    _cg_err)
            continue

        if msg_type == bus.PRESENCE_GRAPH_ENRICH:
            _pp = msg.get("payload", {}) or {}
            try:
                _pid = str(_pp.get("person_id", "") or "")
                _graph = getattr(getattr(ctx, "memory", None), "_graph", None)
                if _pid and _graph is not None and hasattr(_graph, "record_presence"):
                    _ar = getattr(ctx, "_presence_age_reader", None)
                    if _ar is None:
                        from titan_hcl.logic.consciousness_age_reader import (
                            ConsciousnessAgeReader,
                        )
                        from titan_hcl.core.state_registry import (
                            resolve_titan_id as _pg_tid,
                        )
                        _ar = ConsciousnessAgeReader(titan_id=_pg_tid())
                        ctx._presence_age_reader = _ar
                    _age = int(_ar.get_age_epochs())
                    with ctx.write_lock:
                        _graph.record_presence(
                            name=_pid, user_id=_pid, age_epochs=_age,
                            evidence_strength=str(
                                _pp.get("evidence_strength", "asserted_identity")
                                or "asserted_identity"),
                            chain_status="UNSEALED", tx_hash="",
                            did_hash=str(_pp.get("did_hash", "") or ""),
                            ip_hash=str(_pp.get("ip_hash", "") or ""))
                    logger.info(
                        "[MemoryWorker] presence-graph enrich: person=%s age=%d",
                        _pid, _age)
            except Exception as _pg_err:  # noqa: BLE001
                logger.debug(
                    "[MemoryWorker] PRESENCE_GRAPH_ENRICH soft-fail: %s", _pg_err)
            continue

        router.dispatch(msg)

    logger.info("[MemoryWorker] Exiting")
    _periodic_stop.set()
    _phase11_hb_stop.set()
    loop.close()
    logger.info("[MemoryWorker] Exit complete")




def _build_episodic_memory_response(memory, name: str,
                                    payload: dict) -> dict:
    """episodic_memory.search dispatch — queries TieredMemoryGraph for episodic-memory matches by topic/snippet.
    Returns top-K matches.
    """
    if memory is None:
        return {"engine": "unavailable", "name": name,
                "suggested_action": "fallback_static"}
    topic = (payload.get("topic") or
             payload.get("payload_snippet") or "").strip()
    if not topic:
        return {"engine": "episodic_memory", "name": name,
                "match_count": 0, "reason": "empty_topic",
                "suggested_action": "provide_topic_first"}
    try:
        results = []
        if hasattr(memory, "query"):
            try:
                _q = memory.query(query_text=topic, top_k=5)
                if asyncio.iscoroutine(_q):
                    results = asyncio.run(_q)
                else:
                    results = _q
            except Exception as _qe:
                logger.debug(
                    "[MemoryWorker] episodic_memory query raised: %s", _qe)
        elif hasattr(memory, "search"):
            try:
                results = memory.search(topic, top_k=5)
            except Exception as _se:
                logger.debug(
                    "[MemoryWorker] episodic_memory search raised: %s", _se)
    except Exception as e:
        return {"engine": "episodic_memory", "name": name, "error": str(e)}
    if not isinstance(results, (list, tuple)):
        results = []
    # Fix4 — suggested_action from match count
    if len(results) >= 3:
        sugg = "recall_top_match"
    elif len(results) >= 1:
        sugg = "consider_weak_match"
    else:
        sugg = "store_new_episode"
    return {
        "engine": "episodic_memory",
        "name": name,
        "topic": topic,
        "match_count": len(results),
        "top_matches": list(results)[:5],
        "suggested_action": sugg,
    }


def _build_semantic_graph_response(memory, name: str,
                                   payload: dict) -> dict:
    """semantic_graph.neighbors dispatch — queries Kuzu graph neighbors for the topic via TieredMemoryGraph's graph
    surface.
    """
    if memory is None:
        return {"engine": "unavailable", "name": name,
                "suggested_action": "fallback_static"}
    topic = (payload.get("topic") or
             payload.get("payload_snippet") or "").strip()
    if not topic:
        return {"engine": "semantic_graph", "name": name,
                "neighbor_count": 0, "reason": "empty_topic",
                "suggested_action": "provide_topic_first"}
    try:
        # Try multiple known graph-query method names — TieredMemoryGraph
        # implementation has evolved; tolerate the variation.
        method = (getattr(memory, "graph_neighbors", None)
                  or getattr(memory, "neighbors", None)
                  or getattr(memory, "query_graph_neighbors", None))
        if method is None:
            return {"engine": "semantic_graph", "name": name,
                    "error": "no_graph_method_on_memory"}
        result = method(topic)
        if asyncio.iscoroutine(result):
            result = asyncio.run(result)
    except Exception as e:
        return {"engine": "semantic_graph", "name": name, "error": str(e)}
    if not isinstance(result, (list, tuple)):
        result = []
    # Fix4 — suggested_action from neighbor density
    if len(result) >= 5:
        sugg = "traverse_rich_neighborhood"
    elif len(result) >= 1:
        sugg = "follow_sparse_link"
    else:
        sugg = "extend_graph_with_topic"
    return {
        "engine": "semantic_graph",
        "name": name,
        "topic": topic,
        "neighbor_count": len(result),
        "neighbors": list(result)[:8],
        "suggested_action": sugg,
    }


_MEMPOOL_WIRE_CAP = 500


def _lean_memory_item(m: dict) -> dict:
    """Whitelist the fields bus consumers actually read off a persistent memory node (verified_context_builder /
    reflex_executor / dashboard). Embeddings, neuromod_context, embedding_id + every other internal field are
    dropped so a recall reply round-trips small.
    """
    return {
        "id": str(m.get("id", "")),
        "user_prompt": str(m.get("user_prompt", "")),
        "agent_response": str(m.get("agent_response", "")),
        "effective_weight": float(m.get("effective_weight", 1.0) or 1.0),
        "emotional_intensity": int(m.get("emotional_intensity", 0) or 0),
        "reinforcement_count": int(m.get("reinforcement_count", 0) or 0),
        "created_at": float(m.get("created_at", 0) or 0),
        "status": str(m.get("status", "")),
    }


def _lean_mempool_item(m: dict) -> dict:
    """Lean wire shape for a mempool node (mempool-specific weight fields)."""
    return {
        "id": str(m.get("id", "")),
        "user_prompt": str(m.get("user_prompt", "")),
        "agent_response": str(m.get("agent_response", "")),
        "mempool_weight": float(m.get("mempool_weight", 1.0) or 1.0),
        "mempool_reinforcements": int(m.get("mempool_reinforcements", 0) or 0),
        "created_at": float(m.get("created_at", 0) or 0),
    }


def _get_thought_sidecar(data_dir: str):
    """Process-lifetime ``ThoughtSidecar`` for ``data_dir`` (one per dir, memoized in ``_THOUGHT_SIDECAR``). Soft-
    fail → ``None`` (a missing sidecar degrades promotion to emit-only, it never breaks it).
    """
    sc = _THOUGHT_SIDECAR.get(data_dir)
    if sc is None:
        try:
            from titan_hcl.synthesis.thought_sidecar import ThoughtSidecar
            sc = ThoughtSidecar(data_dir)
            _THOUGHT_SIDECAR[data_dir] = sc
        except Exception as _sx:
            logger.warning(
                "[MemoryWorker] ThoughtSidecar init failed "
                "(promotion link degrades to emit-only): %s", _sx)
            sc = None
    return sc


def _anchor_promoted_node(node: dict, *, now: float, sidecar, ctx):
    """Anchor ONE promoted memory_node to the synthesis spine — the single promotion mechanic, shared by the LIVE
    meditation loop and the Phase-D backfill (D).
    """
    from titan_hcl.synthesis.promotion_anchor import HASH_VERSION, build_promotion_tx
    node_id = node.get("id")
    try:
        payload, tx_hash = build_promotion_tx(node, now=now)
    except Exception as _bx:
        logger.warning(
            "[MemoryWorker] build_promotion_tx failed node %s: %s", node_id, _bx)
        return None
    _send_msg(ctx.send_queue, bus.TIMECHAIN_COMMIT, ctx.name, "timechain", payload)
    try:
        with ctx.write_lock:
            ctx.memory.set_timechain_tx_hash(node_id, tx_hash)
    except Exception as _ux:
        logger.warning(
            "[MemoryWorker] stamp timechain_tx_hash node %s failed: %s",
            node_id, _ux)
    if sidecar is not None:
        # Felt-at-lived-time: the node carries the neuromod_context it was
        # lived under (chat-add / dream / inject); serialize to the sidecar `felt`
        # column so consolidation can compute the felt axis. None when absent.
        _nc = node.get("neuromod_context")
        _felt = json.dumps(_nc) if isinstance(_nc, dict) and _nc else None
        sidecar.put(
            tx_hash=tx_hash, node_id=node_id,
            user_prompt=node.get("user_prompt", "") or "",
            agent_response=node.get("agent_response", "") or "",
            memory_type=payload["thought_type"], fork=payload["fork"],
            ts=now, felt=_felt, hash_version=HASH_VERSION)
    return tx_hash


def _backfill_thought_sidecar(ctx, *, settle_s: float = 45.0,
                              batch_cap: int = 100000,
                              chunk: int = 1000,
                              chunk_pause_s: float = 1.0) -> None:
    """One-shot backfill: anchor PERSISTENT memory_nodes that predate (timechain_tx_hash IS NULL) into the spine — so
    Titan recalls + synthesizes over ALL its promoted memories, not just post-Phase-B ones.
    """
    # Settle wait (interruptible-style Event.wait, not a recv-loop sleep) so the
    # bus + timechain_worker are up before we emit the chain pointers.
    threading.Event().wait(settle_s)
    try:
        duckdb = getattr(ctx.memory, "_duckdb", None)
        if duckdb is None:
            logger.info(
                "[MemoryWorker] spine backfill: no _duckdb accessor — skipped")
            return
        with ctx.write_lock:
            rows = duckdb.get_nodes_by_status("persistent")
        pending = [
            r for r in rows
            if not (r.get("timechain_tx_hash") or "")
            and (r.get("user_prompt") or r.get("agent_response"))
        ]
        if not pending:
            logger.info(
                "[MemoryWorker] spine backfill: 0 unlinked persistent nodes "
                "(%d persistent total) — spine already complete", len(rows))
            return
        data_dir = os.environ.get("TITAN_DATA_DIR", "data")
        sidecar = _get_thought_sidecar(data_dir)
        todo = pending[:batch_cap]
        linked = 0
        for start in range(0, len(todo), max(1, chunk)):
            for node in todo[start:start + chunk]:
                now = node.get("created_at") or time.time()
                if _anchor_promoted_node(
                        node, now=float(now), sidecar=sidecar, ctx=ctx) is not None:
                    linked += 1
            # Drain pause between waves (skip after the final wave).
            if start + chunk < len(todo):
                threading.Event().wait(chunk_pause_s)
        logger.info(
            "[MemoryWorker] spine backfill: linked %d/%d unlinked persistent "
            "node(s) into the spine (cap=%d, chunk=%d) — indexer embeds them "
            "next tick", linked, len(pending), batch_cap, chunk)
    except Exception as e:
        logger.warning("[MemoryWorker] spine backfill failed: %s", e)


REFILL_AFTER_S = 120.0  # let the boot settle first


def _refill_vectors(ctx: WorkerContext) -> None:
    """Background thread: permanent memories without a vector get one. A failure is an error in the log and is tried
    again at the next start; nothing else depends on it.
    """
    threading.Event().wait(REFILL_AFTER_S)
    try:
        ctx.memory.refill_vectors()
    except Exception as e:  # noqa: BLE001
        logger.error("[MemoryWorker] refill of the memory index stopped: %s", e, exc_info=True)


def _handle_query(msg: dict, ctx: WorkerContext) -> None:
    """Dispatch QUERY to appropriate memory method and send response."""
    memory = ctx.memory
    send_queue = ctx.send_queue
    name = ctx.name
    config = ctx.config
    loop = ensure_thread_loop()

    payload = msg.get("payload", {})
    action = payload.get("action", "")
    rid = msg.get("rid")
    src = msg.get("src", "")

    try:
        if action == "query":
            text = payload.get("text", "")
            top_k = payload.get("top_k", 5)
            vec = payload.get("vec")
            if vec is not None:
                logger.info(
                    "[memory_worker] query: reusing precomputed embed-once vector (dim=%d) — skipping worker-side embed",
                    len(vec) if hasattr(vec, "__len__") else -1)
            cache_key = (text, int(top_k))
            results = None
            if ctx.query_cache is not None:
                results = ctx.query_cache.get(cache_key)
            if results is None:
                results = loop.run_until_complete(
                    asyncio.wait_for(
                        memory.query(text, top_k=top_k, vec=vec), timeout=30.0)
                )
                if ctx.query_cache is not None:
                    ctx.query_cache.set(cache_key, results)
            # ship the lean whitelisted shape — query() may still merge
            # raw _node_store dicts (full text + embeddings + internal fields);
            # only the fields consumers read go on the wire.
            lean = [_lean_memory_item(m) for m in (results or [])
                    if isinstance(m, dict)]
            _send_response(send_queue, name, src, {"results": lean}, rid)

        elif action == "count":
            count = memory.get_persistent_count()
            _send_response(send_queue, name, src, {"count": count}, rid)

        elif action == "find_pending_confirmation_nodes":
            _uid = payload.get("user_identifier", "")
            nodes = memory.find_pending_confirmation_nodes(_uid) or []
            if nodes:  # only log when a pending node is actually found (low-freq)
                logger.info("[MemoryWorker] find_pending_confirmation_nodes(%s) "
                            "→ %d pending node(s)", _uid, len(nodes))
            _send_response(send_queue, name, src, {"nodes": nodes}, rid)

        elif action == "graph_completion_search":
            # ASYNC core method → Kuzu graph traversal (no LLM).
            results = loop.run_until_complete(
                asyncio.wait_for(
                    memory.graph_completion_search(
                        payload.get("prompt", ""),
                        top_k=int(payload.get("top_k", 3))),
                    timeout=10.0))
            _send_response(send_queue, name, src,
                           {"results": results or []}, rid)

        elif action == "query_user_memories":
            # ASYNC core method → per-user recall (mempool + persistent).
            mems = loop.run_until_complete(
                asyncio.wait_for(
                    memory.query_user_memories(
                        payload.get("prompt", ""),
                        payload.get("user_id", ""),
                        limit=int(payload.get("limit", 3))),
                    timeout=10.0))
            _send_response(send_queue, name, src,
                           {"memories": mems or []}, rid)

        elif action == "fetch_mempool":
            mempool = loop.run_until_complete(memory.fetch_mempool()) or []
            # Apply decay before sending so weights are current
            for node in mempool:
                if isinstance(node, dict):
                    memory._apply_mempool_decay(node)
            # bound + lean shape (was raw dicts, unbounded by count).
            if len(mempool) > _MEMPOOL_WIRE_CAP:
                logger.warning(
                    "[MemoryWorker] fetch_mempool: %d nodes exceeds wire cap "
                    "%d — truncating reply (heaviest by weight kept)",
                    len(mempool), _MEMPOOL_WIRE_CAP)
                mempool = sorted(
                    mempool,
                    key=lambda n: float(n.get("mempool_weight", 0) or 0)
                    if isinstance(n, dict) else 0.0,
                    reverse=True)[:_MEMPOOL_WIRE_CAP]
            lean = [_lean_mempool_item(n) for n in mempool if isinstance(n, dict)]
            _send_response(send_queue, name, src, {"mempool": lean}, rid)

        elif action == "top_memories":
            n = payload.get("n", 5)
            top = memory.get_top_memories(n=n) or []
            # lean shape (was raw _node_store dicts). Bounded by n.
            lean = [_lean_memory_item(m) for m in top if isinstance(m, dict)]
            _send_response(send_queue, name, src, {"memories": lean}, rid)

        elif action == "top_memories_observatory":
            try:
                import re as _re
                _INJECTION_RE = _re.compile(r"^\[[A-Z_]+_INJECTION\]")

                def _is_injection(prompt: str) -> bool:
                    return bool(prompt) and _INJECTION_RE.match(prompt) is not None

                n = int(payload.get("n", 200))
                _t0 = time.time()
                # Fetch enough rows that n user-facing memories survive the
                # injection filter even when injections dominate the top.
                pcount = memory.get_persistent_count()
                fetch_n = max(pcount + 100, n * 10, 1000)
                raw_top = memory.get_top_memories(n=fetch_n) or []
                _t1 = time.time()
                # Filter internal injections + cap at n
                filtered = [
                    m for m in raw_top
                    if isinstance(m, dict)
                    and not _is_injection(m.get("user_prompt", ""))
                ][:n]
                _t2 = time.time()
                observatory_items = []
                for m in filtered:
                    # Whitelist: only fields the dashboard endpoint actually
                    # consumes. Embeddings + raw vectors + internal counters
                    # explicitly excluded.
                    observatory_items.append({
                        "id": str(m.get("id", "")),
                        "user_prompt": str(m.get("user_prompt", "")),
                        "agent_response": str(m.get("agent_response", "")),
                        "effective_weight": float(m.get("effective_weight", 1.0) or 1.0),
                        "emotional_intensity": int(m.get("emotional_intensity", 0) or 0),
                        "reinforcement_count": int(m.get("reinforcement_count", 0) or 0),
                        "created_at": float(m.get("created_at", 0) or 0),
                    })
                logger.info(
                    "[MemoryWorker] top_memories_observatory: fetched %d in %.0fms, "
                    "filtered_injections→%d in %.0fms, stripped→%d in %.0fms "
                    "(n_request=%d, fetch_n=%d, pcount=%d)",
                    len(raw_top), (_t1 - _t0) * 1000,
                    len(filtered), (_t2 - _t1) * 1000,
                    len(observatory_items), (time.time() - _t2) * 1000,
                    n, fetch_n, pcount)
                _send_response(send_queue, name, src,
                               {"memories": observatory_items,
                                "count": len(observatory_items)}, rid)
            except Exception as e:
                logger.warning(
                    "[MemoryWorker] top_memories_observatory failed: %s", e,
                    exc_info=True)
                _send_response(send_queue, name, src,
                               {"memories": [], "count": 0,
                                "error": str(e)}, rid)

        elif action == "fetch_mempool_observatory":
            # observatory-safe shape for
            # the mempool list (same stripping rationale as top_memories).
            full = loop.run_until_complete(memory.fetch_mempool()) or []
            for node in full:
                if isinstance(node, dict):
                    memory._apply_mempool_decay(node)
            full = [m for m in full if isinstance(m, dict)]
            # bound count (lean shape already) — no silent caps.
            if len(full) > _MEMPOOL_WIRE_CAP:
                logger.warning(
                    "[MemoryWorker] fetch_mempool_observatory: %d nodes exceeds "
                    "wire cap %d — truncating reply (heaviest by weight kept)",
                    len(full), _MEMPOOL_WIRE_CAP)
                full = sorted(
                    full,
                    key=lambda n: float(n.get("mempool_weight", 0) or 0),
                    reverse=True)[:_MEMPOOL_WIRE_CAP]
            observatory_items = [_lean_mempool_item(m) for m in full]
            _send_response(send_queue, name, src,
                           {"mempool": observatory_items,
                            "count": len(observatory_items)}, rid)

        elif action == "status":
            _send_response(send_queue, name, src, {
                "cognee_ready": getattr(memory, "_cognee_ready", False),  # kept for API compat
                "backend_ready": getattr(memory, "_cognee_ready", False),
                "persistent_count": memory.get_persistent_count(),
                "mempool_size": len(getattr(memory, "_mempool", [])),
            }, rid)

        elif action == "topology":
            # Compute topology server-side to avoid shipping _node_store over IPC
            from collections import Counter
            topic_keywords = payload.get("topic_keywords", {})
            cluster_counts = Counter()
            total = 0
            for v in memory._node_store.values():
                if v.get("type") != "MemoryNode" or v.get("status") != "persistent":
                    continue
                content = f"{v.get('user_prompt', '')} {v.get('agent_response', '')}".lower()
                words = set(content.split())
                best_cluster = "Uncategorized"
                best_overlap = 0
                for cname, kws in topic_keywords.items():
                    overlap = len(words & set(kws))
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_cluster = cname
                cluster_counts[best_cluster] += 1
                total += 1
            topology = {}
            for cluster, count in cluster_counts.most_common():
                pct = round((count / max(1, total)) * 100, 1)
                topology[cluster] = {"count": count, "percentage": pct}
            _send_response(send_queue, name, src, {
                "total_persistent": total,
                "clusters": topology,
            }, rid)

        elif action == "knowledge_graph":
            # Return Kuzu entity graph data for Observatory visualization
            limit = payload.get("limit", 200)
            try:
                graph = getattr(memory, "_graph", None)
                if not graph:
                    _send_response(send_queue, name, src, {"available": False}, rid)
                else:
                    stats = graph.get_stats()
                    total_entities = sum(stats.values())

                    table_meta = {
                        "Person": {"color": "#F5A623", "group": "universal"},
                        "Topic": {"color": "#4FC3F7", "group": "universal"},
                        "BodyEntity": {"color": "#66BB6A", "group": "body"},
                        "MindEntity": {"color": "#42A5F5", "group": "mind"},
                        "SpiritEntity": {"color": "#FFFFFF", "group": "spirit"},
                        "Media": {"color": "#AB47BC", "group": "universal"},
                    }

                    nodes = []
                    node_set = set()
                    for table, meta in table_meta.items():
                        per_table = max(10, limit // len(table_meta))
                        try:
                            qr = graph._conn.execute(
                                f"MATCH (e:{table}) RETURN e.name LIMIT {per_table}")
                            while qr.has_next():
                                row = qr.get_next()
                                n = str(row[0])
                                if n and n not in node_set:
                                    node_set.add(n)
                                    nodes.append({
                                        "id": n, "label": n, "table": table,
                                        "color": meta["color"], "group": meta["group"],
                                    })
                        except Exception:
                            pass

                    edges = []
                    for src_t in table_meta:
                        for dst_t in table_meta:
                            rel = f"REL_{src_t}_{dst_t}"
                            try:
                                qr = graph._conn.execute(
                                    f"MATCH (a:{src_t})-[r:{rel}]->(b:{dst_t}) "
                                    f"RETURN a.name, r.rel_type, b.name LIMIT 300")
                                while qr.has_next():
                                    row = qr.get_next()
                                    s, rt, d = str(row[0]), str(row[1]), str(row[2])
                                    if s in node_set and d in node_set:
                                        edges.append({"source": s, "target": d, "type": rt})
                            except Exception:
                                pass

                    _send_response(send_queue, name, src, {
                        "nodes": nodes, "edges": edges, "stats": stats,
                        "total_entities": total_entities, "total_edges": len(edges),
                        "available": True,
                    }, rid)
            except Exception as e:
                _send_response(send_queue, name, src, {
                    "available": False, "error": str(e),
                }, rid)

        elif action == "run_meditation":
            _t_med_start = time.time()
            logger.info("[MemoryWorker] [LAT] meditation t+0.000s: handler entered, running cycle...")
            try:
                from titan_hcl.logic.meditation import (
                    MeditationEpoch, _eel_weak_delta, classify_research_node,
                    memory_fingerprint)
                # Create a lightweight meditation instance
                med = MeditationEpoch(
                    memory_graph=memory,
                    network_client=None,  # TX-submission delegated via ANCHOR_REQUEST
                    config=config or {},
                )

                # Run simplified epoch (no TX submission inline; no studio, no social)
                candidates, fading, dead = loop.run_until_complete(memory.fetch_mempool_classified())
                total = len(candidates) + len(fading) + len(dead)
                logger.info(
                    "[MemoryWorker] [LAT] meditation t+%.3fs: fetch_mempool_classified done "
                    "(candidates=%d fading=%d dead=%d total=%d)",
                    time.time() - _t_med_start, len(candidates), len(fading), len(dead), total,
                )

                # Prune dead — write_lock serializes against writer pool
                # (PLAN). One lock acquire per node to keep contention
                # low and let writer-pool `add` interleave between prunes.
                _t_prune = time.time()
                pruned = 0
                for node in dead:
                    with ctx.write_lock:
                        loop.run_until_complete(memory.prune_mempool_node(node["id"]))
                    pruned += 1
                if dead:
                    logger.info(
                        "[MemoryWorker] [LAT] meditation t+%.3fs: pruned %d dead nodes in %.3fs",
                        time.time() - _t_med_start, pruned, time.time() - _t_prune,
                    )

                # Score candidates — collect promotion decisions WITHOUT
                # migrating yet, so the on-chain anchor TX (next step) can
                # cover the full set with a single state_root commit.
                _t_score_loop = time.time()
                promoted_nodes: list = []
                for _i, node in enumerate(candidates):
                    _send_heartbeat(send_queue, name)  # keep alive during long scoring loop
                    last_heartbeat = time.time()
                    # the person it was given to judges a researched
                    # answer, not the scorer. Disputed → let go (researched again
                    # when the topic returns); confirmed or unanswered → kept.
                    if "acquired:research" in (node.get("tags") or []):
                        _verdict, _cs = classify_research_node(node, _eel_weak_delta())
                        if _verdict == "promote":
                            promoted_nodes.append((node, 5))
                        else:
                            with ctx.write_lock:
                                loop.run_until_complete(memory.prune_mempool_node(node["id"]))
                            pruned += 1
                        logger.info(
                            "[MemoryWorker] meditation: researched node #%d → %s "
                            "(confirmation=%.2f)", _i, _verdict, _cs)
                        continue
                    _t_score_one = time.time()
                    try:
                        score, intensity = loop.run_until_complete(
                            asyncio.wait_for(med.get_hippocampus_score([node]), timeout=30.0)
                        )
                        logger.info(
                            "[MemoryWorker] [LAT] meditation t+%.3fs: scored node #%d in %.3fs "
                            "(score=%.2f, will_promote=%s)",
                            time.time() - _t_med_start, _i,
                            time.time() - _t_score_one, score, score >= 40.0,
                        )
                    except asyncio.TimeoutError:
                        logger.warning(
                            "[MemoryWorker] [LAT] meditation t+%.3fs: SCORE TIMEOUT node #%d (30s)",
                            time.time() - _t_med_start, _i,
                        )
                        continue
                    if score >= 40.0:
                        promoted_nodes.append((node, intensity))
                logger.info(
                    "[MemoryWorker] [LAT] meditation t+%.3fs: scoring loop done (%.3fs total, "
                    "promoted=%d/%d)",
                    time.time() - _t_med_start, time.time() - _t_score_loop,
                    len(promoted_nodes), len(candidates),
                )

                tx_signature = None
                anchor_error = None
                if promoted_nodes:
                    try:
                        import json as _json_anchor
                        payload_json = _json_anchor.dumps(
                            [{"id": n["id"], "prompt": n.get("user_prompt", "")}
                             for n, _ in promoted_nodes],
                            default=str,
                        )
                        state_root = memory_fingerprint([n for n, _ in promoted_nodes])

                        logger.info(
                            "[MemoryWorker] [LAT] meditation t+%.3fs: requesting on-chain anchor "
                            "(promoted=%d, root=%s, inner_timeout=120s)",
                            time.time() - _t_med_start,
                            len(promoted_nodes), state_root[:24],
                        )
                        _t_anchor = time.time()
                        anchor_result = _request_anchor_via_kernel(
                            ctx.in_flight, send_queue, name,
                            state_root, payload_json, len(promoted_nodes),
                            timeout=120.0,
                        )
                        logger.info(
                            "[MemoryWorker] [LAT] meditation t+%.3fs: anchor RPC returned in %.3fs "
                            "(tx_signature=%s, error=%s)",
                            time.time() - _t_med_start, time.time() - _t_anchor,
                            (anchor_result.get("tx_signature") or "")[:16],
                            anchor_result.get("error") or "",
                        )
                        tx_signature = anchor_result.get("tx_signature")
                        anchor_error = anchor_result.get("error")
                    except Exception as _ax_err:
                        anchor_error = f"anchor_local_exception: {_ax_err}"
                        logger.warning(
                            "[MemoryWorker] Anchor request failed locally: %s",
                            _ax_err,
                        )

                if tx_signature:
                    logger.info(
                        "[MemoryWorker] Vault anchor confirmed: sig=%s",
                        tx_signature[:24],
                    )
                elif promoted_nodes:
                    logger.warning(
                        "[MemoryWorker] Vault anchor TX not landed (error=%s)"
                        " — promoted nodes migrate with sig=MEDITATION_LOCAL"
                        " for this cycle",
                        anchor_error or "no_recv_queue",
                    )

                # Migrate all promoted nodes with the resolved signature.
                # Per-node write_lock acquire (PLAN) — lets writer-pool
                # `add` actions interleave between migrations.
                _t_migrate_loop = time.time()
                sig_for_migration = tx_signature or "MEDITATION_LOCAL"
                for _i, (node, intensity) in enumerate(promoted_nodes):
                    _t_mig_one = time.time()
                    with ctx.write_lock:
                        loop.run_until_complete(
                            memory.migrate_to_persistent(
                                node["id"], sig_for_migration, intensity,
                            )
                        )
                    logger.info(
                        "[MemoryWorker] [LAT] meditation t+%.3fs: migrated node #%d in %.3fs "
                        "(FAISS embed + Kuzu cognify)",
                        time.time() - _t_med_start, _i, time.time() - _t_mig_one,
                    )
                promoted = len(promoted_nodes)
                if promoted_nodes:
                    logger.info(
                        "[MemoryWorker] [LAT] meditation t+%.3fs: migration loop done in %.3fs",
                        time.time() - _t_med_start, time.time() - _t_migrate_loop,
                    )

                # Consolidate Cognee (can be very slow — 120s timeout).
                # write_lock around the FAISS save phase (PLAN).
                _send_heartbeat(send_queue, name)
                _t_consolidate = time.time()
                try:
                    with ctx.write_lock:
                        consolidated = loop.run_until_complete(
                            asyncio.wait_for(memory.consolidate(), timeout=120.0)
                        )
                    logger.info(
                        "[MemoryWorker] [LAT] meditation t+%.3fs: consolidate done in %.3fs "
                        "(now no-op = FAISS save only)",
                        time.time() - _t_med_start, time.time() - _t_consolidate,
                    )
                except asyncio.TimeoutError:
                    logger.warning("[MemoryWorker] Cognee consolidation timed out (120s)")
                    consolidated = False

                try:
                    _persistent_count = memory.get_persistent_count()
                except Exception:
                    _persistent_count = 0
                result = {
                    "success": True,
                    "total_mempool": total,
                    "promoted": promoted,
                    "pruned": pruned,
                    "fading": len(fading),
                    "consolidated": consolidated,
                    "persistent_count": _persistent_count,
                }
                logger.info(
                    "[MemoryWorker] [LAT] meditation t+%.3fs: HANDLER COMPLETE — "
                    "promoted=%d pruned=%d fading=%d consolidated=%s",
                    time.time() - _t_med_start,
                    promoted, pruned, len(fading), consolidated,
                )

                # TimeChain: meditation cycle → episodic fork (lifecycle event)
                if promoted > 0 or pruned > 0:
                    _send_msg(send_queue, bus.TIMECHAIN_COMMIT, name, "timechain", {
                        "fork": "episodic",
                        "thought_type": "episodic",
                        "source": "meditation",
                        "content": {
                            "event": "MEDITATION_COMPLETE",
                            "promoted": promoted,
                            "pruned": pruned,
                            "fading": len(fading),
                            "total_mempool": total,
                            "consolidated": consolidated,
                        },
                        "significance": min(1.0, 0.3 + promoted * 0.1),
                        "novelty": 0.4,
                        "coherence": 0.5,
                        "tags": ["meditation", "memory_promotion"],
                        "neuromods": {},
                        "chi_available": 0.5,
                        "attention": 0.5,
                        "i_confidence": 0.5,
                        "chi_coherence": 0.3,
                    })

                if promoted_nodes:
                    _sidecar = _get_thought_sidecar(
                        os.environ.get("TITAN_DATA_DIR", "data"))
                    for _node, _intensity in promoted_nodes:
                        _anchor_promoted_node(
                            _node, now=time.time(), sidecar=_sidecar, ctx=ctx)

                _send_response(send_queue, name, src, result, rid)
            except Exception as e:
                logger.error("[MemoryWorker] Meditation failed: %s", e, exc_info=True)
                _send_response(send_queue, name, src, {"success": False, "error": str(e)}, rid)

        else:
            logger.warning("[MemoryWorker] Unknown action: %s", action)
            _send_response(send_queue, name, src, {"error": f"unknown action: {action}"}, rid)

    except asyncio.TimeoutError:
        logger.error("[MemoryWorker] Timeout handling %s (operation exceeded its timeout)",
                     action, exc_info=True)
        _send_response(send_queue, name, src,
                       {"error": f"timeout handling {action}"}, rid)
    except Exception as e:
        # Defensive: use type name if str(e) is empty (some exception classes do this)
        err_msg = str(e) or type(e).__name__
        logger.error("[MemoryWorker] Error handling %s: %s", action, err_msg, exc_info=True)
        _send_response(send_queue, name, src, {"error": err_msg}, rid)


def _handle_memory_add(msg: dict, ctx: WorkerContext) -> None:
    """Handle bus.MEMORY_ADD event — one-way write to inject_memory."""
    payload = msg.get("payload", {}) or {}
    text = payload.get("text", "")
    source = payload.get("source", "bus")
    weight = float(payload.get("weight", 1.0))
    neuromod_context = payload.get("neuromod_context") or None
    if not text:
        logger.debug("[MemoryWorker] MEMORY_ADD ignored (empty text)")
        return
    try:
        loop = ensure_thread_loop()
        with ctx.write_lock:
            loop.run_until_complete(
                ctx.memory.inject_memory(
                    text=text, source=source, weight=weight,
                    neuromod_context=neuromod_context,
                )
            )
        logger.info(
            "[MemoryWorker] MEMORY_ADD injected (source=%s, weight=%.2f, "
            "text_len=%d, felt=%s)",
            source, weight, len(text), bool(neuromod_context),
        )
    except Exception as e:
        logger.warning("[MemoryWorker] MEMORY_ADD handler error: %s", e,
                       exc_info=True)


def _handle_mempool_add(msg: dict, ctx: WorkerContext) -> None:
    """Handle bus.MEMORY_MEMPOOL_ADD event — one-way fire-and-forget mempool write."""
    payload = msg.get("payload", {}) or {}
    user_prompt = payload.get("user_prompt", "")
    agent_response = payload.get("agent_response", "")
    user_identifier = payload.get("user_identifier", "Anonymous")
    neuromod_context = payload.get("neuromod_context")  # felt-at-lived-time
    source = payload.get("source")        # provenance (e.g. "soul_diary")
    tags = payload.get("tags")            # advisory tags carried onto the node
    if not user_prompt and not agent_response:
        logger.debug("[MemoryWorker] MEMORY_MEMPOOL_ADD ignored (empty)")
        return
    try:
        loop = ensure_thread_loop()
        with ctx.write_lock:
            loop.run_until_complete(
                ctx.memory.add_to_mempool(
                    user_prompt, agent_response,
                    user_identifier=user_identifier,
                    neuromod_context=neuromod_context,
                    tags=tags, source=source,
                )
            )
        logger.info(
            "[MemoryWorker] MEMORY_MEMPOOL_ADD persisted "
            "(user=%s, prompt_len=%d, response_len=%d)",
            user_identifier[:24], len(user_prompt), len(agent_response),
        )
    except Exception as e:
        logger.warning("[MemoryWorker] MEMORY_MEMPOOL_ADD handler error: %s",
                       e, exc_info=True)


def _handle_reinforce_node(msg: dict, ctx: WorkerContext) -> None:
    """Handle bus.MEMORY_REINFORCE_NODE — one-way EEL-A2 confirm/dispute write."""
    payload = msg.get("payload", {}) or {}
    node_id = payload.get("node_id")
    delta = payload.get("delta")
    if node_id is None:
        logger.debug("[MemoryWorker] MEMORY_REINFORCE_NODE ignored (no node_id)")
        return
    try:
        with ctx.write_lock:
            ctx.memory.reinforce_mempool_node(int(node_id), delta)
        logger.info("[MemoryWorker] MEMORY_REINFORCE_NODE node=%s delta=%s",
                    node_id, delta)
    except Exception as e:
        logger.warning("[MemoryWorker] MEMORY_REINFORCE_NODE handler error: %s",
                       e, exc_info=True)


def _handle_tick_confirmation(msg: dict, ctx: WorkerContext) -> None:
    """Handle bus.MEMORY_TICK_CONFIRMATION — one-way EEL-A2 neutral-turn write."""
    payload = msg.get("payload", {}) or {}
    node_id = payload.get("node_id")
    weak_delta = payload.get("weak_delta")
    if node_id is None:
        logger.debug("[MemoryWorker] MEMORY_TICK_CONFIRMATION ignored (no node_id)")
        return
    try:
        with ctx.write_lock:
            status = ctx.memory.tick_confirmation_window(
                int(node_id), float(weak_delta))
        logger.info("[MemoryWorker] MEMORY_TICK_CONFIRMATION node=%s → %s",
                    node_id, status)
    except Exception as e:
        logger.warning("[MemoryWorker] MEMORY_TICK_CONFIRMATION handler error: %s",
                       e, exc_info=True)


def _handle_memory_ingest_request(msg: dict, ctx: WorkerContext) -> None:
    """Handle bus.MEMORY_INGEST_REQUEST event — replacement for the work-RPC `add` action. One-way write to
    inject_memory; on success or failure publishes a `bus.MEMORY_INGEST_COMPLETED` broadcast carrying the original
    `request_id` so subscribers (`memory_proxy.add_memory_with_ completion`) can correlate by request_id and
    resolve their Future.
    """
    payload = msg.get("payload", {}) or {}
    request_id = payload.get("request_id", "")
    text = payload.get("text", "")
    source = payload.get("source", "bus")
    weight = float(payload.get("weight", 1.0))
    neuromod_context = payload.get("neuromod_context")

    if not request_id:
        # No correlation id — caller can't filter the COMPLETED broadcast
        # back to anything specific. Honour the write but don't broadcast
        # an unfilterable completion (would noise every subscriber).
        logger.warning(
            "[MemoryWorker] MEMORY_INGEST_REQUEST received without request_id "
            "(source=%s, text_len=%d) — performing write but skipping "
            "COMPLETED broadcast", source, len(text))

    if not text:
        logger.debug("[MemoryWorker] MEMORY_INGEST_REQUEST ignored (empty text)")
        if request_id:
            _send_msg(ctx.send_queue, bus.MEMORY_INGEST_COMPLETED, ctx.name, "all", {
                "request_id": request_id,
                "success": False,
                "source": source,
                "error": "empty text",
            })
        return

    try:
        loop = ensure_thread_loop()
        with ctx.write_lock:
            result = loop.run_until_complete(
                ctx.memory.inject_memory(
                    text=text, source=source, weight=weight,
                    neuromod_context=neuromod_context,
                )
            )
        if not isinstance(result, dict):
            result = {"node_id": None, "weight": weight}
        logger.info(
            "[MemoryWorker] MEMORY_INGEST_REQUEST injected "
            "(request_id=%s, source=%s, weight=%.2f, node_id=%s, text_len=%d)",
            request_id[:8] if request_id else "(none)", source, weight,
            result.get("node_id"), len(text),
        )
        if request_id:
            _send_msg(ctx.send_queue, bus.MEMORY_INGEST_COMPLETED, ctx.name, "all", {
                "request_id": request_id,
                "success": True,
                "source": source,
                "node_id": result.get("node_id"),
                "weight": result.get("weight"),
                "status": result.get("status"),
                "cognified": result.get("cognified"),
            })
    except Exception as e:
        logger.warning(
            "[MemoryWorker] MEMORY_INGEST_REQUEST handler error "
            "(request_id=%s, source=%s): %s",
            request_id[:8] if request_id else "(none)", source, e, exc_info=True)
        if request_id:
            _send_msg(ctx.send_queue, bus.MEMORY_INGEST_COMPLETED, ctx.name, "all", {
                "request_id": request_id,
                "success": False,
                "source": source,
                "error": f"{type(e).__name__}: {e}",
            })


def _send_msg(send_queue, msg_type: str, src: str, dst: str, payload: dict, rid: str = None) -> None:
    """Send a message via the send queue (worker→bus)."""
    try:
        send_queue.put_nowait({
            "type": msg_type,
            "src": src,
            "dst": dst,
            "ts": time.time(),
            "rid": rid,
            "payload": payload,
        })
    except Exception:
        from titan_hcl.bus import record_send_drop
        record_send_drop(src, dst, msg_type)


def _request_anchor_via_kernel(
    in_flight: InFlightRegistry, send_queue, name: str,
    state_root: str, payload_json: str, promoted_count: int,
    timeout: float = 120.0,
) -> dict:
    """Bus-bridge: ask kernel main process to submit the on-chain vault TX."""
    import uuid
    from concurrent.futures import TimeoutError as _FutureTimeoutError

    rid = uuid.uuid4().hex
    fut = in_flight.register(rid)

    _t_emit = time.time()
    _send_msg(send_queue, bus.ANCHOR_REQUEST, name, "kernel", {
        "state_root": state_root,
        "payload": payload_json,
        "promoted_count": promoted_count,
        "ts": _t_emit,
    }, rid=rid)
    logger.info(
        "[MemoryWorker] [LAT] anchor_request emitted: rid=%s ts=%.6f "
        "(waiting up to %.0fs via in-flight registry)",
        rid[:8], _t_emit, timeout,
    )

    # Bounded wait with periodic heartbeats so Guardian doesn't kill us
    # during long TX waits. Loop in ≤3s slices to interleave heartbeats.
    deadline = time.time() + timeout
    last_hb = 0.0
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            in_flight.cancel(rid)
            logger.warning(
                "[MemoryWorker] [LAT] anchor_request timeout: rid=%s "
                "after %.1fs (no kernel RESPONSE)",
                rid[:8], timeout,
            )
            return {"error": "anchor_request_timeout"}
        try:
            reply = fut.result(timeout=min(3.0, remaining))
        except _FutureTimeoutError:
            if time.time() - last_hb > 3.0:
                _send_heartbeat(send_queue, name)
                last_hb = time.time()
            continue
        logger.info(
            "[MemoryWorker] [LAT] anchor_response received: rid=%s "
            "round_trip=%.3fs",
            rid[:8], time.time() - _t_emit,
        )
        return reply.get("payload", {}) or {}


def _send_response(send_queue, src: str, dst: str, payload: dict, rid: str) -> None:
    """Send a RESPONSE message back."""
    _send_msg(send_queue, bus.RESPONSE, src, dst, payload, rid)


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
