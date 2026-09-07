""""""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional

from titan_hcl import bus

logger = logging.getLogger(__name__)


# Resolver dispatch timeout matches MetaService._dispatch_timeout_s default.
# Could be wired from config — kept as a module constant here so resolvers
# can be unit-tested without a full MetaService instance.
_RESOLVER_DISPATCH_TIMEOUT_S = 5.0


# ── Shared async dispatch helper ─────────────────────────────────────


def _make_bus_dispatch_resolver(
    *,
    category: str,
    bus_event: str,
    dst_worker: str,
    valid_names: Optional[set] = None,
    payload_kind: Optional[str] = None,
    src_name: str = "meta_service",
    send_queue: Any,
    pending_registry: Any,
    timeout_s: float = _RESOLVER_DISPATCH_TIMEOUT_S,
) -> Callable:
    """Build an async resolver coroutine that publishes a bus event with a fresh correlation_id and awaits the
    matching response Future.
    """
    def _factory():
        async def _resolve(name: str, ctx: Optional[dict] = None
                           ) -> Dict[str, Any]:
            name = (name or "").strip()
            ctx = ctx or {}
            recruiter = f"{category}.{name}" if name else category

            # Optional name validation (early rejection for unknown
            # primitive sub-keys — cheap, doesn't burn bus traffic).
            if valid_names is not None and name and name not in valid_names:
                return {
                    "success": False,
                    "output": None,
                    "recruiter": recruiter,
                    "reason": f"unknown_name:{name}",
                }

            # Generate correlation_id + register pending Future BEFORE
            # publishing so a fast response can't race ahead.
            cid = pending_registry.next_correlation_id()
            fut = pending_registry.register(cid, meta={
                "category": category,
                "kind": payload_kind,
                "name": name,
            })

            # Build the bus payload. CGN_KNOWLEDGE_REQ carries `kind`
            # discriminator + name + context; TIMECHAIN_QUERY carries
            # query parameters lifted from ctx.
            if bus_event == bus.CGN_KNOWLEDGE_REQ:
                payload = {
                    "kind": payload_kind,
                    "name": name,
                    "correlation_id": cid,
                    "consumer_id": ctx.get("consumer_id", ""),
                    "question_type": ctx.get("question_type", ""),
                    "primitive": ctx.get("primitive", ""),
                    "sub_mode": ctx.get("sub_mode", ""),
                    "context_vector": ctx.get("context_vector") or [],
                    # Per spirit_worker legacy compat — populate
                    # requestor + topic for spirit_worker-hosted kinds
                    # that share the handler path.
                    "requestor": "meta_service",
                    "topic": ctx.get("payload_snippet", "")[:64],
                }
            elif bus_event == bus.TIMECHAIN_QUERY:
                payload = {
                    "op": name or "recall",  # recall/check/compare/aggregate/similar
                    "correlation_id": cid,
                    "consumer_id": ctx.get("consumer_id", ""),
                    "question_type": ctx.get("question_type", ""),
                    "topic": ctx.get("payload_snippet", "")[:64],
                    "limit": 10,
                }
            else:
                payload = {
                    "correlation_id": cid,
                    "name": name,
                    "ctx": ctx,
                }

            try:
                send_queue.put_nowait({
                    "type": bus_event,
                    "src": src_name,
                    "dst": dst_worker,
                    "payload": payload,
                })
            except Exception as e:
                pending_registry.discard(cid)
                logger.warning(
                    "[meta_resolvers] %s publish to dst=%s failed: %s",
                    category, dst_worker, e)
                return {
                    "success": False,
                    "output": None,
                    "recruiter": recruiter,
                    "reason": f"publish_failed: {type(e).__name__}",
                    "failure_mode": "resolver_error",
                }

            # Await the response Future. Timeout per Preamble.
            try:
                response = await asyncio.wait_for(fut, timeout=timeout_s)
            except asyncio.TimeoutError:
                pending_registry.discard(cid)
                return {
                    "success": False,
                    "output": None,
                    "recruiter": recruiter,
                    "reason": "dispatch_timeout",
                    "failure_mode": "resolver_timeout",
                }

            # MetaService.sweep_timeouts() resolves stale futures with a
            # synthetic _timeout=True marker. Surface that as
            # failure_mode=resolver_timeout too.
            if isinstance(response, dict) and response.get("_timeout"):
                return {
                    "success": False,
                    "output": None,
                    "recruiter": recruiter,
                    "reason": "sweep_timeout",
                    "failure_mode": "resolver_timeout",
                }

            # Successful response — unwrap the worker's output field if
            # present (handlers wrap output
            # response.output; legacy paths may put it at top-level).
            if isinstance(response, dict):
                handler_output = response.get("output", response)
                handler_failure = response.get("failure")
                if handler_failure:
                    return {
                        "success": False,
                        "output": handler_output,
                        "recruiter": recruiter,
                        "reason": f"worker_reported_failure:{handler_failure}",
                    }
            else:
                handler_output = response

            return {
                "success": True,
                "output": handler_output,
                "recruiter": recruiter,
                "reason": "live_dispatch",
            }

        return _resolve

    return _factory()




def _make_reasoning_resolver(send_queue, pending_registry) -> Callable:
    """reasoning.{DECOMPOSE,COMPARE,CONTRAST,IF_THEN,ANALOGIZE,GENERALIZE, consistency_check} — dispatches to
    cognitive_worker.
    """
    return _make_bus_dispatch_resolver(
        category="reasoning",
        bus_event=bus.CGN_KNOWLEDGE_REQ,
        dst_worker="cognitive_worker",
        payload_kind="reasoning",
        valid_names={"DECOMPOSE", "COMPARE", "CONTRAST", "IF_THEN",
                     "ANALOGIZE", "GENERALIZE", "consistency_check"},
        send_queue=send_queue,
        pending_registry=pending_registry,
    )


def _make_pattern_primitives_resolver(send_queue, pending_registry) -> Callable:
    """pattern_primitives.{extract_structure,merge,abstract,match,extrapolate} — dispatches to cognitive_worker."""
    return _make_bus_dispatch_resolver(
        category="pattern_primitives",
        bus_event=bus.CGN_KNOWLEDGE_REQ,
        dst_worker="cognitive_worker",
        payload_kind="pattern_primitives",
        valid_names={"extract_structure", "merge", "abstract",
                     "match", "extrapolate"},
        send_queue=send_queue,
        pending_registry=pending_registry,
    )


def _make_language_reasoner_resolver(send_queue, pending_registry) -> Callable:
    """language_reasoner.{formulate_query,...} — dispatches to cognitive_worker as a TRANSITIONAL target (no
    extracted language_worker yet per L2 separation strategy). Retargets when language_worker carve-out ships.
    """
    return _make_bus_dispatch_resolver(
        category="language_reasoner",
        bus_event=bus.CGN_KNOWLEDGE_REQ,
        dst_worker="cognitive_worker",
        payload_kind="language",
        send_queue=send_queue,
        pending_registry=pending_registry,
    )


def _make_meta_wisdom_resolver(send_queue, pending_registry) -> Callable:
    """NOT routed through spirit_worker per retirement."""
    return _make_bus_dispatch_resolver(
        category="meta_wisdom",
        bus_event=bus.CGN_KNOWLEDGE_REQ,
        dst_worker="cognitive_worker",
        payload_kind="meta_wisdom",
        valid_names={"query_by_embedding", "store_wisdom"},
        send_queue=send_queue,
        pending_registry=pending_registry,
    )


def _make_chain_archive_resolver(send_queue, pending_registry) -> Callable:
    """chain_archive.{query,...} — dispatches to cognitive_worker (which owns the chain_archive DB)."""
    return _make_bus_dispatch_resolver(
        category="chain_archive",
        bus_event=bus.CGN_KNOWLEDGE_REQ,
        dst_worker="cognitive_worker",
        payload_kind="chain_archive",
        send_queue=send_queue,
        pending_registry=pending_registry,
    )


def _make_episodic_memory_resolver(send_queue, pending_registry) -> Callable:
    """Canonical home for episodic memory queries."""
    return _make_bus_dispatch_resolver(
        category="episodic_memory",
        bus_event=bus.CGN_KNOWLEDGE_REQ,
        dst_worker="memory",  # ModuleSpec name="memory" per plugin.py:638
        payload_kind="episodic_memory",
        send_queue=send_queue,
        pending_registry=pending_registry,
    )


def _make_semantic_graph_resolver(send_queue, pending_registry) -> Callable:
    """semantic_graph.neighbors — dispatches to memory_worker (Kuzu graph is owned by memory_worker)."""
    return _make_bus_dispatch_resolver(
        category="semantic_graph",
        bus_event=bus.CGN_KNOWLEDGE_REQ,
        dst_worker="memory",  # ModuleSpec name="memory" per plugin.py:638
        payload_kind="semantic_graph",
        send_queue=send_queue,
        pending_registry=pending_registry,
    )


def _make_prediction_engine_resolver(send_queue, pending_registry) -> Callable:
    """prediction_engine (bare) — dispatches to self_reflection_worker ( commit B8 canonical home for
    PredictionEngine).
    """
    return _make_bus_dispatch_resolver(
        category="prediction_engine",
        bus_event=bus.CGN_KNOWLEDGE_REQ,
        dst_worker="self_reflection_worker",  # Fix3: bus name per plugin.py:978
        payload_kind="prediction",
        send_queue=send_queue,
        pending_registry=pending_registry,
    )


def _make_self_reasoning_resolver(send_queue, pending_registry) -> Callable:
    """self_reasoning.{predict,meta_audit} — dispatches to self_reflection_worker."""
    return _make_bus_dispatch_resolver(
        category="self_reasoning",
        bus_event=bus.CGN_KNOWLEDGE_REQ,
        dst_worker="self_reflection_worker",  # Fix3: bus name per plugin.py:978
        payload_kind="self_reasoning",
        valid_names={"predict", "meta_audit"},
        send_queue=send_queue,
        pending_registry=pending_registry,
    )


def _make_timechain_resolver(send_queue, pending_registry) -> Callable:
    """timechain.{recall,check,compare,aggregate,similar} — dispatches via existing TIMECHAIN_QUERY bus event to
    kernel-rs ( L1).
    """
    return _make_bus_dispatch_resolver(
        category="timechain",
        bus_event=bus.TIMECHAIN_QUERY,
        dst_worker="timechain",  # Fix3: ModuleSpec name="timechain" per plugin.py:1404 (NOT kernel-rs — TIMECHAIN_QUERY is handled by timechain_worker)
        payload_kind=None,  # TIMECHAIN_QUERY doesn't use `kind`
        valid_names={"recall", "check", "compare", "aggregate", "similar"},
        send_queue=send_queue,
        pending_registry=pending_registry,
    )


# ──: RECALL → EngineRecall in-process routing ────

_GRANULARITY_BY_CATEGORY: Dict[str, str] = {
    "episodic_memory": "turn",
    "semantic_graph": "concept",
    "chain_archive": "archive",
}


def _query_text_from_ctx(ctx: Optional[dict]) -> str:
    ctx = ctx or {}
    for key in ("query_text", "payload_snippet", "topic", "question"):
        v = ctx.get(key)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def _make_engine_recall_resolver(
    *,
    category: str,
    granularity: str,
    engine_recall: Any,
    legacy_resolver: Callable,
    soft_fallback: bool,
) -> Callable:
    """Wrap a legacy bus-dispatch resolver so RECALL resolves in-process through the SC-op-backed EngineRecall first.
    On a None result (engine disabled / no embedder / fork empty / failure) the wrapper falls back to the legacy
    bus resolver ONLY while `soft_fallback` is True (the parity-soak window; removed at cascade-close).
    EngineRecall.recall is sync + in-process (read-only handles, watermark-gated activation — NO sync
    bus.request).
    """

    async def _resolve(name: str, ctx: Optional[dict] = None) -> Dict[str, Any]:
        recruiter = f"{category}.{(name or '').strip()}" if name else category
        query = _query_text_from_ctx(ctx)
        results = None
        if query:
            try:
                results = engine_recall.recall(query, granularity=granularity)
            except Exception as exc:  # pragma: no cover — defensive
                logger.warning(
                    "[meta_resolvers] EngineRecall(%s) raised: %s",
                    granularity, exc,
                )
                results = None
        if results is not None:
            import dataclasses
            out = [
                dataclasses.asdict(r) if dataclasses.is_dataclass(r) else r
                for r in results
            ]
            return {
                "success": True,
                "output": out,
                "recruiter": recruiter,
                "reason": f"engine_recall:{granularity}",
            }
        if soft_fallback:
            return await legacy_resolver(name, ctx)
        return {
            "success": False,
            "output": None,
            "recruiter": recruiter,
            "reason": f"engine_recall_empty:{granularity}",
        }

    return _resolve


# ── Category factory map ──────────────────────────────────────────────


_CATEGORY_FACTORIES: Dict[str, Callable[..., Callable]] = {
    "reasoning": _make_reasoning_resolver,
    "pattern_primitives": _make_pattern_primitives_resolver,
    "language_reasoner": _make_language_reasoner_resolver,
    "meta_wisdom": _make_meta_wisdom_resolver,
    "chain_archive": _make_chain_archive_resolver,
    "episodic_memory": _make_episodic_memory_resolver,
    "semantic_graph": _make_semantic_graph_resolver,
    "prediction_engine": _make_prediction_engine_resolver,
    "self_reasoning": _make_self_reasoning_resolver,
    "timechain": _make_timechain_resolver,
}


def register_default_resolvers(
    recruitment: Any,
    send_queue: Any = None,
    pending_registry: Any = None,
    reasoning_engine: Any = None,
    engine_recall: Any = None,
    recall_engine_enabled: bool = True,
    recall_soft_fallback: bool = True,
) -> Dict[str, bool]:
    """Returns dict {category: registered_bool}."""
    registered: Dict[str, bool] = {}
    if recruitment is None:
        logger.warning(
            "[meta_resolvers] register_default_resolvers called with "
            "recruitment=None — skipping")
        return registered

    if send_queue is None or pending_registry is None:
        logger.warning(
            "[meta_resolvers] send_queue=%s pending_registry=%s — "
            "registering graceful-error resolvers (Session 3 dispatch "
            "needs both wired)",
            "wired" if send_queue is not None else "None",
            "wired" if pending_registry is not None else "None")
        for category in _CATEGORY_FACTORIES.keys():
            recruitment.register_resolver(
                category, _make_unavailable_resolver(category))
            registered[category] = True
        return registered

    use_engine = engine_recall is not None and recall_engine_enabled
    for category, factory in _CATEGORY_FACTORIES.items():
        try:
            resolver = factory(
                send_queue=send_queue,
                pending_registry=pending_registry,
            )
            # route RECALL categories through EngineRecall
            # in-process, with parity-soak fallback to the legacy resolver.
            if use_engine and category in _GRANULARITY_BY_CATEGORY:
                resolver = _make_engine_recall_resolver(
                    category=category,
                    granularity=_GRANULARITY_BY_CATEGORY[category],
                    engine_recall=engine_recall,
                    legacy_resolver=resolver,
                    soft_fallback=recall_soft_fallback,
                )
            recruitment.register_resolver(category, resolver)
            registered[category] = True
        except Exception as e:
            logger.warning(
                "[meta_resolvers] register %s failed: %s", category, e)
            registered[category] = False

    if use_engine:
        logger.info(
            "[meta_resolvers]: RECALL operator wired to EngineRecall for %s (soft_fallback=%s)",
            sorted(_GRANULARITY_BY_CATEGORY.keys()), recall_soft_fallback,
        )

    logger.info(
        "[meta_resolvers] Session 3 LIVE resolver registration: %d/%d "
        "categories bound (async bus-dispatch via correlation_id Futures)",
        sum(1 for v in registered.values() if v),
        len(_CATEGORY_FACTORIES))
    return registered


def _make_unavailable_resolver(category: str) -> Callable:
    """Sync fallback resolver that always reports unavailable — used when send_queue / pending_registry aren't wired
    (boot bring-up window or test harness).
    """
    def _resolve(name: str, ctx: Optional[dict] = None) -> Optional[dict]:
        return {
            "success": False,
            "output": None,
            "recruiter": f"{category}.{name or ''}",
            "reason": "dispatch_infrastructure_not_wired",
            "failure_mode": "resolver_unavailable",
        }
    return _resolve


def get_supported_categories() -> list:
    """Return the list of categories this module can resolve. Used by tests + /v4/meta-service/recruitment for
    honesty checks.
    """
    return sorted(_CATEGORY_FACTORIES.keys())
