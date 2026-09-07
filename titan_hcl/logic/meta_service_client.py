"""Meta-Reasoning Consumer Service — shared client helper."""
from __future__ import annotations

import logging
import time
import uuid
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)

# ── Schema constants (stable contract — keep in sync with) ────

# Question-type enum. Meta-service rejects unknown types at the
# aggregator so typos here surface immediately.
KNOWN_QUESTION_TYPES = frozenset({
    "formulate_strategy",
    "recall_context",
    "evaluate_option",
    "evaluate_trajectory",
    "hypothesize_cause",
    "synthesize_insight",
    "break_impasse",
    "introspect_state",
    "spirit_self_nudge",
})

# Consumer IDs. Must match [meta_service_interface.consumer_home_worker]
# keys in titan_params.toml — validator checks both in tests.
KNOWN_CONSUMERS = frozenset({
    "social",
    "language",
    "knowledge",
    "reasoning",
    "coding",
    "self_model",
    "emotional",
    "dreaming",
    "reflection",
})

# Failure modes returned in META_REASON_RESPONSE.failure_mode.
FAILURE_MODES = frozenset({
    "timeout_budget",
    "low_confidence",
    "rate_limited",
    "recursion_cap",
    "impasse_hit",
    "not_yet_implemented",
    "resolver_unavailable",     # no resolver registered for the dispatched category
    "resolver_timeout",         # dispatch published but response did not arrive in time
    "resolver_error",           # resolver raised an exception during dispatch
})

# Context vector must be exactly this wide.
CONTEXT_VECTOR_DIM = 30

# Outcome reward hard bounds.
OUTCOME_REWARD_MIN = -1.0
OUTCOME_REWARD_MAX = 1.0

# Bus message type constants (mirrored here so consumers can import in one
# place without needing to know bus.py layout). Must stay identical.
MSG_META_REASON_REQUEST = "META_REASON_REQUEST"
MSG_META_REASON_RESPONSE = "META_REASON_RESPONSE"
MSG_META_REASON_OUTCOME = "META_REASON_OUTCOME"

_response_handlers: Dict[str, Callable[[dict], None]] = {}


# ─────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────

def send_meta_request(
    consumer_id: str,
    question_type: str,
    context_vector: list,
    time_budget_ms: int,
    constraints: Optional[dict] = None,
    payload_snippet: str = "",
    send_queue=None,
    src: str = "",
    grounding_payload: Optional[dict] = None,
) -> str:
    """Emit META_REASON_REQUEST via the consumer's send_queue."""
    if consumer_id not in KNOWN_CONSUMERS:
        raise ValueError(
            f"meta_service_client: unknown consumer_id={consumer_id!r}, "
            f"expected one of {sorted(KNOWN_CONSUMERS)}")
    if question_type not in KNOWN_QUESTION_TYPES:
        raise ValueError(
            f"meta_service_client: unknown question_type={question_type!r}, "
            f"expected one of {sorted(KNOWN_QUESTION_TYPES)}")
    if not isinstance(context_vector, list) or len(context_vector) != CONTEXT_VECTOR_DIM:
        raise ValueError(
            f"meta_service_client: context_vector must be list of length "
            f"{CONTEXT_VECTOR_DIM}, got {type(context_vector).__name__} "
            f"len={len(context_vector) if hasattr(context_vector, '__len__') else '?'}")
    if not isinstance(time_budget_ms, int) or time_budget_ms <= 0:
        raise ValueError(
            f"meta_service_client: time_budget_ms must be positive int, got {time_budget_ms!r} (no default)")

    request_id = str(uuid.uuid4())
    payload = {
        "consumer_id": consumer_id,
        "question_type": question_type,
        "context_vector": list(context_vector),
        "time_budget_ms": int(time_budget_ms),
        "constraints": dict(constraints) if constraints else {},
        "payload_snippet": str(payload_snippet)[:256],  # cap noise
        "request_id": request_id,
    }
    if grounding_payload is not None:
        payload["grounding_payload"] = {
            "concept_id": str(grounding_payload.get("concept_id", ""))[:128],
            "felt_state_ref": grounding_payload.get("felt_state_ref"),
        }
    msg = {
        "type": MSG_META_REASON_REQUEST,
        "src": src or consumer_id,
        "dst": "cognitive_worker",
        "ts": time.time(),
        "rid": None,
        "payload": payload,
    }
    if send_queue is not None:
        try:
            send_queue.put_nowait(msg)
        except Exception as e:
            logger.warning(
                "[meta_service_client] send_queue.put_nowait failed for "
                "%s.%s: %s (request_id=%s)",
                consumer_id, question_type, e, request_id)
    return request_id


def register_response_handler(
    consumer_id: str,
    handler_fn: Callable[[dict], None],
) -> None:
    """Bind handler_fn to consumer_id. Called once during consumer init."""
    if consumer_id not in KNOWN_CONSUMERS:
        raise ValueError(
            f"meta_service_client: unknown consumer_id={consumer_id!r}")
    if not callable(handler_fn):
        raise ValueError(
            f"meta_service_client: handler_fn must be callable, got "
            f"{type(handler_fn).__name__}")
    _response_handlers[consumer_id] = handler_fn
    logger.info(
        "[meta_service_client] response handler registered for consumer='%s'",
        consumer_id)


def send_meta_outcome(
    request_id: str,
    consumer_id: str,
    outcome_reward: float,
    actual_primitive_used: Optional[str] = None,
    context: str = "",
    send_queue=None,
    src: str = "",
    primitive_sequence: Optional[list] = None,
    sub_modes: Optional[list] = None,
) -> None:
    """Emit META_REASON_OUTCOME via the consumer's send_queue."""
    if consumer_id not in KNOWN_CONSUMERS:
        raise ValueError(
            f"meta_service_client: unknown consumer_id={consumer_id!r}")
    if not isinstance(outcome_reward, (int, float)):
        raise ValueError(
            f"meta_service_client: outcome_reward must be float, got "
            f"{type(outcome_reward).__name__}")
    if not (OUTCOME_REWARD_MIN <= outcome_reward <= OUTCOME_REWARD_MAX):
        raise ValueError(
            f"meta_service_client: outcome_reward must be in "
            f"[{OUTCOME_REWARD_MIN}, {OUTCOME_REWARD_MAX}], got "
            f"{outcome_reward}")
    if not request_id:
        raise ValueError("meta_service_client: request_id is required")

    payload = {
        "consumer_id": consumer_id,
        "request_id": request_id,
        "outcome_reward": float(outcome_reward),
        "actual_primitive_used": actual_primitive_used,
        "context": str(context)[:256],
    }
    # carry the full chain for multi-step credit.
    if primitive_sequence:
        payload["primitive_sequence"] = [str(p) for p in primitive_sequence]
        if sub_modes:
            payload["sub_modes"] = [str(m) for m in sub_modes]
    msg = {
        "type": MSG_META_REASON_OUTCOME,
        "src": src or consumer_id,
        # reasoning_CGN_FIX.md — MetaService relocated
        # to cognitive_worker; OUTCOMEs route there too.
        "dst": "cognitive_worker",
        "ts": time.time(),
        "rid": None,
        "payload": payload,
    }
    if send_queue is not None:
        try:
            send_queue.put_nowait(msg)
        except Exception as e:
            logger.warning(
                "[meta_service_client] outcome send failed for %s "
                "(request_id=%s): %s",
                consumer_id, request_id, e)



def dispatch_meta_response(msg: dict, logger_obj=None) -> bool:
    """Dispatch incoming META_REASON_RESPONSE to the registered handler."""
    log = logger_obj or logger
    if not isinstance(msg, dict):
        log.warning("[meta_service_client] dispatch: non-dict msg=%r", msg)
        return False
    payload = msg.get("payload") or {}
    consumer_id = payload.get("consumer_id", "")
    handler = _response_handlers.get(consumer_id)
    if handler is None:
        log.debug(
            "[meta_service_client] no handler registered for consumer='%s' "
            "(request_id=%s) — response dropped",
            consumer_id, payload.get("request_id", "?"))
        return False
    try:
        handler(payload)
        return True
    except Exception as e:
        log.warning(
            "[meta_service_client] handler for consumer='%s' raised "
            "%s: %s (request_id=%s)",
            consumer_id, type(e).__name__, e, payload.get("request_id", "?"))
        return False


# ─────────────────────────────────────────────────────────────────────
# Introspection helpers (used by /v4/meta-service endpoint)
# ─────────────────────────────────────────────────────────────────────

def get_registered_consumers() -> list:
    """Return consumer_ids with active local handlers. Diagnostic only."""
    return sorted(_response_handlers.keys())


def _clear_handlers_for_testing() -> None:
    """Test-only: reset process-local handler registry. Never call from prod."""
    _response_handlers.clear()
