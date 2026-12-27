"""agno_worker — Python L2 module hosting the Agno Agent + chat pipeline."""
from __future__ import annotations

import asyncio
import concurrent.futures as concurrent_futures
import logging
import os
import threading
import time
from collections import OrderedDict as _OrderedDict
from contextlib import asynccontextmanager
from queue import Empty
from typing import Any, Optional

from titan_hcl import bus
from titan_hcl.bus import (
    AGNO_WORKER_READY,
    CGN_LEXICON_UPDATED,
    CHAT_REQUEST,
    CHAT_RESPONSE,
    CHAT_STREAM_CHUNK,
    CHAT_STREAM_REQUEST,
    DREAM_INBOX_REPLAY,
    KERNEL_EPOCH_TICK,
    KNOWLEDGE_MOMENT,
    MEMORY_RETRIEVAL_USED,
    RETRIEVAL_SAMPLE,
    MODEL_QUALITY_FEEDBACK,
    MODULE_HEARTBEAT,
    MODULE_SHUTDOWN,
    SAVE_NOW,
    make_msg,
)
from titan_hcl.logic.agno_state_specs import AGNO_STATE_SPEC

logger = logging.getLogger(__name__)


HEARTBEAT_INTERVAL_S = 30.0
SHM_REPUBLISH_INTERVAL_S = 1.0  # dual-trigger: on tick + on completion
# (B0-dispatch) — recv thread waits this long for a dream-inbox
# replay scheduled on the chat loop before logging + continuing (the replay
# keeps running in the background; the bound just keeps the recv loop alive).
DREAM_REPLAY_TIMEOUT_S = 120.0


class _ChatLoopDispatcher:
    """(B0-dispatch) — owns the agno chat asyncio loop."""

    def __init__(self, loop, *, log: Optional[logging.Logger] = None):
        self._loop = loop
        self._log = log if log is not None else logger
        self._futures: set = set()
        self._thread = threading.Thread(
            target=loop.run_forever, name="agno-chat-loop", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def schedule(self, coro):
        """Schedule `coro` on the loop (non-blocking). Returns the concurrent.futures.Future, tracked for exception
        surfacing.
        """
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        self._futures.add(fut)
        fut.add_done_callback(self._on_done)
        return fut

    def _on_done(self, fut) -> None:
        # Surface the error BEFORE dropping tracking — a caller waiting on the
        # in-flight count must never observe count==0 before the crash is logged.
        try:
            exc = fut.exception()
        except concurrent_futures.CancelledError:
            exc = None
        except Exception:  # noqa: BLE001 — never let the callback itself raise
            exc = None
        if exc is not None:
            self._log.error(
                "[AgnoWorker] chat task crashed (B0-dispatch): %s",
                exc, exc_info=exc)
        self._futures.discard(fut)

    @property
    def in_flight_count(self) -> int:
        return len(self._futures)

    def stop(self, timeout: float = 5.0) -> None:
        try:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=timeout)
        except Exception:
            pass


from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)

_AGENT_READY: bool = False
_OVG_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace

_chat_route_lock = asyncio.Lock()


@asynccontextmanager
async def _route_model_for_tier(agent, worker_plugin, prompt_text: str):
    """Per-tier model swap context manager."""
    classifier = getattr(worker_plugin, "_tier_classifier_cache", None)
    if classifier is None:
        try:
            from titan_hcl.modules.chat_tier_config import ChatTierClassifier
            classifier = ChatTierClassifier.from_config(
                getattr(worker_plugin, "_full_config", {}) or {})
            worker_plugin._tier_classifier_cache = classifier
        except Exception as _cls_err:
            logger.debug("[AgnoWorker] tier classifier init failed: %s", _cls_err)
            yield
            return

    provider = getattr(worker_plugin, "_inference_provider", None)
    if provider is None or not hasattr(agent, "model") or agent.model is None:
        yield
        return

    try:
        result = classifier.classify(prompt_text)
    except Exception as _cls_err:
        logger.debug("[AgnoWorker] classify failed: %s", _cls_err)
        yield
        return

    model_class = result.tier.model_class
    target_id = provider.resolve_model_class(model_class)
    # let the bandit router override the model for the chat heavy
    # class (passthrough unless enabled). Soft — falls back to the plain resolution.
    try:
        _ar = _get_adaptive_router()
        if _ar is not None:
            _heav = _compute_session_heaviness(worker_plugin, model_class)
            target_id = _ar.choose(provider, model_class,
                                   in_flight=int(_AGNO_IN_FLIGHT["n"]), is_chat=True,
                                   heaviness=_heav,
                                   max_tokens=getattr(result.tier, "max_tokens", None))
            try:
                worker_plugin._current_turn_heaviness = _heav
            except Exception:
                pass
    except Exception:
        pass
    # record the concrete served model (request-scoped) for turn-judge quality
    # attribution in the PostHook. Soft — never affects the swap below.
    try:
        worker_plugin._current_served_model = target_id
    except Exception:
        pass
    original_id = getattr(agent.model, "id", None)
    # ζ.6 — also swap max_tokens when the tier caps it. None = leave default.
    target_max_tokens = result.tier.max_tokens
    original_max_tokens = getattr(agent.model, "max_tokens", None)
    needs_tokens_swap = (
        target_max_tokens is not None
        and target_max_tokens != original_max_tokens
    )
    needs_model_swap = target_id != original_id
    target_guidance = result.tier.reply_guidance
    original_instructions = getattr(agent, "instructions", None)
    needs_guidance = bool(target_guidance) and isinstance(original_instructions, list)

    if not needs_model_swap and not needs_tokens_swap and not needs_guidance:
        # No swap needed. Log once for observability + return without
        # taking the lock — fast path for heavy tiers that match the
        # constructed agent.
        logger.info(
            "[AgnoWorker] tier=%s model_class=%s model=%s max_tokens=%s (no swap)",
            result.tier.name, model_class, target_id, original_max_tokens,
        )
        yield
        return

    async with _chat_route_lock:
        try:
            if needs_model_swap:
                agent.model.id = target_id
            if needs_tokens_swap:
                agent.model.max_tokens = target_max_tokens
            if needs_guidance:
                agent.instructions = original_instructions + [
                    f"RESPONSE LENGTH — {target_guidance} Write a complete reply that "
                    f"finishes its thought within that length; never stop mid-sentence."
                ]
            logger.info(
                "[AgnoWorker] tier=%s model_class=%s model_swap %s→%s max_tokens %s→%s guidance=%s",
                result.tier.name, model_class,
                original_id, target_id,
                original_max_tokens, target_max_tokens, bool(needs_guidance),
            )
            yield
        finally:
            try:
                if needs_model_swap:
                    agent.model.id = original_id
                if needs_tokens_swap:
                    agent.model.max_tokens = original_max_tokens
                if needs_guidance:
                    agent.instructions = original_instructions
            except Exception:
                pass


def _concurrent_chat_enabled(worker_plugin) -> bool:
    """`[chat] concurrent_chat_enabled` — default True (Maker flag rule)."""
    try:
        chat_cfg = (getattr(worker_plugin, "_full_config", {}) or {}).get("chat", {}) or {}
        return bool(chat_cfg.get("concurrent_chat_enabled", True))
    except Exception:
        return True


def _get_tier_classifier(worker_plugin):
    """Cached ChatTierClassifier (lazy-init), or None if unavailable."""
    classifier = getattr(worker_plugin, "_tier_classifier_cache", None)
    if classifier is None:
        try:
            from titan_hcl.modules.chat_tier_config import ChatTierClassifier
            classifier = ChatTierClassifier.from_config(
                getattr(worker_plugin, "_full_config", {}) or {})
            worker_plugin._tier_classifier_cache = classifier
        except Exception as _cls_err:
            logger.debug("[AgnoWorker] tier classifier init failed: %s", _cls_err)
            return None
    return classifier


def _classify_message_tier(worker_plugin, message_text):
    """Classify `message_text` → TierConfig (or None if unavailable)."""
    if getattr(worker_plugin, "_inference_provider", None) is None:
        return None
    classifier = _get_tier_classifier(worker_plugin)
    if classifier is None:
        return None
    try:
        tier = classifier.classify(message_text).tier
        if tier is not None and getattr(
                worker_plugin, "_current_channel", "") == "pitch":
            import dataclasses as _dc
            tier = _dc.replace(
                tier,
                name="pitch",
                max_tokens=800,
                reply_guidance=(
                    "Answer fully and substantively but concisely — finish your "
                    "thought cleanly in ~300 words. Never trail off mid-sentence."),
            )
        return tier
    except Exception as _cls_err:
        logger.debug("[AgnoWorker] classify failed: %s", _cls_err)
        return None


# ── Load-adaptive inference routing ──
# Process-global contextual-bandit router. PASSTHROUGH-by-default (router_enabled=false)
# → changes NOTHING until enabled. Config-hot-reloadable (re-read live). All soft.
_AGNO_IN_FLIGHT = {"n": 0}   # mirror of stats_ref["in_flight"] for the router context
_adaptive_router = None


def _get_adaptive_router():
    global _adaptive_router
    try:
        cfg = (get_params("inference").get("autoscale", {}) or {})
    except Exception:
        cfg = {}
    if _adaptive_router is None:
        try:
            from titan_hcl.inference.adaptive_router import AdaptiveRouter
            _adaptive_router = AdaptiveRouter(cfg)
        except Exception as _ar_err:  # noqa: BLE001
            logger.debug("[AgnoWorker] adaptive router init failed: %s", _ar_err)
            return None
    else:
        _adaptive_router.update_cfg(cfg)   # live config hot-reload
    return _adaptive_router


def _adaptive_model_override(worker_plugin, tier):
    """The router's chosen model id for this chat turn, or None (→ factory resolves normally via
    resolve_model_class). Soft — never breaks the chat build.
    """
    if tier is None:
        return None
    try:
        router = _get_adaptive_router()
        provider = getattr(worker_plugin, "_inference_provider", None)
        if router is None or provider is None:
            return None
        heaviness = _compute_session_heaviness(
            worker_plugin, getattr(tier, "model_class", ""))
        chosen = router.choose(provider, getattr(tier, "model_class", None),
                               in_flight=int(_AGNO_IN_FLIGHT["n"]), is_chat=True,
                               heaviness=heaviness,
                               max_tokens=getattr(tier, "max_tokens", None))
        try:
            worker_plugin._current_served_model = chosen
            worker_plugin._current_turn_heaviness = heaviness
        except Exception:
            pass
        return chosen
    except Exception as _ov_err:  # noqa: BLE001
        logger.debug("[AgnoWorker] adaptive override soft-fail: %s", _ov_err)
        return None


def _router_feedback(model_id, latency_s, in_flight, heaviness=0.0):
    """Fold an observed completion (model + latency) into the router's learning. Soft. `heaviness` must be the value
    STASHED at this turn's routing decision — the session tracker has since counted this turn, so recomputing here
    would drift the bucket off the decision's bucket.
    """
    if not model_id:
        return
    try:
        router = _get_adaptive_router()
        if router is not None:
            router.feedback(model_id, float(latency_s),
                            in_flight=int(in_flight or 0), is_chat=True,
                            heaviness=float(heaviness or 0.0))
            router.save()
    except Exception:
        pass


def _compute_session_heaviness(worker_plugin, goal_signal=""):
    """Session heaviness ∈ [0,1] for the current turn's routing decision. Reads the in-memory tracker by the request-
    scoped session id — NEVER queries agno_sessions.db (off the chat hot path). Soft → 0.0 (light) on any error,
    so heaviness never breaks routing.
    """
    try:
        from titan_hcl.inference import session_heaviness as _sh
        sid = str(getattr(worker_plugin, "_current_session_id", "") or "")
        if not sid:
            return 0.0
        turns, dur, toks = _sh.raw(sid)
        try:
            cfg = (get_params("inference").get("autoscale", {}) or {})
        except Exception:
            cfg = {}
        return _sh.compute_heaviness(turns, dur, toks, str(goal_signal or ""), cfg)
    except Exception:
        return 0.0


_PITCH_MODEL_BY_TITAN = {
    "T1": "gemma4:31b",        # flagship — ~5s warm, top quality
    "T2": "deepseek-v4-flash", # separate pool → avoids 3x concurrent gemma; ~15s
                               #   (acceptable) + a genuinely distinct perspective
    "T3": "gemma4:31b",        # flagship — ~5s warm (was gpt-oss:20b = 33-44s, dropped)
}


def _pitch_model_for_titan(worker_plugin):
    """Concrete Ollama Cloud model for THIS Titan's pitch turns, or None to fall back to normal resolution. Config
    override: [inference] pitch_model.
    """
    try:
        _cfgm = (get_params("inference") or {}).get("pitch_model")
        if isinstance(_cfgm, str) and _cfgm.strip():
            return _cfgm.strip()
    except Exception:
        pass
    try:
        from titan_hcl.core.state_registry import resolve_titan_id
        tid = resolve_titan_id()
    except Exception:
        tid = getattr(worker_plugin, "_titan_id", "") or "T1"
    return _PITCH_MODEL_BY_TITAN.get(tid, "gemma4:31b")


def _make_chat_agent(worker_plugin, message_text, shared_agent):
    """Mint a fresh per-call agent for this chat (own instance per concurrent call). Falls back to `shared_agent` if
    the chat context or per-call build is unavailable (keeps chat working in degraded/test paths).
    """
    try:
        from titan_hcl.modules.agno_agent_factory import make_agent
        tier = _classify_message_tier(worker_plugin, message_text)
        # let the bandit router pick the model for the chat heavy class
        # (passthrough/None unless enabled). make_agent uses the override or resolves.
        override = _adaptive_model_override(worker_plugin, tier)
        _is_pitch = getattr(worker_plugin, "_current_channel", "") == "pitch"
        if _is_pitch:
            _pm = _pitch_model_for_titan(worker_plugin)
            if _pm:
                override = _pm
        _agent = make_agent(worker_plugin._chat_ctx, tier, model_override=override)
        if _is_pitch:
            # VERIFIABLE: log the agent's ACTUAL model.id + max_tokens for pitch
            # turns (agno uses an OpenAILike model whose POST log carries no model
            # name, so this is the only place the per-Titan spread is observable).
            _m = getattr(_agent, "model", None)
            logger.info(
                "[AgnoWorker] PITCH agent → model=%s max_tokens=%s (override=%s tier=%s)",
                getattr(_m, "id", None), getattr(_m, "max_tokens", None),
                override, getattr(tier, "name", None))
        return _agent
    except Exception as _mk_err:  # noqa: BLE001
        logger.warning(
            "[AgnoWorker] per-call agent build failed (%s) — using shared agent",
            _mk_err,
        )
        return shared_agent


# default session LRU capacity. Canonical value
# lives in `_phase_c_constants` (mirrored from constants TOML).
from titan_hcl._phase_c_constants import (
    AGNO_SESSION_CACHE_DEFAULT_CAPACITY as DEFAULT_AGNO_SESSION_CACHE_CAPACITY,
)
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev
from titan_hcl.params import get_params


def _ground_for_goal_hook(plugin: Any, text: str) -> list[str]:
    """Lightweight CGN lexicon-cache word-grounding for."""
    try:
        if not text:
            return []
        lex = getattr(plugin, "cgn_lexicon", None)
        if not isinstance(lex, dict) or not lex:
            return []
        tokens = [t.lower().strip(".,!?:;()[]\"'") for t in text.split() if len(t) > 2]
        out: list[str] = []
        seen: set[str] = set()
        for t in tokens:
            cid = lex.get(t)
            if cid and cid not in seen:
                out.append(cid)
                seen.add(cid)
                if len(out) >= 20:
                    break
        return out
    except Exception:
        return []


def _load_cgn_lexicon(plugin: Any) -> int:
    """fold-in: load `data/cgn_lexicon_snapshot.json` into `plugin.cgn_lexicon` so `_ground_for_goal_hook` returns
    real concept_ids instead.
    """
    try:
        from titan_hcl.cgn.lexicon_exporter import load_lexicon_snapshot
        lex = load_lexicon_snapshot()
        if not isinstance(lex, dict):
            return 0
        plugin.cgn_lexicon = lex
        return len(lex)
    except Exception as e:
        logger.debug("[AgnoWorker] _load_cgn_lexicon failed: %s", e)
        return 0


def _send(send_queue, msg_type: str, src: str, dst: str,
          payload: dict, rid: Optional[str] = None) -> None:
    """Non-blocking publish helper ( publish-non-blocking)."""
    try:
        send_queue.put_nowait(make_msg(msg_type, src, dst, payload, rid=rid))
    except Exception as e:
        logger.warning(
            "[AgnoWorker] _send %s → %s failed: %s",
            msg_type, dst, e,
        )


def _heartbeat_loop(send_queue, name: str,
                    stop_event: threading.Event,
                    stats_ref: dict,
                    state_writer: Optional[Any] = None) -> None:
    """Daemon thread — MODULE_HEARTBEAT every 30s with chat-volume stats."""
    while not stop_event.is_set():
        _send(send_queue, MODULE_HEARTBEAT, name, "guardian", {
            "alive": True,
            "ts": time.time(),
            "session_count": stats_ref.get("session_count", 0),
            "total_chats_24h": stats_ref.get("total_chats_24h", 0),
            "last_chat_ts": stats_ref.get("last_chat_ts", 0.0),
            "in_flight": stats_ref.get("in_flight", 0),
        })
        if state_writer is not None and shm_heartbeat_allowed(_AGENT_READY and _OVG_READY, _BOOT_DEADLINE):
            try:
                state_writer.heartbeat()
            except Exception:  # noqa: BLE001 — never crash the heartbeat
                pass
        stop_event.wait(HEARTBEAT_INTERVAL_S)


class AgnoStatePublisher:
    """single-writer for `agno_state.bin` SHM slot."""

    def __init__(self, name: str = "agno_worker"):
        from pathlib import Path

        from titan_hcl.core.state_registry import (
            StateRegistryWriter,
            ensure_shm_root,
            resolve_titan_id,
        )

        self._name = name
        self._titan_id = resolve_titan_id()
        self._shm_root: Path = ensure_shm_root(self._titan_id)
        self._writer = StateRegistryWriter(AGNO_STATE_SPEC, self._shm_root)
        self._last_publish_ts: float = 0.0

    def publish(self, stats: dict[str, Any]) -> bool:
        """Write a fresh agno_state.bin payload. Returns True on success."""
        import msgpack

        from titan_hcl._phase_c_constants import AGNO_STATE_SCHEMA_VERSION

        payload = {
            "schema_version": AGNO_STATE_SCHEMA_VERSION,
            "session_count": int(stats.get("session_count", 0)),
            "last_chat_ts": float(stats.get("last_chat_ts", 0.0)),
            "total_chats_24h": int(stats.get("total_chats_24h", 0)),
            "provider_stats": dict(stats.get("provider_stats", {})),
            "dream_inbox_size": int(stats.get("dream_inbox_size", 0)),
            # session pre-warm LRU observability.
            # Hit ratio = hits / (hits + misses). Observatory + health monitor
            # surface this via /v4/agno-state.
            "session_cache_size": int(stats.get("session_cache_size", 0)),
            "session_hits": int(stats.get("session_hits", 0)),
            "session_misses": int(stats.get("session_misses", 0)),
            "ts": time.time(),
        }
        try:
            blob = msgpack.packb(payload, use_bin_type=True)
            self._writer.write_variable(blob)
            self._last_publish_ts = payload["ts"]
            return True
        except Exception as e:
            logger.warning("[AgnoWorker] SHM publish failed: %s", e)
            return False


class ModelDidNotAnswer(RuntimeError):
    """The language model failed, so Titan has said nothing. Its text goes to whoever asked."""


def _what_he_said(run_output) -> str:
    """Titan's words from a finished run."""
    if isinstance(run_output, str):
        return run_output
    status = getattr(run_output, "status", None)
    status = getattr(status, "value", status)
    if isinstance(status, str) and status.lower() in ("error", "cancelled"):
        logger.error("[AgnoWorker] the model did not answer (%s): %s", status,
                     str(getattr(run_output, "content", ""))[:500])
        raise ModelDidNotAnswer("Titan cannot speak right now: his language model did not answer")
    return str(run_output.content if hasattr(run_output, "content") else run_output)


#: Of the time the API waits for him: what he needs after the model, to speak in its place, to check and to send.
_AFTER_THE_MODEL_S = 5.0


def _somebody_waits(payload: dict) -> None:
    """This turn's model has until the API gives up, counted from the moment the question was sent: what he did
    before asking it is part of the wait. Otherwise a slow model outlasts the API, and instead of his own words an
    error is all that arrives.
    """
    from titan_hcl.inference.lines import NEEDED_BY
    gone = max(0.0, time.time() - float(payload.get("ts") or time.time()))
    NEEDED_BY.set(time.monotonic() + max(0.0, float(payload.get("timeout") or 90.0) - gone - _AFTER_THE_MODEL_S))


async def _in_his_own_words() -> str:
    def say():
        from titan_hcl.logic.felt_words import without_a_model     # only now: it brings 23 MB, and most days it is not needed
        return without_a_model()
    return await asyncio.to_thread(say)


async def _handle_chat_request(msg: dict, agent, worker_plugin, send_queue,
                               name: str, stats_ref: dict) -> None:
    """Dispatch a CHAT_REQUEST through the Agno Agent."""
    from titan_hcl.modules.agno_worker_plugin import enter_request_scope
    enter_request_scope()

    payload = msg.get("payload", {}) or {}
    _somebody_waits(payload)
    src = msg.get("src", "")
    rid = msg.get("rid")
    request_id = payload.get("request_id", rid or "")
    session_id = payload.get("session_id", "default")
    user_id = payload.get("user_id", "anonymous")
    message_text = payload.get("message", "")
    channel = payload.get("channel", "web")
    is_maker = bool(payload.get("is_maker", False))

    stats_ref["in_flight"] = stats_ref.get("in_flight", 0) + 1
    _AGNO_IN_FLIGHT["n"] = stats_ref["in_flight"]   # mirror for the router context

    _session_cache = stats_ref.setdefault("_session_cache", _OrderedDict())
    _cache_cap = stats_ref.get("_session_cache_capacity",
                               DEFAULT_AGNO_SESSION_CACHE_CAPACITY)
    _session_key = (user_id, session_id)
    if _session_key in _session_cache:
        stats_ref["session_hits"] = stats_ref.get("session_hits", 0) + 1
        _session_cache.move_to_end(_session_key)
    else:
        stats_ref["session_misses"] = stats_ref.get("session_misses", 0) + 1
        _session_cache[_session_key] = time.time()
        # LRU evict on capacity exceeded
        while len(_session_cache) > _cache_cap:
            _session_cache.popitem(last=False)
    stats_ref["session_cache_size"] = len(_session_cache)

    response_text = ""
    error_str: Optional[str] = None
    by_himself = False     # his language model was silent and he said it in words of his own
    try:
        try:
            _dream_reader = getattr(worker_plugin, '_dream_reader', None)
            if _dream_reader is None:
                from titan_hcl.logic.dream_state_reader import DreamStateReader
                _dream_reader = DreamStateReader()
                worker_plugin._dream_reader = _dream_reader
            _dream_snapshot = _dream_reader.read()
            # Defensive isinstance(dict) — real reader returns dict; MagicMock
            # returns Mock (truthy on .get()). Production behavior unchanged.
            if (isinstance(_dream_snapshot, dict)
                    and _dream_snapshot.get("is_dreaming", False)):
                # Buffer the message via dream_state_worker
                from titan_hcl.bus import (
                    DREAM_INBOX_ENQUEUE,
                    DREAM_WAKE_REQUEST,
                )
                if worker_plugin.bus is not None:
                    worker_plugin.bus.publish(make_msg(
                        DREAM_INBOX_ENQUEUE, name, "dream_state",
                        {
                            "message": message_text[:500],
                            "user_id": user_id,
                            "session_id": session_id,
                            "channel": channel,
                            "priority": 0 if is_maker else 1,
                            "client_ts": time.time(),
                        },
                    ))
                    if is_maker:
                        # Maker messages trigger gentle wake.
                        worker_plugin.bus.publish(make_msg(
                            DREAM_WAKE_REQUEST, name, "dream_state",
                            {"reason": "maker_message", "user_id": user_id},
                        ))
                # Compose + send dream-mode CHAT_RESPONSE
                _recovery = float(_dream_snapshot.get("recovery_pct", 0.0))
                _wake_transition = bool(_dream_snapshot.get("wake_transition", False))
                _remaining = int(_dream_snapshot.get("remaining_epochs", 0))
                _eta_min = round(_remaining * 12.5 / 60, 1)
                _dream_response = {
                    "request_id": request_id,
                    "response": (
                        f"Titan is currently "
                        f"{'waking gently' if _wake_transition else 'dreaming'} "
                        f"(recovery: {_recovery:.0f}%). "
                        f"Your message has been queued. "
                        f"Estimated wake: ~{_eta_min:.0f} minutes."
                    ),
                    "session_id": session_id,
                    "mode": "dreaming",
                    "mood": "sleeping",
                    "state_narration": None,
                    "state_snapshot": {
                        "is_dreaming": True,
                        "recovery_pct": _recovery,
                        "eta_minutes": _eta_min,
                        "wake_transition": _wake_transition,
                    },
                    "ovg_data": None,
                    "error": None,
                    "ts": time.time(),
                }
                _send(send_queue, CHAT_RESPONSE, name, src,
                      _dream_response, rid=rid)
                stats_ref["total_chats_24h"] = stats_ref.get("total_chats_24h", 0) + 1
                stats_ref["last_chat_ts"] = time.time()
                return
        except Exception as _dream_err:
            # Best-effort gate — on any error proceed to normal chat path.
            logger.debug(
                "[AgnoWorker] Dream-state gate error (proceeding to chat): %s",
                _dream_err,
            )

        # Update worker_plugin per-request state (replaces the inline
        # api/chat.py assignments at L155-160 in the parent path)
        worker_plugin._current_user_id = user_id
        worker_plugin._pre_chat_user_id = user_id
        # (D--PHASE7): expose session_id so agno_tools'
        # _resolve_chat_id can construct f"{user_id}:{session_id}" for the
        # BufferCache call. Mirrors _current_user_id pattern above.
        worker_plugin._current_session_id = session_id
        # expose the turn's
        # channel so the PostHook can label the PERSON_TURN_PRESENCE atom
        # (web/app/tcc). Mirrors the _current_user_id stash above.
        worker_plugin._current_channel = channel
        worker_plugin._current_is_maker = is_maker
        try:
            from titan_hcl.params import get_params as _gp
            from titan_hcl.utils.identity_hash import (
                derive_salt as _ds, identity_hash as _ih,
            )
            _salt = _ds((_gp("api") or {}).get("internal_key", "") or "")
            worker_plugin._current_did_hash = _ih(
                payload.get("claims_sub", "") or "", _salt)
        except Exception:
            worker_plugin._current_did_hash = ""
        worker_plugin._current_ip_hash = payload.get("ip_hash", "") or ""

        try:
            _bc = getattr(worker_plugin, "synthesis_buffer_cache", None)
            if _bc is not None and message_text:
                _chat_id = f"{user_id}:{session_id}"
                _concept_ids = _ground_for_goal_hook(
                    worker_plugin, message_text,
                )
                _bc.set(
                    _chat_id, "goal",
                    content=message_text[:8192],
                    concept_ids=_concept_ids,
                )
                # Perception buffer = latest raw user input (arch).
                _bc.set(
                    _chat_id, "perception",
                    content=message_text[:8192],
                    concept_ids=_concept_ids,
                )
        except Exception as _hook_err:
            logger.debug(
                "[AgnoWorker] pre-LLM goal hook error (proceeding to "
                "chat path normally): %s", _hook_err,
            )

        _rt0 = time.time()        # time the completion for the router's reward
        _route_model = None
        _sem = getattr(worker_plugin, "_chat_semaphore", None)
        if isinstance(_sem, asyncio.Semaphore):
            await _sem.acquire()
        try:
            if _concurrent_chat_enabled(worker_plugin) and \
                    getattr(worker_plugin, "_chat_ctx", None) is not None:
                run_agent = _make_chat_agent(worker_plugin, message_text, agent)
                _route_model = getattr(getattr(run_agent, "model", None), "id", None)
                run_output = await run_agent.arun(
                    message_text,
                    session_id=session_id,
                    user_id=user_id,
                )
            else:
                async with _route_model_for_tier(agent, worker_plugin, message_text):
                    _route_model = getattr(getattr(agent, "model", None), "id", None)
                    run_output = await agent.arun(
                        message_text,
                        session_id=session_id,
                        user_id=user_id,
                    )
        finally:
            if isinstance(_sem, asyncio.Semaphore):
                _sem.release()
        # fold this turn's (model, latency) into the bandit (soft, no-op unless
        # router_enabled). in_flight read live (this turn is still counted).
        _router_feedback(_route_model, time.time() - _rt0,
                         stats_ref.get("in_flight", 0),
                         heaviness=getattr(worker_plugin, "_current_turn_heaviness", 0.0))

        try:
            response_text = _what_he_said(run_output)
        except ModelDidNotAnswer:
            response_text, by_himself = await _in_his_own_words(), True
        run_agent = run_output = None

    except Exception as e:
        logger.exception("[AgnoWorker] agent.arun failed: %s", e)
        error_str = str(e)

    finally:
        stats_ref["in_flight"] = max(0, stats_ref.get("in_flight", 0) - 1)
        _AGNO_IN_FLIGHT["n"] = stats_ref["in_flight"]   # mirror for the router

    try:
        _reg = getattr(worker_plugin, "_last_surfaced_items", None)
        _chat_id = f"{user_id}:{session_id}"
        _surfaced = _reg.pop(_chat_id, []) if isinstance(_reg, dict) else []
        if _surfaced and response_text and not by_himself:
            from titan_hcl.synthesis.cited_use import (
                CitedUseDetector, SurfacedItem,
            )
            _detector = getattr(worker_plugin, "_cited_use_detector", None)
            if _detector is None:
                _detector = CitedUseDetector()
                worker_plugin._cited_use_detector = _detector
            _items = [
                SurfacedItem(
                    item_id=s.get("item_id", ""),
                    title=s.get("title", ""),
                    content_snippet=s.get("content_snippet", ""),
                    concept_ids=s.get("concept_ids", []) or [],
                    source=s.get("source", ""),
                )
                for s in _surfaced if s.get("item_id")
            ]
            _cu_stash = getattr(worker_plugin, "_last_cited_use", None)
            _cu_hit = (_cu_stash.pop(_chat_id, None)
                       if isinstance(_cu_stash, dict) else None)
            if _cu_hit is not None:
                _cited = set(_cu_hit.get("cited", []))
                _s_reply = _cu_hit.get("s_reply")
                _e_reply = _cu_hit.get("e_reply")
                _v_reply = _cu_hit.get("v_reply")
            else:
                _cited = set(_detector.detect(
                    response_text=response_text, surfaced_items=_items,
                ))
                _s_reply = None
                _e_reply = None
                _v_reply = None
            if not isinstance(_s_reply, (int, float)):
                try:
                    from titan_hcl.synthesis.sovereignty_score import (
                        compute_sovereignty_score,
                    )
                    _sov = compute_sovereignty_score(
                        response_text=response_text, surfaced_items=_items,
                        cited_item_ids=_cited, detector=_detector,
                    )
                    _s_reply, _e_reply, _v_reply = _sov.s, _sov.e, _sov.v
                except Exception:
                    _s_reply = 0.0
            # Normalize E/V to floats (absent stash / pre-E/V PostHook → 0.0).
            _e_reply = float(_e_reply) if isinstance(_e_reply, (int, float)) else 0.0
            _v_reply = float(_v_reply) if isinstance(_v_reply, (int, float)) else 0.0
            _now = time.time()
            for _it in _items:
                _send(send_queue, MEMORY_RETRIEVAL_USED, name, "all", {
                    "item_id": _it.item_id,
                    "ts": _now,
                    "used_by_llm": _it.item_id in _cited,
                })
            _send(send_queue, KNOWLEDGE_MOMENT, name, "all", {
                "needed": bool(_items),
                "satisfied": bool(_cited),
                "s_reply": float(_s_reply),
                "e_reply": _e_reply,
                "v_reply": _v_reply,
                "ts": _now,
                "trigger_id": getattr(worker_plugin, "_telemetry_trigger_id", None),
                "surfaced_tx": [_it.item_id for _it in _items],
                "cited_tx": [_it.item_id for _it in _items
                             if _it.item_id in _cited],
            })
    except Exception as _cu_err:
        logger.debug(
            "[AgnoWorker] cited-use gate error (chat unaffected): %s", _cu_err)

    try:
        _rs = getattr(worker_plugin, "_last_retrieval_sample", None)
        worker_plugin._last_retrieval_sample = None
        if isinstance(_rs, dict):
            _send(send_queue, RETRIEVAL_SAMPLE, name, "all", {
                **_rs, "ts": time.time()})
    except Exception as _rs_err:
        logger.debug("[AgnoWorker] retrieval-sample emit failed: %s", _rs_err)

    ovg_result = getattr(worker_plugin, "_last_ovg_result", None)
    ovg_data = None
    if ovg_result is not None:
        _od = getattr(ovg_result, "ovg_data", None)
        if isinstance(_od, dict) and _od:
            ovg_data = _od
        else:
            ovg_data = {
                "verified": bool(getattr(ovg_result, "passed", False)),
                "guard_alert": getattr(ovg_result, "guard_alert", None),
                "guard_message": getattr(ovg_result, "guard_message", "") or "",
                "block_height": int(getattr(ovg_result, "block_height", 0) or 0),
                "merkle_root": getattr(ovg_result, "merkle_root", "") or "",
                "signature": getattr(ovg_result, "signature", None),
            }

    tool_activity = getattr(worker_plugin, "_last_tool_activity", None)
    worker_plugin._last_tool_activity = None
    reasoning_id = getattr(worker_plugin, "_last_reasoning_id", None)
    worker_plugin._last_reasoning_id = None

    response_payload = {
        "request_id": request_id,
        "response": response_text,
        "session_id": session_id,
        "mode": bus.CHAT_MODE_OWN_WORDS if by_himself else getattr(worker_plugin, "_last_execution_mode", "") or "",
        "mood": "Unknown",  # populated post-Chunk-K when mood SHM read wires in
        "state_narration": None,
        "state_snapshot": None,
        "ovg_data": ovg_data,
        "tool_activity": tool_activity,
        "reasoning_id": reasoning_id,
        "error": error_str,
        "ts": time.time(),
    }
    _send(send_queue, CHAT_RESPONSE, name, src, response_payload, rid=rid)

    if error_str is None and not by_himself:
        stats_ref["total_chats_24h"] = stats_ref.get("total_chats_24h", 0) + 1
        stats_ref["last_chat_ts"] = time.time()


async def _handle_dream_inbox_replay(msg: dict, agent, worker_plugin,
                                     send_queue, name: str,
                                     stats_ref: dict) -> None:
    """Re-process chat messages buffered while the Titan was dreaming."""
    payload = msg.get("payload", {}) or {}
    replay_msgs = payload.get("messages", []) or []
    if not replay_msgs:
        return
    processed = 0
    for rmsg in replay_msgs:
        from titan_hcl.modules.agno_worker_plugin import enter_request_scope
        enter_request_scope()
        if not isinstance(rmsg, dict):
            continue
        synthetic = {
            "type": CHAT_REQUEST,
            "src": "dream_replay",
            "dst": name,
            "rid": None,  # no live client — reply drops at broker
            "payload": {
                "request_id": f"replay-{int(time.time() * 1e6)}",
                "message": rmsg.get("message", ""),
                "user_id": rmsg.get("user_id", "anonymous"),
                "session_id": rmsg.get("session_id", "default"),
                "channel": rmsg.get("channel", "web"),
                "is_maker": False,
                "claims_sub": "",
                "replay": True,
                "prefer_streaming": False,
                "ts": time.time(),
            },
        }
        try:
            await _handle_chat_request(
                synthetic, agent, worker_plugin, send_queue, name, stats_ref)
            processed += 1
        except Exception as e:
            logger.warning(
                "[AgnoWorker] DREAM_INBOX_REPLAY re-process error for "
                "user=%s: %s", rmsg.get("user_id"), e)
    logger.info(
        "[AgnoWorker] DREAM_INBOX_REPLAY processed — re-answered %d/%d "
        "buffered messages (dream_duration=%.1fs)",
        processed, len(replay_msgs), payload.get("dream_duration_s", 0.0))


async def _handle_chat_stream_request(msg: dict, agent, worker_plugin,
                                      send_queue, name: str,
                                      stats_ref: dict) -> None:
    """Stream a chat as CHAT_STREAM_CHUNK events AFTER safety verification."""
    # (B0-state) — this chat task's own per-turn state bag (
    # _handle_chat_request for the rationale). The stream path also writes the
    # per-turn `_stream_progress_ctx`, which is request-scoped too.
    from titan_hcl.modules.agno_worker_plugin import enter_request_scope
    enter_request_scope()

    payload = msg.get("payload", {}) or {}
    _somebody_waits(payload)
    src = msg.get("src", "")
    rid = msg.get("rid")
    request_id = payload.get("request_id", rid or "")
    session_id = payload.get("session_id", "default")
    user_id = payload.get("user_id", "anonymous")
    message_text = payload.get("message", "")

    stats_ref["in_flight"] = stats_ref.get("in_flight", 0) + 1
    _AGNO_IN_FLIGHT["n"] = stats_ref["in_flight"]   # mirror for the router context
    try:
        worker_plugin._current_user_id = user_id
        worker_plugin._pre_chat_user_id = user_id

        from titan_hcl.modules.agno_hooks import _emit_stream_progress
        worker_plugin._stream_progress_ctx = {
            "send_queue": send_queue, "src": src, "rid": rid,
            "name": name, "request_id": request_id}
        _emit_stream_progress(worker_plugin, "thinking")

        _sem = getattr(worker_plugin, "_chat_semaphore", None)
        if isinstance(_sem, asyncio.Semaphore):
            await _sem.acquire()
        try:
            if _concurrent_chat_enabled(worker_plugin) and \
                    getattr(worker_plugin, "_chat_ctx", None) is not None:
                run_agent = _make_chat_agent(worker_plugin, message_text, agent)
                run_output = await run_agent.arun(
                    message_text,
                    session_id=session_id,
                    user_id=user_id,
                )
            else:
                async with _route_model_for_tier(agent, worker_plugin, message_text):
                    run_output = await agent.arun(
                        message_text,
                        session_id=session_id,
                        user_id=user_id,
                    )
        finally:
            if isinstance(_sem, asyncio.Semaphore):
                _sem.release()
        by_himself = False
        try:
            response_text = _what_he_said(run_output)
        except ModelDidNotAnswer:
            response_text, by_himself = await _in_his_own_words(), True
        # Release the dead per-call agent + RunResponse before the post-LLM
        # processing below (see _handle_chat_request for rationale).
        run_agent = run_output = None

        ovg_result = getattr(worker_plugin, "_last_ovg_result", None)
        ovg_data = None
        if ovg_result is not None:
            _od = getattr(ovg_result, "ovg_data", None)
            if isinstance(_od, dict) and _od:
                ovg_data = _od

        # ── — the turn is verified; Titan is now writing the reply. ──
        _emit_stream_progress(worker_plugin, "writing-reply")

        # ── 3. Segment the verified response for progressive UX ──
        segments = _segment_for_stream(response_text)

        for idx, seg in enumerate(segments):
            is_last = (idx == len(segments) - 1)
            _send(send_queue, CHAT_STREAM_CHUNK, name, src, {
                "request_id": request_id,
                "chunk": seg,
                "done": False,
                "ts": time.time(),
            }, rid=rid)

        reasoning_id = getattr(worker_plugin, "_last_reasoning_id", None)
        worker_plugin._last_reasoning_id = None
        exec_mode = bus.CHAT_MODE_OWN_WORDS if by_himself else getattr(worker_plugin, "_last_execution_mode", "") or ""

        # ── 4. Final done frame with ovg_headers + reasoning_id + mode ──
        _send(send_queue, CHAT_STREAM_CHUNK, name, src, {
            "request_id": request_id,
            "chunk": "",
            "done": True,
            "ovg_headers": ovg_data or {},
            "reasoning_id": reasoning_id,
            "mode": exec_mode,
            "ts": time.time(),
        }, rid=rid)

        if not by_himself:
            stats_ref["total_chats_24h"] = stats_ref.get("total_chats_24h", 0) + 1
            stats_ref["last_chat_ts"] = time.time()
    except Exception as e:
        logger.exception("[AgnoWorker] chat_stream failed: %s", e)
        _send(send_queue, CHAT_STREAM_CHUNK, name, src, {
            "request_id": request_id,
            "chunk": "",
            "done": True,
            "error": str(e),
            "ts": time.time(),
        }, rid=rid)
    finally:
        stats_ref["in_flight"] = max(0, stats_ref.get("in_flight", 0) - 1)
        _AGNO_IN_FLIGHT["n"] = stats_ref["in_flight"]   # mirror for the router
        worker_plugin._stream_progress_ctx = None  # never leak forward


def _segment_for_stream(text: str, target_len: int = 200) -> list[str]:
    """Split verified response into ~target_len-char chunks at sentence or whitespace boundaries."""
    if not text:
        return [""]
    if len(text) <= target_len:
        return [text]

    segments: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= target_len:
            segments.append(remaining)
            break
        # Prefer sentence break first
        cut = -1
        for delim in (". ", "! ", "? ", "\n\n", "\n"):
            idx = remaining.rfind(delim, 0, target_len + 50)
            if idx > target_len // 2:
                cut = idx + len(delim)
                break
        if cut <= 0:
            # Fallback: word boundary
            idx = remaining.rfind(" ", target_len // 2, target_len + 50)
            cut = (idx + 1) if idx > 0 else target_len
        segments.append(remaining[:cut])
        remaining = remaining[cut:]
    return segments


def _build_local_tool_plugs(send_queue) -> dict:
    """Build the chat-time ToolPlug registry IN the agno process ( amendment, arch / — see HANDOFF + changelog)."""
    from titan_hcl.synthesis.outer_memory_writer import OuterMemoryWriter
    from titan_hcl.synthesis.tools.coding_sandbox_tool import CodingSandboxTool

    omw = OuterMemoryWriter(send_queue, "agno_worker")

    def _companion_verdict_sink(*, parent_tool_call_tx, oracle_id, verdict,
                                evidence_ref="", latency_ms=0,
                                parent_goal="", tool_id="",
                                decision_features=None, decision_action=None,
                                recipe_json="", result_summary="",
                                parent_skill_id=None):
        try:
            _payload = {
                "parent_tool_call_tx": parent_tool_call_tx,
                "oracle_id": oracle_id, "verdict": verdict,
                "evidence_ref": evidence_ref, "latency_ms": latency_ms,
                # EEL B1 — goal+tool so synthesis can form the (outcome,
                # task-shape) skill-score event.
                "parent_goal": parent_goal, "tool_id": tool_id,
            }
            # the delegated-skill id (if this tool call executed a matched
            # skill) so synthesis fires SkillFailureTracker.record_outcome →
            # repair-fork-on-failure → bump_version. Only present on delegated runs.
            if parent_skill_id:
                _payload["parent_skill_id"] = str(parent_skill_id)
            # v1.1 — the OuterMetaPolicy decision (only set on the policy-driven
            # ToolBackstop path) → synthesis's verdict-time C1 capture writes the
            # Reasoning record + trains the policy (12).
            if decision_features is not None and decision_action is not None:
                _payload["features"] = list(decision_features)
                _payload["action"] = int(decision_action)
            # (E1.1) — carry the executable recipe to the C1 capture so the
            # leaf Reasoning(tool_use) record (and the distilled composite) can be
            # symbolically replayed by on the hot path.
            if recipe_json:
                _payload["recipe_json"] = str(recipe_json)
            if result_summary:
                _payload["result_summary"] = str(result_summary)
            send_queue.put_nowait({
                "type": bus.TOOL_CALL_VERDICT_RECORD,
                "src": "agno_worker", "dst": "synthesis", "ts": time.time(),
                "payload": _payload,
            })
        except Exception:
            pass

    return {"coding_sandbox": CodingSandboxTool(
        writer=omw, companion_verdict_sink=_companion_verdict_sink)}


def _init_worker_plugin_and_agent(bus_client, config: dict[str, Any], send_queue):
    """Construct WorkerPlugin + Agno Agent for this worker subprocess."""
    from titan_hcl.modules.agno_agent_factory import (
        build_shared_chat_context, make_agent,
    )
    from titan_hcl.modules.agno_worker_plugin import WorkerPlugin

    worker_plugin = WorkerPlugin(bus_client=bus_client, config=config)
    try:
        worker_plugin.synthesis_tool_plugs = _build_local_tool_plugs(send_queue)
        logger.info(
            "[AgnoWorker] chat-time ToolPlugs wired locally: %s (Phase 6 amendment)",
            sorted(worker_plugin.synthesis_tool_plugs.keys()),
        )
    except Exception as _tp_err:  # noqa: BLE001
        logger.warning(
            "[AgnoWorker] local ToolPlug wiring failed — coding_sandbox tool "
            "will report 'not wired': %s", _tp_err, exc_info=True,
        )
        worker_plugin.synthesis_tool_plugs = {}
    chat_ctx = build_shared_chat_context(
        worker_plugin, agent_config=config.get("agent"))
    worker_plugin._chat_ctx = chat_ctx
    agent = make_agent(chat_ctx, None)
    return worker_plugin, agent


def _install_phase9_baseline_hook() -> None:
    """Install file-flag → JSON-dump daemon thread for"""
    import json
    import os
    import sys
    import threading
    import tracemalloc

    if not tracemalloc.is_tracing():
        tracemalloc.start(1)

    # Guard against double-launch across hot-reload
    if getattr(_install_phase9_baseline_hook, "_running", False):
        return
    _install_phase9_baseline_hook._running = True  # type: ignore[attr-defined]

    pid = os.getpid()
    request_path = f"/tmp/agno_baseline_request_{pid}"

    def _write_dump() -> None:
        try:
            ts = time.time()
            snap = tracemalloc.take_snapshot()
            top = snap.statistics("lineno")[:20]
            rss_kb = 0
            try:
                with open(f"/proc/{pid}/status") as fh:
                    for line in fh:
                        if line.startswith("VmRSS:"):
                            rss_kb = int(line.split()[1])
                            break
            except Exception:
                pass
            cur, peak = tracemalloc.get_traced_memory()
            out = {
                "pid": pid,
                "ts_unix": ts,
                "rss_kb": rss_kb,
                "tracemalloc_current_bytes": cur,
                "tracemalloc_peak_bytes": peak,
                "sys_modules_count": len(sys.modules),
                "sys_modules": sorted(sys.modules.keys()),
                "tracemalloc_top20": [
                    {
                        "file": str(s.traceback[0].filename),
                        "line": s.traceback[0].lineno,
                        "size_bytes": int(s.size),
                        "count": int(s.count),
                    }
                    for s in top
                ],
            }
            out_path = f"/tmp/agno_baseline_{pid}_{int(ts * 1000)}.json"
            tmp = out_path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(out, fh)
            os.replace(tmp, out_path)
        except Exception as exc:
            try:
                with open(
                    f"/tmp/agno_baseline_error_{pid}_{int(time.time())}.log", "w",
                ) as fh:
                    import traceback as _tb
                    fh.write(f"{exc}\n{_tb.format_exc()}")
            except Exception:
                pass

    def _watcher_loop() -> None:
        while True:
            try:
                if os.path.exists(request_path):
                    try:
                        os.unlink(request_path)
                    except OSError:
                        pass
                    _write_dump()
            except Exception:
                pass
            time.sleep(0.5)

    t = threading.Thread(
        target=_watcher_loop, daemon=True, name="phase9-baseline-watcher",
    )
    t.start()


def _keepalive_gap(in_flight: int, recent_peak: float, warm_cap: int,
                   scale: bool) -> int:
    """Pure helper — how many gemma warm-pings to fire this tick. We keep ~`recent_peak` units warm total; live chats
    already warm `in_flight`, so we only fill the GAP. `scale=False` → keep just 1 unit warm. Capped at
    `warm_cap`.
    """
    target_warm = (max(1, min(int(round(recent_peak)), warm_cap)) if scale else 1)
    return max(0, target_warm - max(0, int(in_flight)))


def _keepalive_loop(worker_plugin, stats_ref: dict,
                    stop_event: threading.Event, ka_cfg: dict) -> None:
    """Keeps the chat model (`gemma4:31b`) WARM on Ollama Cloud while the Titan is chat-active, so a concurrency
    burst never pays the ~60s cold-start tax (Ad-A verified: 180s idle → 105s/2-timeout burst vs keepalive →
    21s/0-fail). Concurrency-scaled: warms ~the recent-peak `in_flight` units (1 ping ≈ 1 warm unit). Off the chat
    hot path, soft (a ping failure is logged + ignored), activity-gated (no warming an idle Titan → no wasted
    cloud tokens). Runs its OWN asyncio loop — `provider.chat` is async.
    """
    import asyncio
    from titan_hcl.params import get_params as _gp
    _msgs = [{"role": "user", "content": "ping"}]

    async def _warm(provider, model, n, router=None):
        async def _one():
            _t = time.time()
            try:
                await provider.chat(_msgs, model=model, max_tokens=8, timeout=30.0)
                # R2.3 — feed the ping latency into the router's WARMTH signal
                # (separate from chat-latency ema) so the revert-when-warm gate stays
                # live while offloaded. Soft — a monitor hiccup never affects warming.
                if router is not None:
                    try:
                        router.monitor.record_warmth(model, time.time() - _t)
                    except Exception:
                        pass
            except Exception:
                pass  # soft — keepalive never affects chat
        await asyncio.gather(*[_one() for _ in range(n)])

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    recent_peak = 1.0
    _fired = 0
    interval = float(ka_cfg.get("keepalive_interval_s", 25.0) or 25.0)
    try:
        while not stop_event.is_set():
            try:
                # re-read config live → tuning is a config hot-reload, not a restart
                try:
                    ka = (_gp("inference").get("autoscale", {}) or {})
                except Exception:
                    ka = ka_cfg
                interval = float(ka.get("keepalive_interval_s", 25.0) or 25.0)
                if not bool(ka.get("keepalive_enabled", True)):
                    stop_event.wait(interval)
                    continue  # toggled off live → stay idle (no restart to disable)
                model = str(ka.get("keepalive_model", "gemma4:31b"))
                idle_after = float(ka.get("keepalive_idle_after_s", 120.0) or 120.0)
                warm_cap = int(ka.get("ladder_warm_cap", 8) or 8)
                scale = bool(ka.get("keepalive_scale_with_load", True))
                provider = getattr(worker_plugin, "_inference_provider", None)
                in_flight = int(stats_ref.get("in_flight", 0) or 0)
                # decaying recent-peak of in_flight (warm for the NEXT burst, not just now)
                recent_peak = max(float(in_flight), recent_peak * 0.7)
                always_warm = bool(ka.get("keepalive_always_warm", True))
                active = always_warm or (
                    time.time()
                    - float(stats_ref.get("last_chat_ts", 0) or 0)) < idle_after
                gap = _keepalive_gap(in_flight, recent_peak, warm_cap, scale)
                _warm_models = {model}
                try:
                    _pmw = _pitch_model_for_titan(worker_plugin)
                    if _pmw:
                        _warm_models.add(_pmw)
                except Exception:
                    pass
                # R2.3 — the router whose WARMTH monitor the pings feed.
                _ka_router = None
                try:
                    _ka_router = _get_adaptive_router()
                except Exception:
                    _ka_router = None
                _ladder_arms = set()
                if bool(ka.get("keepalive_ladder", True)) and _ka_router is not None:
                    try:
                        _ladder_arms = {m for m in getattr(_ka_router, "ladder", [])
                                        if m and m not in _warm_models}
                    except Exception:
                        _ladder_arms = set()
                if provider is not None and active and gap > 0:
                    for _wm in _warm_models:
                        loop.run_until_complete(_warm(provider, _wm, gap, _ka_router))
                    # ladder arms: 1 warm unit each (keep-loaded, not load-scaled)
                    for _la in _ladder_arms:
                        loop.run_until_complete(_warm(provider, _la, 1, _ka_router))
                    _fired += 1
                    if _fired == 1 or _fired % 20 == 0:
                        logger.info(
                            "[AgnoWorker] keepalive #%d — warmed %d unit(s) of %s "
                            "+ ladder %s (in_flight=%d recent_peak=%.1f)",
                            _fired, gap, sorted(_warm_models), sorted(_ladder_arms),
                            in_flight, recent_peak)
            except Exception as _ka_err:  # noqa: BLE001
                logger.debug("[AgnoWorker] keepalive tick failed: %s", _ka_err)
            stop_event.wait(interval)
    finally:
        try:
            loop.close()
        except Exception:
            pass


@with_error_envelope(module_name="agno_worker", subsystem="entry", severity=_phase11_sev.FATAL)
def agno_worker_main(recv_queue, send_queue, name: str,
                     config: dict[str, Any]) -> None:
    """Entry function for the agno_worker L2 process."""
    # module-level readiness flags reset on
    # every entry (fork-mode re-entries inherit parent's True; spawn-mode
    # re-spawns get fresh False; explicit reset covers both).
    global _AGENT_READY, _OVG_READY, _BOOT_DEADLINE
    _AGENT_READY = False
    _OVG_READY = False
    _BOOT_DEADLINE = boot_deadline_from_now()

    logger.info("[AgnoWorker] Boot")
    boot_start = time.time()

    try:
        from titan_hcl.logic.worker_telemetry import get_telemetry as _get_tel
        _agno_boot_tel = _get_tel("agno")
        if _agno_boot_tel is not None:
            _agno_boot_tel.record_boot("agno_boot")

            def _agno_size_provider():
                try:
                    from titan_hcl.modules import agno_hooks as _ah
                    rt = getattr(_ah, "_recent_turns", None)
                    if not rt:
                        return {"recent_turns": 0, "recent_sessions": 0}
                    return {"recent_turns": sum(len(v) for v in rt.values()),
                            "recent_sessions": len(rt)}
                except Exception:
                    return {}
            _agno_boot_tel.set_size_provider(_agno_size_provider)
    except Exception:  # noqa: BLE001
        pass

    _state_writer = None
    try:
        from titan_hcl.core.module_state import (
            BootPriority,
            ModuleStateWriter,
        )
        _state_writer = ModuleStateWriter(
            module_name=name,
            layer="L2",
            boot_priority=BootPriority.MANDATORY,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[AgnoWorker] Phase 11 ModuleStateWriter init failed "
            "(continuing on legacy MODULE_READY path): %s", _sw_err)

    _install_phase9_baseline_hook()

    # ── asyncio loop owned by this worker (Agno is async-first) ──
    import asyncio
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    bus_client = _build_worker_bus_client(send_queue, recv_queue, name)


    _agno_cfg = (config or {}).get("agno_worker", {}) or {}
    stats: dict[str, Any] = {
        "session_count": 0,
        "last_chat_ts": 0.0,
        "total_chats_24h": 0,
        "provider_stats": {},
        "dream_inbox_size": 0,
        "in_flight": 0,
        "_session_cache_capacity": int(
            _agno_cfg.get("session_cache_capacity",
                          DEFAULT_AGNO_SESSION_CACHE_CAPACITY)),
        "session_cache_size": 0,
        "session_hits": 0,
        "session_misses": 0,
    }

    hb_stop = threading.Event()
    hb_thread = threading.Thread(
        target=_heartbeat_loop,
        args=(send_queue, name, hb_stop, stats, _state_writer),
        daemon=True, name="agno-heartbeat",
    )
    hb_thread.start()
    logger.info(
        "[AgnoWorker] Heartbeat thread started EARLY (bus + SHM cadence covers slow Agent+OVG boot window)"
    )

    # ── WorkerPlugin + Agent construction ──
    worker_plugin: Optional[Any] = None
    agent: Optional[Any] = None
    try:
        worker_plugin, agent = _init_worker_plugin_and_agent(bus_client, config, send_queue)
        logger.info("[AgnoWorker] Agent constructed in %.0fms",
                    (time.time() - boot_start) * 1000)
        _AGENT_READY = (agent is not None and worker_plugin is not None)
    except Exception as e:
        logger.exception(
            "[AgnoWorker] Agent construction failed — chat handler will "
            "return error responses: %s", e,
        )

    ka_stop = threading.Event()
    try:
        _ka_cfg = (get_params("inference").get("autoscale", {}) or {})
    except Exception:
        _ka_cfg = {}
    if worker_plugin is not None and bool(_ka_cfg.get("keepalive_enabled", True)):
        ka_thread = threading.Thread(
            target=_keepalive_loop,
            args=(worker_plugin, stats, ka_stop, _ka_cfg),
            daemon=True, name="agno-keepalive",
        )
        ka_thread.start()
        logger.info(
            "[AgnoWorker] keepalive daemon started (gemma warmth, interval=%ss idle_after=%ss scale=%s)",
            _ka_cfg.get("keepalive_interval_s", 25.0),
            _ka_cfg.get("keepalive_idle_after_s", 120.0),
            _ka_cfg.get("keepalive_scale_with_load", True))

    if worker_plugin is not None:
        try:
            ovg_start = time.time()
            _ = worker_plugin._output_verifier  # triggers lazy init now, at boot
            logger.info(
                "[AgnoWorker] OVG warmed in %.0fms (eager init at boot — "
                "so the first chat does not wait for it)",
                (time.time() - ovg_start) * 1000,
            )
            _OVG_READY = True
        except Exception as _ovg_err:
            # Defense-in-depth: if eager init fails, the lazy-init path
            # still works on first chat. The warning surfaces the regression
            # without blocking boot.
            logger.warning(
                "[AgnoWorker] OVG eager-init failed (lazy retry will run "
                "on first chat — first-chat latency will spike): %s",
                _ovg_err,
            )
            # _OVG_READY stays False — probe will fail-fast rather than
            # claim a half-ready worker can serve.

    try:
        from titan_hcl.utils.text_embedder import self_test as _emb_self_test
        _emb_t0 = time.time()
        if _emb_self_test():
            logger.info(
                "[AgnoWorker] text embedder warmed in %.0fms (llama.cpp eager init at boot)", (time.time() - _emb_t0) * 1000)
        else:
            logger.error(
                "[AgnoWorker] text embedder SELF-TEST FAILED at boot — embeddings degraded; CHECK llama-cpp-python install")
    except Exception as _emb_err:  # noqa: BLE001
        logger.warning(
            "[AgnoWorker] embedder eager-warm failed (lazy retry on first "
            "chat — first reasoning-chat latency will spike): %s", _emb_err)

    import sys as _sys
    if "torch" in _sys.modules:
        logger.error(
            "[AgnoWorker] REGRESSION — torch is resident in agno (RSS bloat + 1GB-restart risk). The gatekeeper encode "
            "should run host-side; investigate the transitive import.")
    else:
        logger.info("[AgnoWorker] torch-ectomy OK — torch not resident")

    if _state_writer is not None and _AGENT_READY:
        try:
            _state_writer.write_state("booted")
            logger.info(
                "[AgnoWorker] SHM slot state=booted (awaiting MODULE_PROBE_REQUEST from titan_hcl)")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[AgnoWorker] Phase 11 write_state(booted) failed "
                "(continuing on legacy MODULE_READY path): %s", _swb_err)

    if worker_plugin is not None:
        try:
            from titan_hcl.synthesis.buffer_cache import (
                BufferCache, DEFAULT_HYDRATION_WARM_THRESHOLD_S,
            )
            from titan_hcl.bus import SYNTHESIS_BUFFER_COMMAND

            _buffers_cfg = (
                get_params("synthesis").get("buffers", {}) or {}
            )
            _warm_s = float(_buffers_cfg.get(
                "hydration_warm_threshold_s",
                DEFAULT_HYDRATION_WARM_THRESHOLD_S,
            ))
            _buffers_snapshot = os.path.join(
                os.environ.get("TITAN_DATA_DIR", "data"),
                "buffers_snapshot.json",
            )

            def _emit_buffer_command(payload: dict) -> None:
                """Publish SYNTHESIS_BUFFER_COMMAND on the kernel bus (dst='synthesis'). Soft-fail handled inside BufferCache."""
                _send(
                    send_queue, SYNTHESIS_BUFFER_COMMAND, name,
                    "synthesis", payload,
                )

            buffer_cache = BufferCache(
                bus_emit=_emit_buffer_command,
                snapshot_path=_buffers_snapshot,
                hydration_warm_threshold_s=_warm_s,
            )
            worker_plugin.synthesis_buffer_cache = buffer_cache
            logger.info(
                "[AgnoWorker] Phase 7 BufferCache ready — snapshot=%s "
                "warm_threshold_s=%.0f",
                _buffers_snapshot, _warm_s,
            )
        except Exception as _bc_err:
            logger.warning(
                "[AgnoWorker] Phase 7 BufferCache wiring failed (chat works "
                "but buffer tools + goal hook are no-ops): %s",
                _bc_err,
            )

    try:
        _lex_size = _load_cgn_lexicon(worker_plugin)
        if _lex_size > 0:
            logger.info(
                "[AgnoWorker] Phase 8.Y CGN lexicon loaded — %d entries",
                _lex_size,
            )
        else:
            logger.info(
                "[AgnoWorker] Phase 8.Y CGN lexicon not yet exported "
                "(empty/missing); _ground_for_goal_hook will return [] "
                "until cgn_worker fires CGN_LEXICON_UPDATED"
            )
    except Exception as _lex_err:
        logger.debug(
            "[AgnoWorker] Phase 8.Y CGN lexicon boot-load failed: %s",
            _lex_err,
        )

    try:
        _skill_cfg = get_params("synthesis").get("skill", {}) or {}
        worker_plugin.synthesis_delegate_live = bool(
            _skill_cfg.get("delegate_live", False)
        )
        logger.info(
            "[AgnoWorker] Phase 8 delegate_live=%s (skill invocation %s)",
            worker_plugin.synthesis_delegate_live,
            "LIVE" if worker_plugin.synthesis_delegate_live else "DRY-RUN",
        )
    except Exception as _dl_err:
        # Conservative fallback: dry-run on any config error.
        worker_plugin.synthesis_delegate_live = False
        logger.debug(
            "[AgnoWorker] delegate_live config read failed (%s) — defaulting DRY-RUN",
            _dl_err,
        )

    worker_plugin.engine_recall = None
    worker_plugin.synthesis_tx_deref = None
    worker_plugin.memory_proof = None  # then every memory reads "not proven"
    try:
        _data_dir_ag = os.environ.get("TITAN_DATA_DIR", "data")

        def _agno_embedder(text: str):
            try:
                import numpy as np
                from titan_hcl.utils.text_embedder import get_text_embedder
                # Singleton returns an L2-normalized 1-D vector already.
                return np.asarray(get_text_embedder().encode(text), dtype=np.float32)
            except Exception as _emb_err:
                logger.debug("[AgnoWorker] agno_embedder failed: %s", _emb_err)
                return None

        from titan_hcl.synthesis.bridge_recall import BridgeRecall
        from titan_hcl.synthesis.recall_reader import build_recall_reader
        from titan_hcl.synthesis.snapshot_procedural_reader import (
            SnapshotProceduralReader)
        from titan_hcl.synthesis.spine_snapshot_reader import SnapshotSpineReader
        from titan_hcl.synthesis.synthesis_vector_index import FaissReader
        from titan_hcl.synthesis.tx_index_builder import TxContentDeref

        _faiss_reader = FaissReader(data_dir=_data_dir_ag)
        _snapshot_spine_reader = SnapshotSpineReader(_data_dir_ag)
        _snapshot_procedural_reader = SnapshotProceduralReader(
            _data_dir_ag, _agno_embedder)
        worker_plugin.engine_recall = build_recall_reader(
            data_dir=_data_dir_ag,
            bridge_recall=BridgeRecall(),
            embedder=_agno_embedder,
            faiss_reader=_faiss_reader,
            kuzu_reader=_snapshot_spine_reader,
            procedural_reader=_snapshot_procedural_reader,
        )
        worker_plugin.synthesis_tx_deref = TxContentDeref(data_dir=_data_dir_ag)
        from titan_hcl.synthesis.memory_proof import MemoryProof
        worker_plugin.memory_proof = MemoryProof(_data_dir_ag)
        threading.Thread(target=worker_plugin.memory_proof.warm_up, name="memory-proof-warm-up", daemon=True).start()
        if not hasattr(worker_plugin, "_last_surfaced_items"):
            worker_plugin._last_surfaced_items = {}
        logger.info(
            "[AgnoWorker] EngineRecall wired — engine=%s",
            "ready" if worker_plugin.engine_recall is not None else "none")
    except Exception as _er_err:
        logger.warning(
            "[AgnoWorker] EngineRecall wiring failed: %s — chat stays on legacy memory_context only", _er_err)
        worker_plugin.engine_recall = None

    try:
        from titan_hcl.logic.verified_context_builder import VerifiedContextBuilder
        _vcb_data_dir = os.environ.get("TITAN_DATA_DIR", "data")
        worker_plugin._verified_context_builder = VerifiedContextBuilder(
            data_dir=_vcb_data_dir)
        logger.info(
            "[AgnoWorker] VerifiedContextBuilder wired (chat inner-state recall "
            "+ sovereignty V-term; data_dir=%s)", _vcb_data_dir)
    except Exception as _vcb_err:
        worker_plugin._verified_context_builder = None
        logger.warning(
            "[AgnoWorker] VCB wiring failed: %s — chat stays on memory.query "
            "fallback (V-term inactive)", _vcb_err)

    try:
        publisher = AgnoStatePublisher(name=name)
        publisher.publish(stats)
        # MODULE_READY deleted
        # (SHM slot state=booted is the contract now)
    except Exception as e:
        publisher = None
        logger.warning(
            "[AgnoWorker] SHM publisher init failed (continuing anyway): %s", e
        )

    # ── readiness/hibernate reporter ──
    from titan_hcl.core.readiness_reporter import trivial_reporter

    def _b1_save_state():
        return []  # agno_worker has no shadow-swap state to checkpoint in C1
    b1_reporter = trivial_reporter(
        worker_name=name, layer="L2", send_queue=send_queue,
        save_state_cb=_b1_save_state,
    )

    # ── (heartbeat thread was started EARLIER above) ──

    # ── AGNO_WORKER_READY broadcast (boot signal for guardian + observers) ──
    _send(send_queue, AGNO_WORKER_READY, name, "all", {
        "ts": time.time(),
        "boot_ms": int((time.time() - boot_start) * 1000),
        "scaffold": False,  # C2: Agent integrated
        "agent_ready": agent is not None,
    })

    logger.info(
        "[AgnoWorker] Ready in %.0fms — awaiting CHAT_REQUEST",
        (time.time() - boot_start) * 1000,
    )

    def _warm_infra():
        try:
            time.sleep(3.0)   # let the co-boot CPU/IO burst subside (daemon thread)
        except Exception:
            pass
        _t0 = time.time()
        _warmed = []
        try:
            from titan_hcl.utils.text_embedder import get_text_embedder
            get_text_embedder().encode("warmup")
            _warmed.append("embedder")
        except Exception as _we:
            logger.debug("[AgnoWorker] warm embedder: %s", _we)
        try:
            _er = getattr(worker_plugin, "engine_recall", None)
            if _er is not None:
                _er.recall("warmup", k=1)        # loads spine FAISS + contract
                _warmed.append("engine_recall_faiss")
        except Exception as _we:
            logger.debug("[AgnoWorker] warm engine_recall: %s", _we)
        try:
            _vcb = getattr(worker_plugin, "_verified_context_builder", None)
            if _vcb is not None:                 # opens the persistent sqlite conn-pool
                _vcb.build(query="warmup", user_id="", max_records=1)
                _warmed.append("vcb_conn_pool")
        except Exception as _we:
            logger.debug("[AgnoWorker] warm vcb: %s", _we)
        logger.info("[AgnoWorker] warm-infra done in %.0fms: %s",
                    (time.time() - _t0) * 1000.0, ",".join(_warmed) or "none")

    try:
        import threading as _warm_threading
        _warm_threading.Thread(
            target=_warm_infra, name="agno-warm-infra", daemon=True).start()
    except Exception as _wte:
        logger.debug("[AgnoWorker] warm-infra thread spawn failed: %s", _wte)

    _agno_cfg2 = (config or {}).get("agno_worker", {}) or {}
    _max_concurrent_chats = int(_agno_cfg2.get("max_concurrent_chats", 16))
    if worker_plugin is not None:
        worker_plugin._chat_semaphore = asyncio.Semaphore(_max_concurrent_chats)
    _dispatcher = _ChatLoopDispatcher(loop)
    _dispatcher.start()
    logger.info(
        "[AgnoWorker] B0-dispatch: chat event loop running in daemon thread "
        "(max_concurrent_chats=%d)", _max_concurrent_chats)

    def _schedule_on_loop(coro):
        """Schedule a coroutine on the chat loop (non-blocking). Returns the concurrent.futures.Future, tracked for
        exception surfacing.
        """
        return _dispatcher.schedule(coro)

    consumer_queue = bus_client.consumer_queue
    last_shm_publish = 0.0
    try:
        while True:
            try:
                msg = consumer_queue.get(timeout=5.0)
            except Empty:
                # No message; opportunity to republish SHM if cadence elapsed
                now = time.time()
                if publisher and (now - last_shm_publish) >= SHM_REPUBLISH_INTERVAL_S:
                    publisher.publish(stats)
                    last_shm_publish = now
                continue
            except (KeyboardInterrupt, SystemExit):
                break

            msg_type = msg.get("type", "")

            # ── shadow-swap dispatch ──
            if b1_reporter.handles(msg_type):
                b1_reporter.handle(msg)
                if b1_reporter.should_exit():
                    break
                continue

            # ── supervision-transfer dispatch ──
            from titan_hcl.core import worker_swap_handler as _swap
            if _swap.maybe_dispatch_swap_msg(msg):
                continue

            # ── Lifecycle ──
            if msg_type == MODULE_SHUTDOWN:
                logger.info("[AgnoWorker] Shutdown requested")
                break

            # fold-in: cgn_worker emits this on every grounding mutation
            # + 5-min snapshot cadence. Refresh the in-process lexicon so
            # `_ground_for_goal_hook` always returns the freshest concept_ids.
            if msg_type == CGN_LEXICON_UPDATED:
                try:
                    new_size = _load_cgn_lexicon(worker_plugin)
                    logger.debug(
                        "[AgnoWorker] CGN_LEXICON_UPDATED — lexicon now %d entries",
                        new_size,
                    )
                except Exception as _lu_err:
                    logger.debug(
                        "[AgnoWorker] CGN_LEXICON_UPDATED handler failed: %s",
                        _lu_err,
                    )
                continue

            if msg_type == MODEL_QUALITY_FEEDBACK:
                try:
                    _payload = msg.get("payload") or {}
                    _sm = str(_payload.get("served_model", "") or "")
                    if _sm:
                        _router = _get_adaptive_router()
                        if _router is not None:
                            _router.feedback_quality(_sm, float(_payload.get("reward", 0.0)))
                except Exception as _mqf_err:  # noqa: BLE001
                    logger.debug(
                        "[AgnoWorker] MODEL_QUALITY_FEEDBACK handler failed: %s",
                        _mqf_err,
                    )
                continue

            if msg_type == SAVE_NOW:
                if publisher:
                    publisher.publish(stats)
                    last_shm_publish = time.time()
                continue

            if msg_type == KERNEL_EPOCH_TICK:
                if publisher:
                    publisher.publish(stats)
                    last_shm_publish = time.time()
                continue

            from titan_hcl.bus import MODULE_PROBE_REQUEST
            if msg_type == MODULE_PROBE_REQUEST and _state_writer is not None:
                try:
                    from titan_hcl.core.probe_dispatcher import (
                        handle_module_probe_request,
                    )
                    from titan_hcl.probes.agno import agno_worker_probe
                    handle_module_probe_request(
                        msg,
                        probe_fn=agno_worker_probe,
                        send_queue=send_queue,
                        module_name=name,
                        state_writer=_state_writer,
                        bus_client=bus_client,
                    )
                except Exception as _phb_err:  # noqa: BLE001
                    logger.warning(
                        "[AgnoWorker] Phase 11 probe handler raised: %s",
                        _phb_err)
                continue

            # ── Chat dispatch via Agno Agent (C2) ──
            if msg_type == CHAT_REQUEST:
                if agent is None or worker_plugin is None:
                    # Agent construction failed at boot — surface error to caller
                    _send(send_queue, CHAT_RESPONSE, name,
                          msg.get("src", ""), {
                              "request_id": (msg.get("payload") or {})
                                  .get("request_id", msg.get("rid") or ""),
                              "response": "",
                              "session_id": (msg.get("payload") or {})
                                  .get("session_id", "default"),
                              "mode": "",
                              "mood": "",
                              "state_narration": None,
                              "state_snapshot": None,
                              "ovg_data": None,
                              "error": "agno_worker_agent_unavailable",
                              "ts": time.time(),
                          }, rid=msg.get("rid"))
                else:
                    _schedule_on_loop(
                        _handle_chat_request(
                            msg, agent, worker_plugin, send_queue, name, stats,
                        )
                    )
                if publisher:
                    publisher.publish(stats)
                    last_shm_publish = time.time()
                continue

            if msg_type == CHAT_STREAM_REQUEST:
                if agent is None or worker_plugin is None:
                    _send(send_queue, CHAT_STREAM_CHUNK, name,
                          msg.get("src", ""), {
                              "request_id": (msg.get("payload") or {})
                                  .get("request_id", msg.get("rid") or ""),
                              "chunk": "",
                              "done": True,
                              "error": "agno_worker_agent_unavailable",
                              "ts": time.time(),
                          }, rid=msg.get("rid"))
                else:
                    # B0-dispatch: schedule (non-blocking) — same as CHAT_REQUEST.
                    _schedule_on_loop(
                        _handle_chat_stream_request(
                            msg, agent, worker_plugin, send_queue, name, stats,
                        )
                    )
                if publisher:
                    publisher.publish(stats)
                    last_shm_publish = time.time()
                continue

            # ── Dream-inbox replay (moved from parent bridge) ──
            if msg_type == DREAM_INBOX_REPLAY:
                if agent is not None and worker_plugin is not None:
                    try:
                        _schedule_on_loop(
                            _handle_dream_inbox_replay(
                                msg, agent, worker_plugin, send_queue, name,
                                stats,
                            )
                        ).result(timeout=DREAM_REPLAY_TIMEOUT_S)
                    except concurrent_futures.TimeoutError:
                        logger.warning(
                            "[AgnoWorker] dream-inbox replay exceeded %.0fs "
                            "(continuing; runs on in background)",
                            DREAM_REPLAY_TIMEOUT_S)
                    except Exception as _dr_err:
                        logger.error(
                            "[AgnoWorker] dream-inbox replay failed: %s",
                            _dr_err, exc_info=True)
                    if publisher:
                        publisher.publish(stats)
                        last_shm_publish = time.time()
                continue

            # Unknown — log at DEBUG (per directive_error_visibility: known
            # set of accepted types; anything else is a wiring drift)
            logger.debug("[AgnoWorker] Ignoring unhandled msg_type=%s", msg_type)

    finally:
        logger.info("[AgnoWorker] Exiting")
        hb_stop.set()
        # stop the bus dispatcher cleanly. Daemon thread so
        # the process will exit either way, but explicit stop avoids
        # spurious "raw_recv.get raised" warnings during teardown.
        try:
            bus_client.stop()
        except Exception:
            pass
        try:
            _dispatcher.stop(timeout=5.0)
        except Exception:
            pass
        try:
            loop.close()
        except Exception:
            pass


def _build_worker_bus_client(send_queue, recv_queue, worker_name: str):
    """Build the worker's in-process bus client."""
    import asyncio as _aio
    import threading as _threading
    import queue as _queue

    class _WorkerBusClient:
        def __init__(self, send_q, recv_q, name):
            self._send = send_q
            self._raw_recv = recv_q
            self._name = name

            # Per-rid waiter registry — request_async registers a Future,
            # dispatcher resolves it. Lock guards concurrent register/pop.
            self._rid_lock = _threading.Lock()
            self._rid_waiters: dict[str, _aio.Future] = {}

            # Main-loop-facing queue — receives every message that ISN'T
            # routed to a request_async waiter.
            self.consumer_queue: _queue.Queue = _queue.Queue()

            # Dispatcher thread lifecycle.
            self._stop = _threading.Event()
            self._dispatcher = _threading.Thread(
                target=self._dispatcher_loop,
                daemon=True,
                name=f"{name}-bus-dispatcher",
            )
            self._dispatcher.start()

        # ── Dispatcher (sole reader of raw_recv) ──────────────────────

        def _dispatcher_loop(self) -> None:
            """Read raw_recv serially; route by rid → future OR consumer."""
            while not self._stop.is_set():
                try:
                    msg = self._raw_recv.get(timeout=0.2)
                except _queue.Empty:
                    continue
                except Exception as exc:
                    # Any other queue exception (e.g. closed at shutdown):
                    # log + retry. Don't kill the dispatcher silently.
                    logger.warning(
                        "[WorkerBusClient:dispatcher] raw_recv.get raised "
                        "%s — retrying", exc)
                    continue
                if not msg:
                    continue

                rid = msg.get("rid") if isinstance(msg, dict) else None

                # Try rid-routed delivery first.
                routed = False
                if rid:
                    with self._rid_lock:
                        fut = self._rid_waiters.pop(rid, None)
                    if fut is not None and not fut.done():
                        try:
                            loop = fut.get_loop()
                            loop.call_soon_threadsafe(
                                _safe_set_future_result, fut, msg)
                            routed = True
                        except Exception as exc:
                            # Loop closed / future already cancelled —
                            # fall through to consumer_queue so the
                            # message isn't lost.
                            logger.warning(
                                "[WorkerBusClient:dispatcher] rid=%s "
                                "future-resolve failed (%s) — routing to "
                                "consumer queue", rid, exc)

                if routed:
                    continue

                # Default route: main consumer queue.
                try:
                    self.consumer_queue.put_nowait(msg)
                except _queue.Full as exc:
                    # consumer_queue is unbounded by default → Full
                    # shouldn't happen. If it ever does, log loudly and
                    # block-with-timeout to apply backpressure.
                    logger.error(
                        "[WorkerBusClient:dispatcher] consumer_queue full "
                        "(unbounded by default) — applying backpressure: %s",
                        exc)
                    try:
                        self.consumer_queue.put(msg, timeout=1.0)
                    except Exception as exc2:
                        logger.error(
                            "[WorkerBusClient:dispatcher] consumer_queue "
                            "blocked-put failed — message LOST "
                            "(type=%s rid=%s): %s",
                            msg.get("type"), rid, exc2)

        def stop(self) -> None:
            """Signal the dispatcher to exit. Safe to call from main loop during shutdown. Does NOT join — daemon thread
            exits with process; join would deadlock if main loop holds locks.
            """
            self._stop.set()

        # ── Public API ────────────────────────────────────────────────

        def publish(self, msg) -> None:
            """Non-blocking send to kernel via send_queue."""
            try:
                self._send.put_nowait(msg)
            except Exception as e:
                logger.warning(
                    "[WorkerBusClient] publish failed: %s", e
                )

        def subscribe(self, name: str, reply_only: bool = False):
            """Return the consumer_queue."""
            return self.consumer_queue

        async def request_async(self, src, dst, payload, timeout,
                                reply_queue=None,
                                msg_type=None) -> Optional[dict]:
            """Async work-RPC. Publishes QUERY/msg_type, awaits the matching RESPONSE via the dispatcher's rid-routing."""
            request_id = f"{self._name}_{int(time.time() * 1e6)}"
            type_to_send = msg_type or bus.QUERY

            # Register the future BEFORE sending — eliminates any race
            # where the reply arrives faster than the registration.
            loop = _aio.get_running_loop()
            fut = loop.create_future()
            with self._rid_lock:
                self._rid_waiters[request_id] = fut

            try:
                try:
                    self._send.put_nowait({
                        "type": type_to_send,
                        "src": self._name, "dst": dst,
                        "rid": request_id,
                        "payload": payload,
                        "ts": time.time(),
                    })
                except Exception as e:
                    logger.warning(
                        "[WorkerBusClient] request_async publish failed: %s", e
                    )
                    return None

                try:
                    return await _aio.wait_for(fut, timeout=float(timeout))
                except _aio.TimeoutError:
                    return None
                except _aio.CancelledError:
                    raise
            finally:
                with self._rid_lock:
                    self._rid_waiters.pop(request_id, None)

    return _WorkerBusClient(send_queue, recv_queue, worker_name)


def _safe_set_future_result(fut, value) -> None:
    """Helper for `loop.call_soon_threadsafe` — guard the actual `set_result` call so a cancelled/done future doesn't
    raise inside the asyncio loop machinery.
    """
    try:
        if not fut.done():
            fut.set_result(value)
    except Exception:
        pass
