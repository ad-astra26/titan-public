"""agno_worker_plugin — WorkerPlugin shim for agno_worker subprocess."""
from __future__ import annotations

import contextvars
import logging
import os
from typing import Any, Optional

from titan_hcl.bus import DivineBus
from titan_hcl.params import get_params

logger = logging.getLogger(__name__)



# name → default value (matches the pre-B0 WorkerPlugin.__init__ literals; any
# field absent from __init__ defaulted None — its readers all use getattr/None).
_REQUEST_SCOPED_FIELDS: dict[str, Any] = {
    # ── the 11 `_current_*` (set in agno_worker._handle_chat_request:642-674
    #    + PreHook) ──
    "_current_user_id": None,
    "_current_session_id": None,
    "_current_channel": None,
    "_current_is_maker": False,
    "_current_did_hash": None,
    "_current_ip_hash": None,
    "_current_engagement_level": 0.0,
    "_current_tool_intent": None,
    "_current_chat_tier": None,
    "_current_chat_model_class": None,
    "_current_chat_features": None,
    # the CONCRETE model id the adaptive router served this turn (not the
    # coarse `_current_chat_model_class`); read in the PostHook to attribute the
    # turn-judge quality reward to the serving model. Per-turn ⇒ request-scoped.
    "_current_served_model": None,
    # the session heaviness ∈ [0,1] used at THIS turn's routing decision
    # carried to the completion-feedback so the reward lands in the same
    # (load × heaviness) bucket the decision used. Per-turn ⇒ request-scoped.
    "_current_turn_heaviness": 0.0,
    # ── the 16 scalar `_last_*` (reset/set each turn, read in PostHook /
    #    handler tail) ──
    "_last_perceptual_field": None,
    "_last_research_sources": [],   # always wholesale-assigned; fresh copy on get
    "_last_prompt_vec": None,
    "_last_prompt_text": None,
    "_last_router_decision": None,
    "_last_recall_score": 0.0,
    "_last_outer_decision": None,
    "_last_reasoning_id": None,
    "_last_composite_match": None,
    "_last_matched_skill_id": None,
    "_last_execution_mode": "",
    "_last_retrieval_sample": None,
    "_last_tool_activity": None,
    "_last_sovereignty_s": 0.0,
    "_last_ovg_result": None,
    "_last_interface_input": None,
    "_pre_chat_user_id": "",
    "_pre_chat_ku": None,
    "_pre_chat_neuromods": {},       # fresh copy on get
    "_pre_chat_recent_presence": None,
    "_pre_chat_presence_record": None,
    "_telemetry_trigger_id": None,
    "_acquired_research_source": None,
    "_stream_progress_ctx": None,
    "_research_call_count": 0,
    "_force_research_topic": None,
    "_dk4_concept_name": None,       # write-only today; scoped for uniformity
}

# The per-task state bag. None → not inside a chat request scope → fall back to
# the process-global bag (single-flight behavior, unchanged).
_REQUEST_STATE: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "agno_request_state", default=None)
_GLOBAL_FALLBACK_BAG: dict[str, Any] = {}


def _request_bag() -> dict:
    bag = _REQUEST_STATE.get()
    return bag if bag is not None else _GLOBAL_FALLBACK_BAG


def enter_request_scope() -> None:
    """Install a FRESH per-task state bag for the current chat coroutine."""
    _REQUEST_STATE.set({})


class _RequestScopedAttr:
    """Data descriptor backing a per-turn WorkerPlugin field with the `_REQUEST_STATE` ContextVar bag ( B0-state)."""

    __slots__ = ("name", "default")

    def __init__(self, name: str, default: Any = None):
        self.name = name
        self.default = default

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        bag = _request_bag()
        if self.name in bag:
            return bag[self.name]
        # Return a FRESH copy of mutable defaults so a wholesale-reassign or an
        # in-place mutation can never leak through the shared default object.
        d = self.default
        if isinstance(d, list):
            return list(d)
        if isinstance(d, dict):
            return dict(d)
        return d

    def __set__(self, obj, value):
        _request_bag()[self.name] = value

    def __delete__(self, obj):
        _request_bag().pop(self.name, None)


def extract_sources_from_findings(findings: str) -> list[str]:
    """Heuristic source extraction from [SAGE_RESEARCH_FINDINGS] block."""
    if not findings:
        return []
    sources = ["Web"]
    if "[X_SEARCH_RESULTS" in findings:
        sources.append("X")
    if "Document Topic:" in findings:
        sources.append("Document")
    return sources


class WorkerPlugin:
    """Plugin shim for the agno_worker subprocess context."""

    def __init__(
        self,
        bus_client: DivineBus,
        *,
        config: Optional[dict[str, Any]] = None,
        titan_id: Optional[str] = None,
    ):
        self.bus = bus_client
        self._full_config: dict[str, Any] = config or {}
        self._titan_id = titan_id or os.environ.get("TITAN_ID", "T1")

        # ── Lazy proxy cache (constructed on first .X access) ──
        self._proxy_cache: dict[str, Any] = {}

        # ── Worker-local mutable state (replaces plugin._X parent attrs) ──
        # State that flows pre_hook → post_hook within a single chat run.
        self._limbo_mode: bool = False
        self._current_user_id: Optional[str] = None
        self._current_engagement_level: float = 0.0
        self._pre_chat_user_id: str = ""
        self._pre_chat_ku: Any = None
        self._pre_chat_neuromods: dict[str, float] = {}
        self._last_research_sources: list[str] = []
        self._last_observation_vector: Optional[list[float]] = None
        self._last_execution_mode: str = ""
        self._last_perceptual_field: Any = None
        self._last_transition_id: int = -1
        self._last_interface_input: Any = None
        self._last_ovg_result: Any = None
        self._last_sol_balance: Optional[float] = None
        self._last_energy_state: str = "UNKNOWN"
        self._pending_self_composed: str = ""
        self._pending_self_composed_confidence: float = 0.0
        # Lazy-init resolvers
        self._known_user_resolver: Any = None
        self._verified_context_builder: Any = None

        # ── Inline stateless tools (Q4 LOCKED — constructed at boot) ──
        self.maker_engine: Any = None
        self._skill_registry: Any = None

        self.v3_core = self

        self.reflex_collector: Any = None
        # state_register RETIRED — getattr(self, "state_register"
        # None) returns None; reflex/felt readers already degrade gracefully.

    # ────────────────────────────────────────────────────────────────
    # Bus-callable proxies (lazy property accessors)
    # ────────────────────────────────────────────────────────────────

    def _proxy(self, name: str, constructor):
        """Lazy proxy resolution + caching."""
        if name not in self._proxy_cache:
            try:
                self._proxy_cache[name] = constructor(self.bus)
            except Exception as e:
                logger.warning(
                    "[WorkerPlugin] %s proxy construction failed: %s — "
                    "hooks accessing it will see None", name, e,
                )
                self._proxy_cache[name] = None
        return self._proxy_cache[name]

    @property
    def memory(self):
        from titan_hcl.proxies.memory_proxy import MemoryProxy
        return self._proxy("memory", lambda b: MemoryProxy(b, None))

    @property
    def social_graph(self):
        from titan_hcl.proxies.social_graph_proxy import SocialGraphProxy
        return self._proxy("social_graph", lambda b: SocialGraphProxy(b, None))

    @property
    def mind(self):
        from titan_hcl.proxies.mind_proxy import MindProxy
        return self._proxy("mind", lambda b: MindProxy(b, None))


    @property
    def spirit(self):
        return None

    @property
    def _shm_reader_bank(self):
        if "_shm_reader_bank" not in self._proxy_cache:
            from titan_hcl.api.shm_reader_bank import ShmReaderBank
            self._proxy_cache["_shm_reader_bank"] = ShmReaderBank()
        return self._proxy_cache["_shm_reader_bank"]

    @property
    def studio(self):
        from titan_hcl.proxies.studio_proxy import StudioProxy
        return self._proxy("studio", lambda b: StudioProxy(b, None))

    @property
    def metabolism(self):
        from titan_hcl.proxies.metabolism_proxy import MetabolismProxy
        return self._proxy("metabolism", lambda b: MetabolismProxy(b, None))

    @property
    def agency(self):
        from titan_hcl.proxies.agency_proxy import AgencyProxy
        return self._proxy("agency", lambda b: AgencyProxy(b))

    @property
    def soul(self):
        if "soul" not in self._proxy_cache:
            self._proxy_cache["soul"] = _SoulShim(self.bus)
        return self._proxy_cache["soul"]

    @property
    def mood_engine(self):
        return self.mind

    # consciousness is NOT a separate L2 worker today — it lives in the parent
    # process. For agno_worker context, hooks accessing it get None and degrade
    # gracefully (access sites in agno_hooks.py use getattr with None fallback).
    @property
    def consciousness(self):
        return None

    @property
    def sage_researcher(self):
        if not hasattr(self, "_local_sage_instance"):
            self._local_sage_instance = None
            try:
                from titan_hcl.modules.knowledge_worker import (
                    _build_sage_config, _wire_ollama_cloud)
                from titan_hcl.logic.sage.researcher import StealthSageResearcher
                _cfg: dict[str, Any] = {}
                _cfg.update(get_params("inference") or {})
                _cfg.update(get_params("stealth_sage") or {})
                _sage_cfg = _build_sage_config(_cfg)
                _api_cfg = dict(get_params("api") or {})
                if not _api_cfg.get("internal_key"):
                    try:
                        _merged_api = (get_params("api") or {})
                        if _merged_api.get("internal_key"):
                            _api_cfg = _merged_api
                    except Exception:
                        pass
                _sage_cfg["api"] = _api_cfg
                _sage = StealthSageResearcher(_sage_cfg)
                _wire_ollama_cloud(_sage, _cfg)
                self._local_sage_instance = _sage
                logger.info(
                    "[agno_plugin] in-process StealthSage initialized "
                    "(searxng=%s)", getattr(_sage, "_searxng_host", "?"))
            except Exception:
                logger.warning(
                    "[agno_plugin] in-process sage init failed — research degrades "
                    "to internal recall only", exc_info=True)
        return self._local_sage_instance

    @property
    def _output_verifier(self):
        if not hasattr(self, "_local_ovg_instance"):
            from titan_hcl.logic.output_verifier import OutputVerifier
            from titan_hcl.core.state_registry import resolve_titan_id
            titan_id = resolve_titan_id()
            self._local_ovg_instance = OutputVerifier(titan_id=titan_id)
        return self._local_ovg_instance

    # ── neuromod — no dedicated proxy class in the codebase today; the
    # hooks code accesses plugin.neuromod for boost/get_stats; expose
    # a bus.QUERY-backed shim. ──
    @property
    def neuromod(self):
        if "neuromod" not in self._proxy_cache:
            self._proxy_cache["neuromod"] = _NeuromodShim(self.bus)
        return self._proxy_cache["neuromod"]

    # ── _proxies dict back-compat ──
    # spirit entry retired (None) — callers migrate to
    # plugin._shm_reader_bank.compose_trinity / .compose_v4_state.
    @property
    def _proxies(self) -> dict[str, Any]:
        return {
            "memory": self.memory,
            "social_graph": self.social_graph,
            "mind": self.mind,
            "spirit": None,  # retired — see _shm_reader_bank
            "studio": self.studio,
            "metabolism": self.metabolism,
            "agency": self.agency,
            "soul": self.soul,
            "mood_engine": self.mood_engine,
            "neuromod": self.neuromod,
        }

    # ────────────────────────────────────────────────────────────────
    # Methods
    # ────────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_sources_from_findings(findings: str) -> list[str]:
        """Delegate to the canonical implementation in this module."""
        return extract_sources_from_findings(findings)


for _rsf_name, _rsf_default in _REQUEST_SCOPED_FIELDS.items():
    setattr(WorkerPlugin, _rsf_name, _RequestScopedAttr(_rsf_name, _rsf_default))
del _rsf_name, _rsf_default


# ────────────────────────────────────────────────────────────────────
# Bus-RPC shims for objects without dedicated proxy classes
# ────────────────────────────────────────────────────────────────────

class _SoulShim:
    """Bus-RPC shim for plugin.soul.get_active_directives() (used at agno_hooks.py:651). Soul lives at L0/L1 (kernel-
    level per B1) and is accessible via bus.QUERY action='get_active_directives' to the kernel handler. Returns []
    gracefully on RPC failure.
    """

    def __init__(self, bus_client: DivineBus):
        self._bus = bus_client

    async def get_active_directives(self) -> list[dict]:
        try:
            reply = await self._bus.request_async(
                "agno_worker", "soul",
                {"action": "get_active_directives"},
                5.0,
                self._bus.subscribe("agno_worker_soul", reply_only=True),
            )
            if reply is None:
                return []
            return (reply.get("payload") or {}).get("directives", []) or []
        except Exception as e:
            logger.debug("[SoulShim] get_active_directives failed: %s", e)
            return []


class _NeuromodShim:
    """Bus-RPC shim for neuromod proxy access. hooks access surface is narrow — mostly get_stats / nudge. Other
    workers fully migrated to neuromod_worker; we route via bus.
    """

    def __init__(self, bus_client: DivineBus):
        self._bus = bus_client

    def get_stats(self) -> dict:
        return {}
