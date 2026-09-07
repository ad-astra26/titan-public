"""Agency Proxy — bus-routed bridge to agency_worker (L3)."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Optional

import msgpack

from ..bus import DivineBus
from ..core.state_registry import (
    StateRegistryReader,
    ensure_shm_root,
    resolve_titan_id,
)
from ..logic.session3_state_specs import AGENCY_STATE_SPEC

logger = logging.getLogger(__name__)


class AgencyProxy:
    """Bus-routed proxy that mirrors AgencyModule's public surface."""

    def __init__(self, bus: DivineBus, request_timeout_s: float = 60.0):
        self._bus = bus
        self._timeout = float(request_timeout_s)
        # Bus reply queue used by bus.request() for RESPONSE matching.
        # reply_only=True → broadcast messages don't leak in.
        self._reply_queue = bus.subscribe("agency_proxy", reply_only=True)
        # Cached stats — populated from AGENCY_STATS broadcast via
        # plugin._agency_loop.update_cached_stats(...).
        self._stats_cache: dict = {
            "action_count": 0,
            "llm_calls_this_hour": 0,
            "budget_per_hour": 0,
            "budget_remaining": 0,
            "registered_helpers": [],
            "helper_statuses": {},
            "recent_actions": 0,
        }
        # Compat shim — see _registry property below.
        self._registry = _RegistryFacade(self)

        self._titan_id = resolve_titan_id()
        self._shm_root: Path = ensure_shm_root(self._titan_id)
        self._r_agency_state = StateRegistryReader(
            AGENCY_STATE_SPEC, self._shm_root)
        self._fallback_counts: dict[str, int] = {}

    # ── Hot path (async) ───────────────────────────────────────────

    async def handle_intent(self, intent: dict) -> Optional[dict]:
        """Async-friendly bus.request — yields to event loop while worker runs the LLM call + helper.execute(). Returns
        the action_result dict (same shape as AgencyModule._build_result) or None when the worker reports Agency
        skipped (no helpers / budget exhausted / no_suitable_helper).
        """
        payload = {"action": "handle_intent", "intent": intent}
        body = await self._await_response(payload, timeout=self._timeout)
        if body is None:
            logger.warning("[AgencyProxy] handle_intent timeout — proxy_unavailable")
            return None
        if "error" in body:
            logger.warning("[AgencyProxy] handle_intent worker error: %s", body["error"])
            return None
        return body.get("action_result")

    async def dispatch_from_nervous_signals(
        self,
        outer_signals: list[dict],
        trinity_snapshot: Optional[dict] = None,
    ) -> list[dict]:
        """Async-friendly mirror of AgencyModule.dispatch_from_nervous_signals. Returns list of action_result dicts (one
        per executed signal); empty list on timeout or worker-side error.
        """
        payload = {
            "action": "dispatch_from_nervous_signals",
            "outer_signals": list(outer_signals or []),
            "trinity_snapshot": trinity_snapshot or {},
        }
        # Longer timeout — multiple helpers in sequence
        body = await self._await_response(payload, timeout=self._timeout * 1.5)
        if body is None:
            logger.warning("[AgencyProxy] dispatch_from_nervous_signals timeout")
            return []
        if "error" in body:
            logger.warning("[AgencyProxy] dispatch worker error: %s", body["error"])
            return []
        return list(body.get("action_results") or [])

    # ── Cold path (cached, sync) ───────────────────────────────────

    def get_stats(self) -> dict:
        """Cached stats — refreshed by AGENCY_STATS broadcast (60s). Dashboard /v3/agency hits this — never a bus round-
        trip on the request path.
        """
        return dict(self._stats_cache)

    def refresh_stats(self) -> dict:
        """Preamble — state transport is SHM, never bus. Replaces prior sync bus.request("agency_stats") path."""
        try:
            raw = self._r_agency_state.read_variable()
        except Exception as e:
            self._track_fallback("agency_state",
                                 f"read_raised:{type(e).__name__}")
            return dict(self._stats_cache)
        if raw is None:
            self._track_fallback("agency_state", "shm_unavailable")
            return dict(self._stats_cache)
        try:
            decoded = msgpack.unpackb(raw, raw=False)
        except Exception as e:
            self._track_fallback("agency_state",
                                 f"decode_raised:{type(e).__name__}")
            return dict(self._stats_cache)
        if isinstance(decoded, dict):
            # SHM payload uses total_actions; cache uses action_count
            # for legacy callers. Map both keys for compatibility.
            mapped = dict(decoded)
            if "total_actions" in mapped and "action_count" not in mapped:
                mapped["action_count"] = mapped["total_actions"]
            self._stats_cache = mapped
        return dict(self._stats_cache)

    def _track_fallback(self, slot_name: str, reason: str) -> None:
        prev = self._fallback_counts.get(slot_name, 0)
        self._fallback_counts[slot_name] = prev + 1
        if prev == 0:
            logger.info(
                "[AgencyProxy] FIRST FALLBACK slot=%s reason=%s",
                slot_name, reason)

    def update_cached_stats(self, payload: dict) -> None:
        """Called by parent's _agency_loop when AGENCY_STATS arrives."""
        try:
            if isinstance(payload, dict):
                self._stats_cache = dict(payload)
        except Exception:
            pass

    # ── Bus plumbing ───────────────────────────────────────────────

    async def _await_response(self, payload: dict, timeout: float) -> Optional[dict]:
        """"""
        try:
            reply = await self._bus.request_async(
                "agency_proxy", "agency_worker", payload, timeout, self._reply_queue,
            )
        except Exception as e:
            logger.warning("[AgencyProxy] bus.request raised: %s", e)
            return None
        if reply is None:
            return None
        return reply.get("payload") or {}

class _RegistryFacade:
    """Thin compat facade — replicates the subset of HelperRegistry that parent code reads on the proxy path."""

    def __init__(self, proxy: "AgencyProxy"):
        self._proxy = proxy

    def list_helper_names(self) -> list[str]:
        return list(self._proxy._stats_cache.get("registered_helpers", []) or [])

    def list_all_names(self) -> list[str]:
        return list(self._proxy._stats_cache.get("registered_helpers", []) or [])

    def get_all_statuses(self) -> dict:
        return dict(self._proxy._stats_cache.get("helper_statuses", {}) or {})

    def get_helper(self, name: str) -> Any:
        # Helpers live in the worker — parent never has a real instance.
        return None
