"""titan_hcl/api/command_sender.py — fire-and-forget command dispatcher for the api_subprocess."""
from __future__ import annotations

import logging
import secrets
import time
from typing import Any

logger = logging.getLogger(__name__)


class CommandSender:
    """Fire-and-forget command dispatcher. Wraps the api_subprocess send_queue with typed methods."""

    def __init__(self, send_queue: Any | None) -> None:
        """Args: send_queue: api_subprocess send_queue. None disables (tests may construct without a queue)."""
        self._send_queue = send_queue

    # -- generic publish ----------------------------------------------

    def publish(
        self,
        msg_type: str,
        dst: str,
        payload: dict | None = None,
        src: str = "api",
    ) -> str:
        """Raw bus.publish — escape hatch for callers that need direct bus access (Maker module, custom command types).
        Returns the request_id assigned to the message.
        """
        if self._send_queue is None:
            logger.warning(
                "[CommandSender] publish skipped (no send_queue): %s → %s",
                msg_type, dst)
            return ""
        request_id = secrets.token_hex(8)
        full_payload = dict(payload or {})
        full_payload.setdefault("request_id", request_id)
        full_payload.setdefault("requested_at_ns", time.time_ns())
        try:
            from titan_hcl.bus import make_msg
            msg = make_msg(msg_type, src, dst, full_payload)
            self._send_queue.put(msg)
        except Exception as e:
            logger.warning(
                "[CommandSender] publish failed (%s → %s): %s",
                msg_type, dst, e)
            return ""
        return request_id

    # -- typed commands ------------------------------------------------

    def guardian_start(self, module: str) -> str:
        return self.publish(
            "GUARDIAN_START_REQUEST", "guardian",
            {"module": module})

    def guardian_stop(self, module: str) -> str:
        return self.publish(
            "GUARDIAN_STOP_REQUEST", "guardian",
            {"module": module})

    def guardian_restart(self, module: str) -> str:
        return self.publish(
            "GUARDIAN_RESTART_REQUEST", "guardian",
            {"module": module})

    def reload_api(self) -> str:
        return self.publish(
            "RELOAD_API_REQUEST", "api",
            {})

    def force_dream(self, reason: str = "admin_force", source: str = "admin") -> str:
        """Admin / maker path to force a dream cycle onset (testing / maintenance / inspection)."""
        return self.publish(
            "FORCE_DREAM_REQUEST", "cognitive_worker",
            {"reason": reason, "source": source})

    def inject_memory(self, record: dict) -> str:
        return self.publish(
            "MEMORY_INJECT_REQUEST", "memory",
            {"record": record})

    def solana_balance_refresh(self) -> str:
        return self.publish(
            "SOLANA_BALANCE_REFRESH_REQUEST", "core",
            {})

    # -- websocket / SSE bridge --------------------------------------

    def emit(self, event_type: str, payload: dict | None = None) -> str:
        """Publish a websocket-bridged event. Routes via OBSERVATORY_EVENT bus type → BusSubscriber → SSE/WebSocket
        subscribers.
        """
        return self.publish(
            "OBSERVATORY_EVENT", "all",
            {"event_type": event_type, "data": payload or {}})
