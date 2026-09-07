"""api/chat_bridge_client.py — subprocess-side client for the CHAT_REQUEST bus bridge."""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Optional

from titan_hcl import bus

logger = logging.getLogger(__name__)


class ChatBridgeClient:
    """Subprocess-side client for the parent's chat_handler bus consumer."""

    def __init__(self, send_queue: Any) -> None:
        """Args: send_queue: api_subprocess send_queue. Required (None disables bridging — equivalent to no bridge
        wired).
        """
        self._send_queue = send_queue
        # rid → asyncio.Future. Mutations happen on the event loop
        # thread (request_async creates entries; _on_response_threadsafe
        # via call_soon_threadsafe resolves them). No explicit lock.
        self._pending: dict[str, asyncio.Future] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # ── Receive side (called from bus listener thread) ────────────

    def handle_response(self, msg: dict) -> bool:
        """Dispatch RESPONSE messages to pending Futures by rid match."""
        if not isinstance(msg, dict):
            return False
        if msg.get("type") != bus.RESPONSE:
            return False
        rid = msg.get("rid")
        if not rid or rid not in self._pending:
            return False
        future = self._pending.get(rid)
        if future is None or future.done():
            # Already resolved — request_async timed out or was cancelled.
            # Pop the entry so memory doesn't grow.
            self._pending.pop(rid, None)
            return True  # We claimed it (silently dropped)
        loop = self._loop
        if loop is None:
            # Should not happen — request_async sets _loop before sending.
            logger.warning("[ChatBridgeClient] no event loop captured yet "
                           "but RESPONSE arrived; dropping rid=%s", rid[:8])
            self._pending.pop(rid, None)
            return True
        try:
            loop.call_soon_threadsafe(future.set_result, msg)
        except RuntimeError:
            # Loop closed — server shutting down.
            self._pending.pop(rid, None)
        return True

    # ── Send side (called from endpoint event loop) ────────────────

    async def request_async(
        self,
        src: str,
        dst: str,
        payload: dict,
        timeout: float = 60.0,
    ) -> Optional[dict]:
        """Forward a chat request to the parent's chat_handler over the worker IPC pipe. Returns the full reply envelope
        dict on success, or None on timeout / send failure.
        """
        if self._send_queue is None:
            logger.warning("[ChatBridgeClient] no send_queue — bridge disabled")
            return None
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        rid = str(uuid.uuid4())
        future: asyncio.Future = self._loop.create_future()
        self._pending[rid] = future
        try:
            self._send_queue.put_nowait({
                "type": bus.QUERY,
                "src":  src,
                "dst":  dst,
                "rid":  rid,
                "payload": payload,
                "ts":   time.time(),
            })
        except Exception as e:
            self._pending.pop(rid, None)
            logger.warning("[ChatBridgeClient] send_queue.put_nowait failed: %s", e)
            return None
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "[ChatBridgeClient] request_async timeout (rid=%s, %.1fs, dst=%s)",
                rid[:8], timeout, dst)
            return None
        finally:
            self._pending.pop(rid, None)

    # ── Fire-and-forget publish (no reply awaited) ─────────────────

    def emit(self, dst: str, msg_type: str, payload: dict) -> bool:
        """Publish a one-way event from the api process to a worker over the send_queue — no rid, no reply Future (unlike
        request_async).
        """
        if self._send_queue is None:
            return False
        try:
            self._send_queue.put_nowait(bus.make_msg(
                msg_type, "api", dst, payload))
            return True
        except Exception as e:  # noqa: BLE001
            logger.debug("[ChatBridgeClient] emit %s → %s failed: %s",
                         msg_type, dst, e)
            return False

    # ── Diagnostics ────────────────────────────────────────────────

    def pending_count(self) -> int:
        """Return number of in-flight requests. Useful for /v4/admin endpoints + debugging stuck requests."""
        return len(self._pending)
