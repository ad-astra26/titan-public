"""LLM/Inference Module Proxy — lazy bridge to the supervised LLM process."""
import logging
import uuid
from typing import Optional

from ..bus import (
    DivineBus,
    LLM_DISTILL_REQUEST,
    LLM_DISTILL_RESPONSE,
    LLM_SCORE_REQUEST,
    LLM_SCORE_RESPONSE,
    make_msg,
)
from ..guardian_hcl import Guardian

logger = logging.getLogger(__name__)


class LLMProxy:
    """Drop-in proxy for the LLM/Inference module. Routes distillation + score inference through Divine Bus via
    explicit topics. Chat path retired — handled by agno_worker.
    """

    def __init__(self, bus: DivineBus, guardian: Guardian):
        self._bus = bus
        self._guardian = guardian
        self._reply_queue = bus.subscribe("llm_proxy", reply_only=True)
        self._started = False

    def _ensure_started(self) -> None:
        # Async-safe Guardian.start() — see _start_safe.py for rationale.
        from ._start_safe import ensure_started_async_safe
        if ensure_started_async_safe(
            self._guardian, "llm", id(self), proxy_label="LLMProxy"
        ):
            self._started = True

    async def distill(self, text: str,
                      instruction: str = "Summarize concisely",
                      *,
                      model: Optional[str] = None,
                      max_tokens: Optional[int] = None,
                      temperature: Optional[float] = None,
                      pre_hook: bool = False,
                      post_hook: bool = False,
                      channel: str = "agent",
                      timeout: float = 30.0) -> str:
        """Distill/summarize text via the supervised llm_worker."""
        self._ensure_started()
        payload = {
            "text": text,
            "instruction": instruction,
            "pre_hook": pre_hook,
            "post_hook": post_hook,
            "channel": channel,
        }
        if model:
            payload["model"] = model
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if temperature is not None:
            payload["temperature"] = float(temperature)
        rid = uuid.uuid4().hex
        try:
            self._bus.publish(make_msg(
                LLM_DISTILL_REQUEST,
                "llm_proxy", "llm",
                payload,
                rid=rid,
            ))
        except Exception as e:
            logger.warning("[LLMProxy] distill publish raised: %s", e)
            return ""
        return await self._await_response(
            LLM_DISTILL_RESPONSE, timeout, result_key="result",
            expected_rid=rid)

    async def score(self, prompt: str,
                    *,
                    model: Optional[str] = None,
                    timeout: float = 30.0) -> float:
        """Score a prompt via llm_worker."""
        self._ensure_started()
        payload = {"prompt": prompt, "timeout": timeout}
        if model:
            payload["model"] = model
        rid = uuid.uuid4().hex
        try:
            self._bus.publish(make_msg(
                LLM_SCORE_REQUEST,
                "llm_proxy", "llm",
                payload,
                rid=rid,
            ))
        except Exception as e:
            logger.warning("[LLMProxy] score publish raised: %s", e)
            return 0.0
        result = await self._await_response(
            LLM_SCORE_RESPONSE, timeout, result_key="score",
            expected_rid=rid)
        try:
            return float(result) if result != "" else 0.0
        except (TypeError, ValueError):
            return 0.0

    async def _await_response(self, expected_type: str, timeout: float,
                              *, result_key: str,
                              expected_rid: Optional[str] = None):
        """Drain reply_queue for a message matching expected_type AND expected_rid. Returns the value at
        payload[result_key] or "" / 0.0 on timeout.
        """
        import asyncio
        import time
        deadline = time.time() + float(timeout)
        loop = asyncio.get_event_loop()
        while time.time() < deadline:
            try:
                reply = await asyncio.wait_for(
                    loop.run_in_executor(
                        None, lambda: self._reply_queue.get(True, 0.1)),
                    timeout=0.5,
                )
            except (asyncio.TimeoutError, Exception):
                continue
            if not reply:
                continue
            if reply.get("type") != expected_type:
                # Wrong message type entirely (e.g. a stray broadcast that
                # leaked past reply_only filtering) — drop, do NOT put back.
                continue
            if expected_rid is not None and reply.get("rid") != expected_rid:
                # Right type, wrong rid — another caller's response. Put
                # back so that caller's _await_response can claim it.
                # Mirrors DivineBus.request at bus.py:1467-1468.
                try:
                    self._reply_queue.put_nowait(reply)
                except Exception as _putback_err:
                    logger.warning(
                        "[LLMProxy] put-back failed for rid=%s "
                        "(queue full?): %s — response lost",
                        reply.get("rid"), _putback_err)
                # Tiny yield so other waiters' executor tasks can run and
                # claim the put-back reply before we re-grab it ourselves.
                await asyncio.sleep(0.01)
                continue
            body = reply.get("payload") or {}
            if "error" in body:
                logger.warning(
                    "[LLMProxy] %s returned error: %s",
                    expected_type, body["error"])
            return body.get(result_key, "")
        logger.warning("[LLMProxy] %s timed out (%.0fs, rid=%s)",
                       expected_type, timeout,
                       (expected_rid or "")[:8])
        return ""
