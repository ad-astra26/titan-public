"""LLM/Inference Module Proxy — lazy bridge to the supervised LLM process."""
import asyncio
import logging
import threading
import uuid
from queue import Empty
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
        self._waiting: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Future]] = {}     # rid → who waits for it
        self._reader: Optional[threading.Thread] = None
        self._reader_lock = threading.Lock()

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
        payload["timeout"] = float(timeout)     # the worker stops when nobody waits any more
        return await self._ask(LLM_DISTILL_REQUEST, LLM_DISTILL_RESPONSE, payload, timeout, "result") or ""

    async def score(self, prompt: str,
                    *,
                    model: Optional[str] = None,
                    timeout: float = 30.0) -> float:
        """Score a prompt via llm_worker."""
        self._ensure_started()
        payload = {"prompt": prompt, "timeout": timeout}
        if model:
            payload["model"] = model
        result = await self._ask(LLM_SCORE_REQUEST, LLM_SCORE_RESPONSE, payload, timeout, "score")
        try:
            return float(result or 0.0)
        except (TypeError, ValueError):
            return 0.0

    async def _ask(self, request_type: str, answer_type: str, payload: dict, timeout: float, key: str):
        """The answer to this very request, whoever else asks at the same time. None: there was none in time."""
        self._read_answers()
        rid, loop = uuid.uuid4().hex, asyncio.get_running_loop()
        answer = loop.create_future()
        self._waiting[rid] = (loop, answer)     # before the question goes out
        try:
            self._bus.publish(make_msg(request_type, "llm_proxy", "llm", payload, rid=rid))
            body = await asyncio.wait_for(answer, timeout)
        except asyncio.TimeoutError:
            logger.warning("[LLMProxy] %s timed out (%.0fs, rid=%s)", answer_type, timeout, rid[:8])
            return None
        except Exception as e:
            logger.warning("[LLMProxy] %s could not be asked: %s", request_type, e)
            return None
        finally:
            self._waiting.pop(rid, None)
        if "error" in body:
            logger.warning("[LLMProxy] %s returned error: %s", answer_type, body["error"])
        return body.get(key)

    def _read_answers(self) -> None:
        with self._reader_lock:
            if self._reader is None or not self._reader.is_alive():
                self._reader = threading.Thread(target=self._hand_out, daemon=True, name="llm-answers")
                self._reader.start()

    def _hand_out(self) -> None:
        while True:
            try:
                msg = self._reply_queue.get(True, 5.0)
            except Empty:
                continue
            waiting = self._waiting.get((msg or {}).get("rid"))
            if waiting is None:
                logger.debug("[LLMProxy] %s for nobody (its asker has gone)", (msg or {}).get("type"))
                continue
            loop, answer = waiting
            try:
                loop.call_soon_threadsafe(_give, answer, msg.get("payload") or {})
            except RuntimeError:     # the asker's loop has ended
                pass


def _give(answer: asyncio.Future, body: dict) -> None:
    if not answer.done():
        answer.set_result(body)
