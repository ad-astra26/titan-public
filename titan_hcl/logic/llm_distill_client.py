"""titan_hcl.logic.llm_distill_client — shared HTTP client for /v4/llm-distill."""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def distill_via_http_sync(
    *,
    text: str,
    instruction: str,
    api_base: str,
    internal_key: str,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    consumer: str = "internal",
    timeout_s: float = 30.0,
) -> str:
    """Synchronous HTTP call to {api_base}/v4/llm-distill."""
    if not internal_key:
        logger.debug("[llm_distill_http] no internal_key configured — skipping")
        return ""
    try:
        import httpx
        payload: dict = {
            "text": text,
            "instruction": instruction,
            "consumer": consumer,
            "timeout_s": timeout_s,
        }
        if model:
            payload["model"] = model
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if temperature is not None:
            payload["temperature"] = float(temperature)
        resp = httpx.post(
            f"{api_base.rstrip('/')}/v4/llm-distill",
            headers={"X-Titan-Internal-Key": internal_key,
                     "Content-Type": "application/json"},
            json=payload,
            timeout=timeout_s + 5.0,
        )
        body = resp.json()
        if body.get("status") != "ok":
            logger.warning(
                "[llm_distill_http] consumer=%s status=%s error=%s",
                consumer, body.get("status"), body.get("error"))
            return ""
        return (body.get("text") or "").strip()
    except Exception as exc:
        logger.warning("[llm_distill_http] consumer=%s raised: %s",
                       consumer, exc)
        return ""


async def distill_via_http_async(
    *,
    text: str,
    instruction: str,
    api_base: str,
    internal_key: str,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    consumer: str = "internal",
    timeout_s: float = 30.0,
) -> str:
    """Async sibling of `distill_via_http_sync`. Same semantics, uses `httpx.AsyncClient` so callers in async
    contexts don't block the event loop.
    """
    if not internal_key:
        logger.debug("[llm_distill_http] no internal_key configured — skipping")
        return ""
    try:
        import httpx
        payload: dict = {
            "text": text,
            "instruction": instruction,
            "consumer": consumer,
            "timeout_s": timeout_s,
        }
        if model:
            payload["model"] = model
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if temperature is not None:
            payload["temperature"] = float(temperature)
        async with httpx.AsyncClient(timeout=timeout_s + 5.0) as client:
            resp = await client.post(
                f"{api_base.rstrip('/')}/v4/llm-distill",
                headers={"X-Titan-Internal-Key": internal_key,
                         "Content-Type": "application/json"},
                json=payload,
            )
        body = resp.json()
        if body.get("status") != "ok":
            logger.warning(
                "[llm_distill_http] consumer=%s status=%s error=%s",
                consumer, body.get("status"), body.get("error"))
            return ""
        return (body.get("text") or "").strip()
    except Exception as exc:
        logger.warning("[llm_distill_http] consumer=%s raised: %s",
                       consumer, exc)
        return ""
