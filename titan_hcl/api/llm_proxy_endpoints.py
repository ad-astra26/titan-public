"""titan_hcl.api.llm_proxy_endpoints — HTTP proxy for the LLM_DISTILL_REQUEST + LLM_SCORE_REQUEST bus topics."""
from __future__ import annotations

import asyncio
import inspect
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Depends
from pydantic import BaseModel, Field

from titan_hcl.api.auth import verify_maker_auth
from titan_hcl.core.kernel_rpc import _RPCRemoteRef, on_second_line


# One model call at a time, away from the API's own loop: the main program drops an answer of the other kind when a distill and a
# score wait at once (LLMProxy._await_response).
_MODEL_CALLS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-call")


class _NoModel(Exception):
    """The main program has no language model proxy."""


def _llm_proxy(plugin):
    """`_proxies["llm"]` first: only that path is open over the line to the main program; the attribute serves a
    plugin in this process.
    """
    proxies = getattr(plugin, "_proxies", None)
    found = None
    if proxies is not None:
        try:
            found = proxies.get("llm")
        except Exception as e:
            logger.warning("[llm-proxy] the main program did not name its model proxy: %s", e)
    if found is None:
        found = getattr(plugin, "llm_proxy", None)
    if found is None:
        raise _NoModel
    return found


async def _ask_the_model(request: Request, method: str, wait_s: float, **asked):
    """The model's answer. The API goes on answering everybody else meanwhile, however long the model takes."""
    plugin = getattr(request.app.state, "titan_hcl", None)
    if not isinstance(plugin, _RPCRemoteRef):     # the plugin lives in this process
        if plugin is None:
            raise _NoModel
        answer = getattr(_llm_proxy(plugin), method)(**asked)
        return await answer if inspect.iscoroutine(answer) else answer
    deadline = time.monotonic() + wait_s

    def call():
        left = deadline - time.monotonic()
        if left <= 0:
            return ""     # its turn came too late, the caller has gone
        return getattr(_llm_proxy(on_second_line(plugin)), method)(**{**asked, "timeout": left})
    return await asyncio.get_running_loop().run_in_executor(_MODEL_CALLS, call)


logger = logging.getLogger(__name__)
router = APIRouter(tags=["LLM Proxy"])


# ── Request / response shapes ───────────────────────────────────────


class DistillRequest(BaseModel):
    """Payload for POST /v4/llm-distill."""
    text: str = Field(..., min_length=1, max_length=200_000,
                      description="The content to distill. Often a user message, "
                                  "document, or items_text block.")
    instruction: str = Field("Summarize concisely", max_length=20_000,
                             description="The instruction/system-style prompt "
                                         "telling the LLM what to do with the text.")
    model: Optional[str] = Field(None,
                                 description="Provider model override (e.g. "
                                             "'gemma4:31b'). None → "
                                             "provider default.")
    max_tokens: Optional[int] = Field(None, ge=1, le=8192,
                                      description="Cap response length. None → "
                                                  "provider default (500).")
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0,
                                         description="Sampling temperature. None → "
                                                     "provider default (0.3 for distill).")
    pre_hook: bool = Field(False,
                           description="If True, llm_worker wraps the prompt with "
                                       "llm_pipeline.compose_pre (felt-state + "
                                       "primedirectives). For external scripts, "
                                       "default False — the caller usually has "
                                       "its own framing.")
    post_hook: bool = Field(False,
                            description="If True, llm_worker runs verify_post_async "
                                        "(OVG truth gate) on the output. Returns the "
                                        "verified text + ovg dict.")
    channel: str = Field("agent", max_length=64,
                         description="OVG channel when post_hook=True.")
    timeout_s: float = Field(30.0, ge=1.0, le=120.0,
                             description="Bus-RPC timeout. exemption: 30s > 5s default (allowlisted as LLM work-RPC).")
    consumer: str = Field("external", max_length=64,
                          description="Caller identifier for telemetry / "
                                      "llm_state.bin counters (e.g. "
                                      "'events_teacher', 'persona_endurance').")


class DistillResponse(BaseModel):
    """Response for POST /v4/llm-distill."""
    status: str  # "ok" | "timeout" | "no_proxy" | "error"
    text: str = ""
    latency_ms: float = 0.0
    consumer: str = "external"
    error: Optional[str] = None


class ScoreRequest(BaseModel):
    """Payload for POST /v4/llm-score."""
    prompt: str = Field(..., min_length=1, max_length=20_000,
                        description="The scoring prompt — usually a quality / "
                                    "relevance / classification question with a "
                                    "constrained answer space (e.g. '0.0-1.0' or "
                                    "'yes/no').")
    model: Optional[str] = Field(None,
                                 description="Provider model override.")
    timeout_s: float = Field(15.0, ge=1.0, le=60.0,
                             description="Bus-RPC timeout (default 15s — score "
                                         "prompts are typically short).")
    consumer: str = Field("external", max_length=64,
                          description="Caller identifier.")


class ScoreResponse(BaseModel):
    """Response for POST /v4/llm-score."""
    status: str  # "ok" | "timeout" | "no_proxy" | "error"
    text: str = ""
    latency_ms: float = 0.0
    consumer: str = "external"
    error: Optional[str] = None


# ── Endpoints ───────────────────────────────────────────────────────


@router.post("/v4/llm-distill", response_model=DistillResponse,
             dependencies=[Depends(verify_maker_auth)])
async def llm_distill_endpoint(req: DistillRequest, request: Request) -> DistillResponse:
    """Proxy external HTTP request to the in-kernel `LLM_DISTILL_REQUEST` bus topic."""
    t0 = time.perf_counter()
    try:
        result = await _ask_the_model(
            request, "distill", req.timeout_s,
            text=req.text, instruction=req.instruction, model=req.model, max_tokens=req.max_tokens, temperature=req.temperature,
            pre_hook=req.pre_hook, post_hook=req.post_hook, channel=req.channel, timeout=req.timeout_s)
    except _NoModel:
        return DistillResponse(
            status="no_proxy",
            error="plugin._proxies['llm'] / plugin.llm_proxy not available — "
                  "kernel may be booting",
            consumer=req.consumer,
        )
    except Exception as e:
        logger.warning("[llm-distill] proxy raised: %s", e)
        return DistillResponse(
            status="error",
            error=str(e),
            latency_ms=(time.perf_counter() - t0) * 1000,
            consumer=req.consumer,
        )

    latency_ms = (time.perf_counter() - t0) * 1000
    if not result:
        logger.warning("[llm-distill] empty result (timeout or worker down) "
                       "consumer=%s after %.0fms", req.consumer, latency_ms)
        return DistillResponse(
            status="timeout",
            error="empty result from llm_worker (timeout or worker unavailable)",
            latency_ms=latency_ms,
            consumer=req.consumer,
        )

    logger.info("[llm-distill] consumer=%s ok latency=%.0fms result_len=%d",
                req.consumer, latency_ms, len(result))
    return DistillResponse(
        status="ok",
        text=result,
        latency_ms=latency_ms,
        consumer=req.consumer,
    )


@router.post("/v4/llm-score", response_model=ScoreResponse,
             dependencies=[Depends(verify_maker_auth)])
async def llm_score_endpoint(req: ScoreRequest, request: Request) -> ScoreResponse:
    """Proxy external HTTP request to the in-kernel `LLM_SCORE_REQUEST` bus topic."""
    t0 = time.perf_counter()
    try:
        result = await _ask_the_model(request, "score", req.timeout_s, prompt=req.prompt, model=req.model, timeout=req.timeout_s)
    except _NoModel:
        return ScoreResponse(
            status="no_proxy",
            error="plugin._proxies['llm'] / plugin.llm_proxy not available",
            consumer=req.consumer,
        )
    except Exception as e:
        logger.warning("[llm-score] proxy raised: %s", e)
        return ScoreResponse(
            status="error",
            error=str(e),
            latency_ms=(time.perf_counter() - t0) * 1000,
            consumer=req.consumer,
        )

    latency_ms = (time.perf_counter() - t0) * 1000
    if not result:
        return ScoreResponse(
            status="timeout",
            error="empty result from llm_worker",
            latency_ms=latency_ms,
            consumer=req.consumer,
        )

    logger.info("[llm-score] consumer=%s ok latency=%.0fms result_len=%d",
                req.consumer, latency_ms, len(result))
    return ScoreResponse(
        status="ok",
        text=result,
        latency_ms=latency_ms,
        consumer=req.consumer,
    )
