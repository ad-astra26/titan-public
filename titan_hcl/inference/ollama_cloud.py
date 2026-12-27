"""titan_hcl.inference.ollama_cloud — Ollama Cloud provider."""
from __future__ import annotations

import asyncio
import json
import logging
import contextlib
import re
import time
from typing import AsyncIterator, Any, Optional

import httpx

from titan_hcl.inference.model_resolver import (  # noqa: E402
    LiveModelResolver,
    ModelUnavailable,
)

from . import lines as _lines
from .base import InferenceProvider
from titan_hcl.params import get_params

logger = logging.getLogger(__name__)


_LIGHT_MODEL = "gemma4:31b"
_MEDIUM_MODEL = "ministral-3:8b"
_HEAVY_MODEL = "gemma4:31b"  # live heavy tier (config-overridable via ollama_cloud_heavy_model)
_TEACHER_MODEL = "gemma4:31b"

try:
    _inf = get_params("inference")
    _LIGHT_MODEL = _inf.get("ollama_cloud_light_model", _LIGHT_MODEL)
    _HEAVY_MODEL = _inf.get("ollama_cloud_heavy_model", _HEAVY_MODEL)
    _TEACHER_MODEL = _inf.get("ollama_cloud_teacher_model", _TEACHER_MODEL)
except Exception:
    pass  # Use defaults

TASK_MODEL_MAP: dict[str, str] = {
    # Light — scoring, policy checks, haiku
    "meditation_scoring": _LIGHT_MODEL,
    "policy_check": _LIGHT_MODEL,
    "haiku": _LIGHT_MODEL,
    "skill_validation": _LIGHT_MODEL,
    "art_title": _LIGHT_MODEL,
    "language_teacher": _TEACHER_MODEL,   # dedicated — stronger new-word instruction-following
    "meta_teacher": _LIGHT_MODEL,
    # Medium — guardian analysis, social synthesis
    "guardian_veto": _MEDIUM_MODEL,
    "social_synthesis": _MEDIUM_MODEL,
    "document_distill": _MEDIUM_MODEL,
    # Heavy — research distillation, cognify, code gen
    "research_distill": _HEAVY_MODEL,
    "cognee_cognify": _HEAVY_MODEL,
    "agency_code_gen": _HEAVY_MODEL,
}

_DEFAULT_MODEL = _LIGHT_MODEL


def _as_candidates(listed, legacy) -> list[str]:
    """Ordered candidates for one tier: the explicit list, else the legacy single key."""
    if isinstance(listed, str):
        listed = [listed]
    out = [str(x).strip() for x in (listed or []) if str(x).strip()]
    if legacy and str(legacy).strip() and str(legacy).strip() not in out:
        out.append(str(legacy).strip())
    return out


def get_model_for_task(task_name: str) -> str:
    """Return the appropriate model for a given task name."""
    return TASK_MODEL_MAP.get(task_name, _DEFAULT_MODEL)


class OllamaCloudProvider(InferenceProvider):
    """Ollama Cloud inference provider — OpenAI-compatible chat/completions API."""

    #: Which line comes first; `[inference] inference_backup` names the one behind it (`lines.py`).
    first_line = "ollama_cloud"

    def __init__(self, cfg: dict[str, Any]):
        """Build provider from [inference] config section."""
        # Agno chat path uses gemma4:31b (highest quality available);
        # internal RPC callers pass model= explicitly via get_model_for_task.
        self._chat_model = cfg.get(
            "ollama_cloud_chat_model", _HEAVY_MODEL
        )
        self._lines = _lines.lines(cfg, self.first_line, self._chat_model)
        self._model_class_map = {
            "fast":  cfg.get("ollama_cloud_fast_model",  _LIGHT_MODEL),
            "light": cfg.get("ollama_cloud_light_model", _LIGHT_MODEL),
            "heavy": cfg.get("ollama_cloud_heavy_model", _HEAVY_MODEL),
        }
        self._model_class_candidates = {
            tier: _as_candidates(
                cfg.get(f"ollama_cloud_{tier}_models"),
                self._model_class_map.get(tier),
            )
            for tier in ("fast", "light", "heavy")
        }
        self._resolver = LiveModelResolver(fetch=self._fetch_live_models)
        self._cfg = cfg  # retained for get_agno_model()
        self._request_counts: dict[str, int] = {}
        self._total_tokens: dict[str, int] = {}
        self._shared_client: Optional["httpx.AsyncClient"] = None
        self._shared_client_loop: Optional[Any] = None
        self._admit_sem: Optional["asyncio.Semaphore"] = None
        self._admit_sem_loop: Optional[Any] = None
        self._admit_sem_limit: int = 0

    def _get_admit_sem(self, loop: Any) -> "asyncio.Semaphore":
        """R2.5 — the admission semaphore for the current loop. Rebuilt on loop change or when the configured limit
        changes (config hot-reload).
        """
        try:
            from titan_hcl.params import get_params
            limit = int((get_params("inference").get("autoscale", {}) or {}).get(
                "provider_max_concurrent", 8) or 8)
        except Exception:
            limit = 8
        limit = max(1, limit)
        if (self._admit_sem is None or self._admit_sem_loop is not loop
                or self._admit_sem_limit != limit):
            self._admit_sem = asyncio.Semaphore(limit)
            self._admit_sem_loop = loop
            self._admit_sem_limit = limit
        return self._admit_sem

    # ── Identity ──

    # ── live model catalogue ────────────────────────────────────────────────
    def _fetch_live_models(self) -> list[str]:
        """GET {base_url}/models — the provider's own list of what exists TODAY."""
        for line in self._lines:
            try:
                r = httpx.get(f"{line.url}/models", headers=line.headers, timeout=5.0)
                r.raise_for_status()
                live = [m["id"] for m in (r.json().get("data") or []) if m.get("id")]
                return live + [ours for ours, theirs in (line.names or {}).items() if theirs in live]
            except Exception as e:  # noqa: BLE001
                logger.warning("[Lines] %s does not say what it serves: %s", line.name, e)
                refused = e
        raise refused

    def resolve_model_class(self, model_class: str) -> str:
        """Tier → a model the provider ACTUALLY offers today."""
        cands = getattr(self, "_model_class_candidates", {}).get(model_class)
        if not cands:
            # Unknown class: keep the base behaviour rather than inventing one.
            return super().resolve_model_class(model_class)
        return self._resolver.resolve(model_class, cands)

    def invalidate_model_cache(self) -> None:
        """Drop the cached catalogue — call on a 404/410 so a retirement self-heals."""
        self._resolver.invalidate()

    @property
    def id(self) -> str:
        return self._chat_model

    @property
    def name(self) -> str:
        return "OllamaCloud"

    @property
    def base_url(self) -> str:
        return self._lines[0].url

    # ── Internal: track stats ──

    def _track(self, model: str, tokens: int = 0) -> None:
        self._request_counts[model] = self._request_counts.get(model, 0) + 1
        if tokens > 0:
            self._total_tokens[model] = self._total_tokens.get(model, 0) + tokens

    # ── Core surface ──

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        timeout: float = 60.0,
    ) -> str:
        """OpenAI-style chat completion. Returns content string or "" on failure."""
        waits = _lines.A_PERSON_WAITS.get()
        asked = _lines.in_order(self._lines, waits)
        # A helper question on the way to somebody's answer keeps its own short time: at home it would use up the answer's.
        deadline = _lines.give_up_at(asked[0] if asked and not waits else None, timeout)
        for line in asked:
            left = deadline - time.monotonic()
            _lines.asks(self._lines, line)
            said = await self._ask(line, model or self._chat_model, messages, temperature, max_tokens,
                                   left if line is asked[-1] else left * _lines.FIRST_SHARE, waits)
            if said is not None:
                return said
        return ""

    async def _ask(self, line: _lines.Line, ours: str, messages: list[dict[str, str]], temperature: float, max_tokens: int,
                   timeout: float, waits: bool) -> Optional[str]:
        """One line asked once. None: it did not answer."""
        use_model = line.model(ours)
        payload = {
            "model": use_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **line.body(use_model),
        }

        _t0 = time.perf_counter()
        try:
            _cur_loop = asyncio.get_running_loop()
        except RuntimeError:
            _cur_loop = None
        if (self._shared_client is not None
                and self._shared_client_loop is not _cur_loop):
            # Old client is bound to a different / closed loop — drop it (httpx
            # releases its transport on GC; the old loop is gone so we cannot
            # await aclose() here) and rebuild below on the current loop.
            self._shared_client = None
            self._shared_client_loop = None
        if self._shared_client is None:
            try:
                self._shared_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(timeout, connect=10.0),
                    limits=httpx.Limits(
                        max_keepalive_connections=4,
                        max_connections=8,
                        keepalive_expiry=300.0,  # 5 min keepalive
                    ),
                )
                self._shared_client_loop = _cur_loop
                logger.info(
                    "[OllamaCloud] shared httpx client initialized "
                    "(keepalive=300s, pool=4 idle / 8 max)")
            except Exception as _shared_err:
                logger.warning(
                    "[OllamaCloud] shared client init failed (%s) — "
                    "falling back to per-call client", _shared_err)
                self._shared_client = None
                self._shared_client_loop = None
        _sem = self._get_admit_sem(_cur_loop)
        await _sem.acquire()
        try:
            # The shared client keeps its connection: a new one costs 200 to 500 ms of handshake for each call.
            with _lines.counted(line, use_model, sum(len(str(m.get("content"))) for m in messages) // 3, max_tokens, waits) as used:
                _t_pool = time.perf_counter()
                async with contextlib.AsyncExitStack() as own:
                    client = self._shared_client or await own.enter_async_context(httpx.AsyncClient(timeout=timeout))
                    resp = await client.post(
                        f"{line.url}/chat/completions",
                        headers={**line.headers, "Content-Type": "application/json"},
                        json=payload,
                        timeout=timeout,
                    )
                    _t_net = time.perf_counter()
                    resp.raise_for_status()
                    data = resp.json()
                    _t_parse = time.perf_counter()
                used((data.get("usage") or {}).get("prompt_tokens") or 0, (data.get("usage") or {}).get("completion_tokens") or 0)

            content = (data["choices"][0]["message"].get("content") or "").strip()
            # finish_reason="length" ⇒ the model hit max_tokens and was HARD-CUT
            # mid-reply (the silent truncation behind "Titan got cut off"). Surface
            # it loudly so it's never invisible again (directive_error_visibility).
            _finish = (data["choices"][0].get("finish_reason") or "").strip()
            usage = data.get("usage") or {}
            self._track(use_model, usage.get("total_tokens", 0))
            line.answered()
            _lines.say(line, use_model, usage, time.perf_counter() - _t0, waits)
            _t_done = time.perf_counter()
            if _finish == "length":
                logger.warning(
                    "[OllamaCloud] reply TRUNCATED by max_tokens (model=%s "
                    "tokens=%d) — the tier's max_tokens ceiling cut the reply "
                    "mid-sentence; raise it for this lane if replies trail off",
                    use_model, usage.get("total_tokens", 0))

            # Stage timings (debug-level for routine, info-level when slow)
            stage_pool_ms = (_t_pool - _t0) * 1000
            stage_net_ms = (_t_net - _t_pool) * 1000
            stage_parse_ms = (_t_parse - _t_net) * 1000
            stage_post_ms = (_t_done - _t_parse) * 1000
            total_ms = (_t_done - _t0) * 1000
            log_fn = logger.info if total_ms > 3000 else logger.debug
            log_fn(
                "[OllamaCloud] chat %s done in %.0fms "
                "(pool=%.0f net=%.0f parse=%.0f post=%.0f) "
                "tokens=%d chars=%d finish=%s shared_client=%s",
                use_model, total_ms,
                stage_pool_ms, stage_net_ms, stage_parse_ms, stage_post_ms,
                usage.get("total_tokens", 0), len(content), _finish or "?",
                "yes" if self._shared_client is not None else "no",
            )
            return content
        except Exception as e:
            line.failed(e)
            self._track(use_model, 0)
            logger.warning(
                "[Lines] %s did not answer (model=%s, attempt=%d, rests %.0f s, after %.0f ms): %s: %s",
                line.name, use_model, line.failures, line.rests_until - time.time(),
                (time.perf_counter() - _t0) * 1000, type(e).__name__, e,
            )
            return None
        finally:
            _sem.release()   # R2.5 — always free the admission slot

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        timeout: float = 60.0,
    ) -> AsyncIterator[str]:
        """Server-sent-events streaming chat. Yields content chunks as they arrive."""
        line = next(iter(_lines.in_order(self._lines, _lines.A_PERSON_WAITS.get())), None)
        if line is None:
            return
        use_model = line.model(model or self._chat_model)
        payload = {
            "model": use_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            **line.body(use_model),
        }

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    f"{line.url}/chat/completions",
                    headers={
                        **line.headers,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data_str = line[len("data:"):].strip()
                        if data_str == "[DONE]":
                            break
                        if not data_str:
                            continue
                        try:
                            chunk = json.loads(data_str)
                            delta = chunk["choices"][0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                yield content
                        except (json.JSONDecodeError, KeyError, IndexError):
                            continue
            self._track(use_model, 0)
            line.answered()
        except Exception as e:
            line.failed(e)
            logger.warning(
                "[OllamaCloud] stream_chat() failed (model=%s, attempt=%d): %s",
                use_model, line.failures, e,
            )

    async def complete(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: str = "",
        temperature: float = 0.3,
        max_tokens: int = 500,
        timeout: float = 60.0,
    ) -> str:
        """Single-turn completion — signature absorbs legacy OllamaCloudClient positional API (model 2nd / system 3rd) so
        20+ migrated callsites work without keyword-only friction. utils/ollama_cloud.py was deleted, NOT shimmed —
        this method IS the canonical path.
        """
        # Use the canonical model default (light tier — gemma4:31b legacy)
        # NOT the heavy chat model. Preserves scoring + haiku + teacher
        # latency profiles.
        use_model = model or _DEFAULT_MODEL
        return await super().complete(
            prompt,
            system=system,
            model=use_model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )

    async def score(
        self,
        prompt: str,
        model: Optional[str] = None,
        timeout: float = 30.0,
    ) -> float:
        """Ask the LLM to rate something 0.0-1.0. Returns 0.5 fallback on failure."""
        response = await self.complete(
            prompt=prompt,
            system=(
                "You are a scoring system. Respond with ONLY a single "
                "decimal number between 0.0 and 1.0."
            ),
            model=model or _DEFAULT_MODEL,
            temperature=0.1,
            max_tokens=20,
            timeout=timeout,
        )
        if not response:
            return 0.5
        match = re.search(r"(\d+\.?\d*)", response)
        if match:
            val = float(match.group(1))
            return max(0.0, min(1.0, val))
        return 0.5

    # ── Agno integration ──

    def get_agno_model(self) -> Any:
        """Return the Agno model for the chat (an OpenAILike that returns whole answers)."""
        from titan_hcl.inference.whole_answer import WholeAnswerModel
        return WholeAnswerModel(
            main_model=self._chat_model,
            id=self._chat_model,
            name=self.name,
            api_key=self._lines[0].key,
            base_url=self._lines[0].url,
            lines=self._lines,
        )

    # ── Legacy back-compat properties (absorbed from deleted utils/ollama_cloud.py shim) ──
    # Some callsites access these directly rather than via get_stats(); preserve
    # the legacy public surface so all 20+ migrated callers continue to work.

    @property
    def request_counts(self) -> dict[str, int]:
        return dict(self._request_counts)

    @property
    def total_tokens(self) -> dict[str, int]:
        return dict(self._total_tokens)

    # ── Stats ──

    def get_stats(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "base_url": self._lines[0].url,
            "chat_model": self._chat_model,
            "request_counts": dict(self._request_counts),
            "total_tokens": dict(self._total_tokens),
            "total_requests": sum(self._request_counts.values()),
            "consecutive_failures": self._lines[0].failures,
            "in_backoff": self._lines[0].resting,
            "backoff_remaining_s": max(0.0, self._lines[0].rests_until - time.time()),
            "lines": [{"name": ln.name, "failures": ln.failures, "resting": ln.resting} for ln in self._lines],
        }
