"""titan_hcl.inference.base — abstract InferenceProvider contract."""
from __future__ import annotations

import abc
from typing import Any, AsyncIterator, Optional


class InferenceProvider(abc.ABC):
    """Abstract base class for all LLM inference providers."""

    # ── Identity (subclasses populate via @property or set in __init__) ──

    @property
    @abc.abstractmethod
    def id(self) -> str:
        """Model identifier (e.g. 'llama-3.3-70b', 'gemma4:31b')."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Human-readable provider name (e.g. 'VeniceAI', 'OllamaCloud')."""

    @property
    @abc.abstractmethod
    def base_url(self) -> str:
        """Base URL of the upstream API (with no trailing slash)."""

    # ── Core inference surface (subclasses MUST implement) ──

    @abc.abstractmethod
    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        timeout: float = 60.0,
    ) -> str:
        """OpenAI-style chat completion."""

    @abc.abstractmethod
    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        timeout: float = 60.0,
    ) -> AsyncIterator[str]:
        """Streaming chat completion — async iterator yielding content chunks."""

    # ── Convenience wrappers (subclasses MAY override for efficiency) ──

    async def complete(
        self,
        prompt: str,
        *,
        system: str = "",
        model: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 500,
        timeout: float = 60.0,
    ) -> str:
        """Single-turn convenience wrapper over chat()."""
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return await self.chat(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )

    async def distill(
        self,
        text: str,
        *,
        instruction: str = "Summarize concisely",
        model: Optional[str] = None,
        max_tokens: int = 500,
        timeout: float = 60.0,
    ) -> str:
        """Document distillation convenience wrapper over complete()."""
        return await self.complete(
            prompt=f"{instruction}:\n\n{text}",
            model=model,
            temperature=0.3,
            max_tokens=max_tokens,
            timeout=timeout,
        )

    # ── Model-class resolution (provider-agnostic tier routing) ──

    def resolve_model_class(self, model_class: str) -> str:
        """Map abstract model-class name → concrete provider model ID."""
        return getattr(self, "_model_class_map", {}).get(model_class, self.id)

    # ── Agno integration (optional — only providers used by agno_worker) ──

    def get_agno_model(self) -> Any:
        """Return an Agno-compatible model instance."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not provide an Agno model wrapper. "
            f"Override get_agno_model() in the subclass to enable agno_worker use."
        )

    # ── Stats (subclasses SHOULD override) ──

    def get_stats(self) -> dict[str, Any]:
        """Return per-provider usage stats for Observatory + health monitor."""
        return {}
