"""titan_hcl.inference — Pluggable LLM inference provider abstraction."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Optional

from .base import InferenceProvider
from .venice import VeniceProvider, VeniceSessionProvider
from .openrouter import OpenRouterProvider
from .ollama_cloud import OllamaCloudProvider, TASK_MODEL_MAP, get_model_for_task
from .custom import CustomProvider

logger = logging.getLogger(__name__)

__all__ = [
    "InferenceProvider",
    "VeniceProvider",
    "VeniceSessionProvider",
    "OpenRouterProvider",
    "OllamaCloudProvider",
    "CustomProvider",
    "get_provider",
    "his_provider",
    "resolve_internal_provider_name",
    "TASK_MODEL_MAP",
    "get_model_for_task",
]


# Registry — name → constructor callable taking (cfg: dict) → InferenceProvider
_PROVIDER_MAP: dict[str, Callable[[dict[str, Any]], InferenceProvider]] = {
    "venice": VeniceProvider,
    "venice_session": VeniceSessionProvider,
    "openrouter": OpenRouterProvider,
    "ollama_cloud": OllamaCloudProvider,
    "custom": CustomProvider,
}


def get_provider(name: str, cfg: dict[str, Any]) -> InferenceProvider:
    """Factory — construct a provider instance by name."""
    if name not in _PROVIDER_MAP:
        raise ValueError(
            f"Unknown inference provider: '{name}'. "
            f"Known providers: {sorted(_PROVIDER_MAP.keys())}. "
            f"To add a new provider, see titan_hcl/inference/__init__.py."
        )
    return _PROVIDER_MAP[name](cfg)


def resolve_internal_provider_name(cfg: dict[str, Any] | None = None) -> str:
    """Config-driven provider name for INTERNAL-ops workers (distillation, meditation scoring, perturbation,
    synthesis proposers) — NO hardcoded literal.
    """
    cfg = cfg or {}
    name = cfg.get("internal_inference_provider") or cfg.get("inference_provider")
    if not name:
        from titan_hcl.params import get_params
        _inf = get_params("inference") or {}
        name = _inf.get("internal_inference_provider") or _inf.get(
            "inference_provider"
        )
    if not name:
        raise ValueError(
            "No inference provider configured — set [inference] "
            "inference_provider (or internal_inference_provider) in config.toml "
            "(no hardcoded default)."
        )
    return name


class HisProvider:
    """The provider his settings name now. It asks them at most once a second and is built anew when they changed; a
    question already on its way ends with the one it was asked of. Settings nothing can be built from leave the
    old one in place.
    """

    _LOOK_S = 1.0

    def __init__(self, name_of: Callable[[dict[str, Any]], str], also: Optional[dict[str, Any]] = None):
        self._name_of, self._also = name_of, dict(also or {})
        self._lock, self._looked = threading.Lock(), float("-inf")
        self._built_from: Optional[dict[str, Any]] = None
        self._provider: Optional[InferenceProvider] = None
        self._now()

    def _now(self) -> InferenceProvider:
        with self._lock:
            if time.monotonic() - self._looked >= self._LOOK_S or self._provider is None:
                self._look()
                self._looked = time.monotonic()
            return self._provider

    def _look(self) -> None:
        from titan_hcl.params import get_params
        # `autoscale` is read live by those who use it
        cfg = {k: v for k, v in {**(get_params("inference") or {}), **self._also}.items() if k != "autoscale"}
        if cfg == self._built_from:
            return
        try:
            new = get_provider(self._name_of(cfg), cfg)
        except Exception as e:
            if self._provider is None:
                raise
            logger.error("[Inference] the new settings of his language model cannot be used, the old ones stay: %s", e)
        else:
            if self._provider is not None:
                logger.info("[Inference] his language model was changed: %s, %s", new.name, new.id)
            self._provider = new
        self._built_from = cfg

    def __bool__(self) -> bool:
        """Is there a model? A cloud needs a key, a server of one's own does not."""
        return _usable(self._now())

    def __getattr__(self, what: str) -> Any:
        if what.startswith("__"):
            raise AttributeError(what)
        return getattr(self._now(), what)


def his_provider(for_people: bool = False, also: Optional[dict[str, Any]] = None) -> HisProvider:
    """For his own work, or `for_people`: for what he says to somebody. `also`: settings of the caller that come
    before those of `[inference]`.
    """
    return HisProvider(_name_for_people if for_people else resolve_internal_provider_name, also)


def _name_for_people(cfg: dict[str, Any]) -> str:
    name = cfg.get("provider") or cfg.get("inference_provider")
    if not name:
        raise ValueError("No inference provider configured: set [inference] inference_provider (there is no default)")
    return name


def _usable(provider: InferenceProvider) -> bool:
    if isinstance(provider, OllamaCloudProvider):
        return any(line.key for line in provider._lines)
    return bool(getattr(provider, "_api_key", True))

