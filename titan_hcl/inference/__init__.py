"""titan_hcl.inference — Pluggable LLM inference provider abstraction."""
from __future__ import annotations

from typing import Any, Callable

from .base import InferenceProvider
from .venice import VeniceProvider, VeniceSessionProvider
from .lines import lines as _lines
from .openrouter import OpenRouterProvider
from .ollama_cloud import OllamaCloudProvider, TASK_MODEL_MAP, get_model_for_task
from .custom import CustomProvider

__all__ = [
    "InferenceProvider",
    "VeniceProvider",
    "VeniceSessionProvider",
    "OpenRouterProvider",
    "has_a_model",
    "OllamaCloudProvider",
    "CustomProvider",
    "get_provider",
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


def has_a_model(cfg: dict[str, Any]) -> bool:
    """Is there a model for his own work? A cloud needs a key, a server of one's own does not."""
    name = resolve_internal_provider_name(cfg)
    if name in ("ollama_cloud", "openrouter"):
        return any(line.key for line in _lines(cfg, name, ""))
    return bool(getattr(get_provider(name, cfg), "_api_key", True))
