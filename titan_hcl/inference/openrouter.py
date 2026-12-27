"""OpenRouter as the first line to a language model. What it says and does is the provider of `ollama_cloud.py`;
which line comes first is all that differs.
"""
from __future__ import annotations

from .ollama_cloud import OllamaCloudProvider


class OpenRouterProvider(OllamaCloudProvider):
    first_line = "openrouter"

    @property
    def name(self) -> str:
        return "OpenRouter"
