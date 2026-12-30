"""FU-2 — Ollama Cloud LLM proposer wiring tests."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from titan_hcl.synthesis.consolidation import Cluster, LLMProposal, TxCandidate
from titan_hcl.synthesis.consolidation_defaults import (
    make_default_llm_propose,
)


def _cluster_with(tags=("topic:linux",), n=3):
    return Cluster(members=[
        TxCandidate(
            tx_hash=f"t{i}", fork="declarative", tags=tags, embedding=None,
        )
        for i in range(n)
    ])


# ── Provider factory contract ──────────────────────────────────────


def test_get_provider_ollama_cloud_imports_cleanly():
    """The factory entry point synthesis_worker calls at boot must import without side effects. Doesn't construct a
    provider (which would require a real API key).
    """
    from titan_hcl.inference import get_provider
    assert callable(get_provider)


def test_get_provider_ollama_cloud_with_api_key_constructs():
    """get_provider('ollama_cloud', {'ollama_cloud_api_key': 'fake'}) constructs an OllamaCloudProvider instance (no
    network call yet).
    """
    from titan_hcl.inference import get_provider
    p = get_provider("ollama_cloud", {
        "ollama_cloud_api_key": "fake-key-for-test",
    })
    assert p is not None
    assert hasattr(p, "complete")
    assert hasattr(p, "chat")


def test_get_provider_unknown_raises():
    """The factory raises ValueError for an unregistered provider name."""
    from titan_hcl.inference import get_provider
    with pytest.raises(ValueError):
        get_provider("nonexistent_provider", {})


# ── make_default_llm_propose binding ───────────────────────────────


class _StubProvider:
    """Async-compatible stub matching the InferenceProvider contract."""

    def __init__(self, response: str = "", raise_exc=None):
        self._response = response
        self._raise = raise_exc

    async def complete(self, **_kw) -> str:
        if self._raise is not None:
            raise self._raise
        return self._response


def test_make_default_llm_propose_returns_callable():
    p = _StubProvider(response="ACTION: reject\nREASON: test")
    propose = make_default_llm_propose(p)
    assert callable(propose)


def test_propose_fn_parses_new_concept_response():
    response = (
        "ACTION: new_concept\n"
        "CONCEPT_ID: metaplex_nft_minting\n"
        "NAME: Metaplex NFT minting\n"
        "MEMORY_TYPE: procedural\n"
        "REASON: cluster of 3 mint attempts"
    )
    propose = make_default_llm_propose(_StubProvider(response=response))
    result = propose(_cluster_with())
    assert isinstance(result, LLMProposal)
    assert result.action == "new_concept"
    assert result.concept_id == "metaplex_nft_minting"
    assert result.memory_type == "procedural"


def test_propose_fn_parses_version_bump_response():
    response = (
        "ACTION: version_bump\n"
        "CONCEPT_ID: linux_terminal\n"
        "NAME: Linux terminal\n"
        "MEMORY_TYPE: declarative\n"
        "REASON: enriched"
    )
    propose = make_default_llm_propose(_StubProvider(response=response))
    result = propose(_cluster_with())
    assert result.action == "version_bump"
    assert result.concept_id == "linux_terminal"


def test_propose_fn_provider_exception_returns_reject():
    """The worker boot wiring must never let an LLM exception kill the consolidation pass — provider errors degrade
    to REJECT.
    """
    propose = make_default_llm_propose(
        _StubProvider(raise_exc=RuntimeError("ollama 503")),
    )
    result = propose(_cluster_with())
    assert result.action == "reject"
    assert "RuntimeError" in result.reason


# ── Worker boot path integration (mock the full chain) ─────────────


@pytest.mark.parametrize("key, reason", [("", "llm_proposer_unconfigured"), ("a key", "llm_provider_error: ConnectionError")])
def test_without_a_key_nothing_is_asked_and_everything_rejected(monkeypatch, key, reason):
    """The provider his worker takes. The moment there is a key, it is asked."""
    from titan_hcl.inference import OllamaCloudProvider, his_provider

    async def refuses(self, *_a, **_kw):
        raise ConnectionError("asked")
    monkeypatch.setattr(OllamaCloudProvider, "complete", refuses)
    monkeypatch.setattr("titan_hcl.params.get_params", lambda _section: {"inference_provider": "ollama_cloud", "ollama_cloud_api_key": key})
    result = make_default_llm_propose(his_provider())(_cluster_with())
    assert (result.action, result.reason) == ("reject", reason)
