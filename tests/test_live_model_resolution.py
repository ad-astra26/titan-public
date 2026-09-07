"""Model IDs rot under us — a tier must resolve against the LIVE list, or say it cannot."""
from __future__ import annotations

import pytest

from titan_hcl.inference.model_resolver import (
    LiveModelResolver,
    ModelUnavailable,
)

LIVE = [
    "deepseek-v4-flash:0731", "deepseek-v4-flash:preview", "deepseek-v4-pro:0813",
    "deepseek-v4-pro:preview", "gemma4:31b", "glm-5.1", "glm-5.2", "gpt-oss:120b",
    "gpt-oss:20b", "kimi-k2.6", "kimi-k2.7-code", "kimi-k3", "minimax-m2.7",
    "minimax-m3", "mistral-large-3:675b", "nemotron-3-nano:30b", "nemotron-3-super",
    "nemotron-3-ultra", "qwen3.5:397b",
]


def _r(live=None):
    return LiveModelResolver(fetch=lambda: list(LIVE if live is None else live))


# ── 1. per-tier list, in order ────────────────────────────────────────────────────────
def test_the_first_candidate_that_resolves_wins():
    assert _r().resolve("heavy", ["gemma4:31b", "qwen3.5:397b"]) == "gemma4:31b"


def test_a_dead_candidate_is_SKIPPED_not_returned():
    """"""
    assert _r().resolve("fast", ["gemma3:4b", "gemma4:31b"]) == "gemma4:31b"


def test_order_is_honoured_not_alphabetical():
    assert _r().resolve("heavy", ["qwen3.5:397b", "gemma4:31b"]) == "qwen3.5:397b"


# ── 2. per-family fallback ────────────────────────────────────────────────────────────
def test_a_bare_family_resolves_when_exactly_one_size_is_live():
    """`gemma4` matches only gemma4:31b — unambiguous, so it resolves."""
    assert _r().resolve("heavy", ["gemma4"]) == "gemma4:31b"


def test_an_AMBIGUOUS_family_is_REFUSED_not_guessed():
    """Guessing picks a brain by coin-flip — and the LIVE API agrees, answering 404 for the bare name. Refuse and
    fall through.
    """
    with pytest.raises(ModelUnavailable):
        _r().resolve("offload", ["gpt-oss"])


def test_an_ambiguous_family_falls_through_to_the_next_candidate():
    assert _r().resolve("offload", ["gpt-oss", "gpt-oss:20b"]) == "gpt-oss:20b"


def test_a_family_with_no_sizes_still_resolves_exactly():
    """`glm-5.2` is listed with no size suffix at all — an exact hit, not a family match."""
    assert _r().resolve("heavy", ["glm-5.2"]) == "glm-5.2"


# ── 3. fail loudly ────────────────────────────────────────────────────────────────────
def test_total_failure_RAISES_and_never_substitutes():
    """A silent downgrade hides a wrong brain for months."""
    with pytest.raises(ModelUnavailable) as e:
        _r().resolve("heavy", ["gemma3:4b", "llama-2:7b"])
    msg = str(e.value)
    assert "heavy" in msg                       # names the TIER that failed
    assert "gemma3:4b" in msg                   # names what it tried
    assert "gemma4:31b" in msg or "live" in msg  # tells the operator what IS available


def test_an_empty_candidate_list_is_a_refusal_not_a_default():
    with pytest.raises(ModelUnavailable):
        _r().resolve("heavy", [])


def test_an_EMPTY_live_list_fails_closed():
    """A provider outage returning [] must not read as 'nothing is retired'."""
    with pytest.raises(ModelUnavailable, match="EMPTY"):
        _r([]).resolve("heavy", ["gemma4:31b"])


# ── 4. caching + invalidation ─────────────────────────────────────────────────────────
def test_the_live_list_is_fetched_ONCE_not_per_call():
    calls = {"n": 0}
    def fetch():
        calls["n"] += 1
        return list(LIVE)
    r = LiveModelResolver(fetch=fetch)
    for _ in range(5):
        r.resolve("heavy", ["gemma4:31b"])
    assert calls["n"] == 1, f"fetched {calls['n']}x — the list must be cached"


def test_invalidate_forces_a_refetch_so_a_410_can_self_heal():
    """On 404/410 the caller invalidates; the next resolve must see the NEW list, so a retired model heals on its own
    instead of retrying a corpse with backoff.
    """
    state = {"live": ["gemma4:31b"]}
    r = LiveModelResolver(fetch=lambda: list(state["live"]))
    assert r.resolve("heavy", ["gemma4:31b"]) == "gemma4:31b"
    state["live"] = ["qwen3.5:397b"]
    r.invalidate()
    assert r.resolve("heavy", ["gemma4:31b", "qwen3.5:397b"]) == "qwen3.5:397b"
