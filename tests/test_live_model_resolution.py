"""Model IDs rot under us — a tier must resolve against the LIVE list, or say it cannot.

WHY (measured 2026-08-25): `config.toml` pinned `ollama_cloud_fast_model = "gemma3:4b"`. The
provider had retired it, so **every fast/greeting-tier call returned HTTP 410 Gone** — and had been
for some time. Nothing reported it: the provider retried with backoff against a model that no longer
exists, and `resolve_model_class` silently fell back to `self.id` when a class was missing.

The same day, probing the live API showed the alias story is NOT uniform:
    gemma4            -> 200      gpt-oss           -> 404 (two sizes: :20b, :120b)
    gemma4:latest     -> 200      nemotron-3-nano   -> 404 (one size, still 404)
    qwen3.5           -> 200      gemma:latest      -> 404
So "just append :latest" would have silently broken the offload arm. The live list is the only
source of truth, and `/v1/models` exposes no family metadata to introspect.

THE CONTRACT (Maker, 2026-08-25):
  1. per-TIER candidate list first — ordered, first that resolves wins;
  2. then per-FAMILY fallback — a bare family name resolves IF it matches exactly ONE live id;
     an AMBIGUOUS family (several sizes) is refused, not guessed;
  3. on total failure, FAIL LOUDLY. Never silently substitute — a quiet downgrade is how you
     discover months later that Titan has been thinking with the wrong brain.
"""
from __future__ import annotations

import pytest

from titan_hcl.inference.model_resolver import (
    LiveModelResolver,
    ModelUnavailable,
)

# The real list measured on 2026-08-25.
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
    """The exact 2026-08-25 bug: gemma3:4b is gone, so the tier must move on, not pin to it."""
    assert _r().resolve("fast", ["gemma3:4b", "gemma4:31b"]) == "gemma4:31b"


def test_order_is_honoured_not_alphabetical():
    assert _r().resolve("heavy", ["qwen3.5:397b", "gemma4:31b"]) == "qwen3.5:397b"


# ── 2. per-family fallback ────────────────────────────────────────────────────────────
def test_a_bare_family_resolves_when_exactly_one_size_is_live():
    """`gemma4` matches only gemma4:31b — unambiguous, so it resolves."""
    assert _r().resolve("heavy", ["gemma4"]) == "gemma4:31b"


def test_an_AMBIGUOUS_family_is_REFUSED_not_guessed():
    """🚨 `gpt-oss` matches :20b AND :120b. Guessing picks a brain by coin-flip — and the LIVE API
    agrees, answering 404 for the bare name. Refuse and fall through."""
    with pytest.raises(ModelUnavailable):
        _r().resolve("offload", ["gpt-oss"])


def test_an_ambiguous_family_falls_through_to_the_next_candidate():
    assert _r().resolve("offload", ["gpt-oss", "gpt-oss:20b"]) == "gpt-oss:20b"


def test_a_family_with_no_sizes_still_resolves_exactly():
    """`glm-5.2` is listed with no size suffix at all — an exact hit, not a family match."""
    assert _r().resolve("heavy", ["glm-5.2"]) == "glm-5.2"


# ── 3. fail loudly ────────────────────────────────────────────────────────────────────
def test_total_failure_RAISES_and_never_substitutes():
    """Maker, 2026-08-25: fail loudly. A silent downgrade hides a wrong brain for months."""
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
    """A provider outage returning [] must not read as 'nothing is retired'.

    🚨 ASSERT THE REASON, not merely that it raised. The first version of this test used a bare
    `pytest.raises(ModelUnavailable)` and SURVIVED its own sabotage (2026-08-25): with the
    empty-list guard deleted, an empty catalogue still raises at the end of the loop simply because
    no candidate matched. The test could not tell "the guard fired" from "nothing matched", which
    is decoration — it passes while the guard it exists to prove is gone.
    """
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
    """On 404/410 the caller invalidates; the next resolve must see the NEW list, so a retired
    model heals on its own instead of retrying a corpse with backoff."""
    state = {"live": ["gemma4:31b"]}
    r = LiveModelResolver(fetch=lambda: list(state["live"]))
    assert r.resolve("heavy", ["gemma4:31b"]) == "gemma4:31b"
    state["live"] = ["qwen3.5:397b"]
    r.invalidate()
    assert r.resolve("heavy", ["gemma4:31b", "qwen3.5:397b"]) == "qwen3.5:397b"
