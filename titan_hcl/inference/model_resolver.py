"""Resolve an abstract tier to a model the provider ACTUALLY offers, today.

🚨 WHY THIS EXISTS — measured, not theorised (2026-08-25).
`config.toml` pinned `ollama_cloud_fast_model` at a tag the provider had retired, so **every
fast/greeting-tier call returned HTTP 410 Gone**, and had been for some time. Nothing surfaced it:
the client retried a corpse with backoff, and `resolve_model_class()` silently fell back to
`self.id` whenever a class was missing. A pinned tag plus a silent fallback is a tier that can die
without anyone noticing.

**Aliases are NOT a fix.** Probing the live API the same day:

    gemma4          -> 200        gpt-oss          -> 404   (two sizes: :20b and :120b)
    gemma4:latest   -> 200        nemotron-3-nano  -> 404   (ONE size, still 404)
    qwen3.5         -> 200        gemma:latest     -> 404

`nemotron-3-nano:30b` is single-size and still 404s while `qwen3.5:397b` resolves bare — the
aliasing is not predictable per family, so "just append `:latest`" would have silently broken the
offload arm. `/v1/models` carries only `id, object, created, owned_by` — there is no family or alias
metadata to introspect. **The live list is the only source of truth.**

THE CONTRACT (Maker, 2026-08-25) — two levels, then a refusal:
  1. **per-TIER list first** — ordered candidates, the first that resolves wins;
  2. **then per-FAMILY** — a bare family name resolves IFF it matches exactly ONE live id;
  3. **on total failure, FAIL LOUDLY** — never substitute.

🚨 **An AMBIGUOUS family is refused, never guessed.** `gpt-oss` matches `:20b` and `:120b`; picking
one is choosing Titan's brain by coin-flip, and the size difference is 6x. The live API agrees —
it answers 404 for that bare name rather than choosing. We mirror the provider's own refusal.

🚨 **And the silent-substitution ban is the whole point.** Quietly degrading `heavy` to whatever
happens to answer means Titan reasons with the wrong brain and every metric still looks green. The
failure has to arrive as an exception at the moment of resolution, naming the tier, what was tried,
and what IS live — so the operator can fix config instead of investigating symptoms.
"""
from __future__ import annotations

import logging
import threading
from typing import Callable, Iterable, Sequence

logger = logging.getLogger(__name__)


class ModelUnavailable(RuntimeError):
    """No candidate for a tier resolves against the provider's live model list."""


class LiveModelResolver:
    """Resolve tier → concrete model id against the provider's live catalogue.

    `fetch` returns the live model ids. It is injected rather than hard-wired so this logic is
    testable without a network, and so a second provider can reuse it.
    """

    def __init__(self, fetch: Callable[[], Iterable[str]]):
        self._fetch = fetch
        self._cache: list[str] | None = None
        self._lock = threading.Lock()

    # ── the live list ────────────────────────────────────────────────────────────────
    def available(self) -> list[str]:
        """Cached live ids. Fetched once; `invalidate()` forces a refetch.

        Cached because the catalogue changes on the provider's release cadence, not per request —
        and a resolver that fetched per call would add a network round trip to every completion.
        """
        with self._lock:
            if self._cache is None:
                try:
                    self._cache = [str(m) for m in self._fetch()]
                except Exception as e:  # noqa: BLE001
                    # FAIL CLOSED. An unreachable catalogue is "I do not know what is live",
                    # which must not read as "everything I have pinned is fine".
                    raise ModelUnavailable(
                        f"could not fetch the provider's live model list: {e}. "
                        f"Refusing to resolve a tier against an unknown catalogue — a pinned model "
                        f"that was retired would otherwise look healthy."
                    ) from e
            return list(self._cache)

    def invalidate(self) -> None:
        """Drop the cache so the next resolve refetches.

        Call this on a 404/410 from the provider: it means the catalogue moved under us, and
        refetching lets a retired model heal on the next resolve instead of being retried with
        backoff forever (which is exactly what happened to `gemma3:4b`).  # retired-ok: the incident
        """
        with self._lock:
            self._cache = None

    # ── resolution ───────────────────────────────────────────────────────────────────
    def resolve(self, tier: str, candidates: Sequence[str]) -> str:
        """First candidate that resolves. Raises `ModelUnavailable` if none do."""
        live = self.available()
        if not live:
            raise ModelUnavailable(
                f"tier {tier!r}: the provider's live model list is EMPTY. Failing closed rather "
                f"than assuming the configured models are still offered.")

        tried: list[str] = []
        for cand in candidates:
            cand = str(cand).strip()
            if not cand:
                continue
            tried.append(cand)

            # (1) exact id — the unambiguous case, and the one config should prefer.
            if cand in live:
                return cand

            # (2) family fallback — only when the family is UNAMBIGUOUS.
            if ":" not in cand:
                matches = sorted(m for m in live if m.startswith(cand + ":"))
                if len(matches) == 1:
                    logger.info(
                        "[model_resolver] tier=%s family %r -> %s (sole live size)",
                        tier, cand, matches[0])
                    return matches[0]
                if len(matches) > 1:
                    # Refuse, do not guess — see the module docstring.
                    logger.warning(
                        "[model_resolver] tier=%s family %r is AMBIGUOUS across %s — refusing to "
                        "choose; name the size explicitly in config.", tier, cand, matches)

        raise ModelUnavailable(
            f"tier {tier!r}: none of the configured models resolve against the provider's live "
            f"list. tried={tried or '(none configured)'}; live={sorted(live)}. "
            f"Fix the tier's candidate list in [inference] — this is NOT substituted silently, "
            f"because a quiet downgrade means Titan reasons with the wrong brain while every "
            f"metric still reads green.")
