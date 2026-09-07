"""Resolve an abstract tier to a model the provider ACTUALLY offers, today."""
from __future__ import annotations

import logging
import threading
from typing import Callable, Iterable, Sequence

logger = logging.getLogger(__name__)


class ModelUnavailable(RuntimeError):
    """No candidate for a tier resolves against the provider's live model list."""


class LiveModelResolver:
    """Resolve tier → concrete model id against the provider's live catalogue."""

    def __init__(self, fetch: Callable[[], Iterable[str]]):
        self._fetch = fetch
        self._cache: list[str] | None = None
        self._lock = threading.Lock()

    # ── the live list ────────────────────────────────────────────────────────────────
    def available(self) -> list[str]:
        """Cached live ids. Fetched once; `invalidate()` forces a refetch."""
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
        """Drop the cache so the next resolve refetches."""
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
