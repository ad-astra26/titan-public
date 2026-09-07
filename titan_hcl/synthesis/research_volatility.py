"""research_volatility — DK Axis-1 deterministic durability classifier."""
from __future__ import annotations

import re

# Temporal volatility markers — the answer is "as of now" and goes stale.
_TEMPORAL_MARKERS = (
    "current", "currently", "latest", "now", "today", "tonight", "as of",
    "live", "right now", "at the moment", "this week", "this month",
    "this year", "recent", "recently", "up to date", "up-to-date", "ongoing",
    "breaking", "just announced", "so far",
)

# Quantitative-volatile markers — a number/measure that moves over time.
_QUANTITATIVE_MARKERS = (
    "price", "prices", "rate", "rates", "count", "how many", "how much",
    "balance", "market cap", "marketcap", "ranking", "rank", "trending",
    "score", "stock", "exchange rate", "valuation", "volume", "supply",
    "percentage of", "number of", "population of", "temperature", "weather",
    "forecast", "odds", "standings",
)

# Domain overrides — inherently volatile (real-time) vs inherently evergreen.
# `domain_hint` is the consolidation-LLM's coarse advisory label.
_VOLATILE_DOMAINS = frozenset((
    "market", "markets", "finance", "crypto", "cryptocurrency", "news",
    "weather", "sports", "prices", "trading", "stocks",
))
_EVERGREEN_DOMAINS = frozenset((
    "mathematics", "math", "philosophy", "philosophy_of_mind", "history",
    "physics", "chemistry", "biology", "neuroscience", "self", "definition",
    "definitions", "theory", "logic",
))


def classify_volatility(text: str, domain_hint: str = "") -> str:
    """Return ``"volatile"`` or ``"durable"`` for a research finding."""
    dom = (domain_hint or "").strip().lower()
    if dom:
        if dom in _VOLATILE_DOMAINS:
            return "volatile"
        if dom in _EVERGREEN_DOMAINS:
            return "durable"

    blob = (text or "").lower()
    if not blob.strip():
        return "durable"  # nothing to judge → keep (conservative; durable)

    # Word-boundary-ish scan for single tokens; substring for phrases.
    for marker in _TEMPORAL_MARKERS + _QUANTITATIVE_MARKERS:
        if " " in marker:
            if marker in blob:
                return "volatile"
        elif re.search(r"\b" + re.escape(marker) + r"\b", blob):
            return "volatile"
    return "durable"


def is_volatile(text: str, domain_hint: str = "") -> bool:
    return classify_volatility(text, domain_hint) == "volatile"


DEFAULT_VOLATILE_LIFETIME_EPOCHS = 417


def age_epochs(created_epoch: float, now_epochs: float) -> float:
    """Age in Titan emergent epochs = ``now_epochs − created_epoch``. A finding/ concept with `created_epoch` ≤ 0
    (legacy / unstamped) returns ``0.0`` — the M0 grandfather signal (uncomputable age → treated as fresh, never
    TTL'd). Clamped at 0 (a clock that went backwards never yields a negative age).
    """
    try:
        ce = float(created_epoch or 0.0)
        ne = float(now_epochs or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if ce <= 0.0 or ne <= 0.0:
        return 0.0
    return max(0.0, ne - ce)


def is_stale(created_epoch: float, now_epochs: float,
             lifetime_epochs: float = DEFAULT_VOLATILE_LIFETIME_EPOCHS) -> bool:
    """A volatile finding/concept is STALE once its emergent age reaches its `lifetime_epochs` half-life.
    Grandfathered rows (`created_epoch` ≤ 0) are NEVER stale (age_epochs → 0). Shared by the DK.3 idle-pass TTL
    (M2) AND the M1 mempool epoch-prune (and 's hot-path cache when it lands).
    """
    lt = float(lifetime_epochs or DEFAULT_VOLATILE_LIFETIME_EPOCHS)
    if lt <= 0.0:
        return False
    return age_epochs(created_epoch, now_epochs) >= lt


def freshness_weight(created_epoch: float, now_epochs: float,
                     lifetime_epochs: float = DEFAULT_VOLATILE_LIFETIME_EPOCHS
                     ) -> float:
    """Gradual decay multiplier ``max(0, 1 − age/lifetime)`` ∈ [0,1] for a volatile node's recall weight (M1). 1.0 at
    birth → 0.0 at the half-life (where the epoch-prune gate fires). Grandfathered rows → 1.0 (never decays).
    """
    lt = float(lifetime_epochs or DEFAULT_VOLATILE_LIFETIME_EPOCHS)
    if lt <= 0.0:
        return 1.0
    a = age_epochs(created_epoch, now_epochs)
    if a <= 0.0:
        return 1.0
    return max(0.0, 1.0 - a / lt)


__all__ = (
    "classify_volatility", "is_volatile",
    "DEFAULT_VOLATILE_LIFETIME_EPOCHS",
    "age_epochs", "is_stale", "freshness_weight",
)
