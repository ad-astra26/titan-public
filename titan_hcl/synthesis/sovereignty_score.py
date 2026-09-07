"""Sovereignty score — the ONE token-economy metric ( P3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from titan_hcl.synthesis.cited_use import CitedUseDetector, SurfacedItem

__all__ = [
    "SovereigntyScore",
    "WEIGHT_E",
    "WEIGHT_V",
    "TX_ANCHORED_SOURCES",
    "compute_sovereignty_score",
]

WEIGHT_E = 0.7
WEIGHT_V = 0.3

TX_ANCHORED_SOURCES = frozenset({
    "recall",
    "synthesis_self_recall",
    "synthesis_concept_spine",
    "synthesis_self_skill",
    "synthesis_procedural_skill",
})


@dataclass(frozen=True)
class SovereigntyScore:
    """One reply's sovereignty decomposition. `s` is the anchored headline."""

    s: float                  # clamp(w_e·E + w_v·V, 0, 1) — the metric
    e: float                  # substrate-cited token share
    v: float                  # verification share (timechain/oracle; OVG-gated)
    cited_count: int          # |cited substrate items|
    verified_cited_count: int # |cited items whose source is tx_hash-anchored|
    response_token_count: int # |salient response tokens| (E denominator)


def compute_sovereignty_score(
    *,
    response_text: str,
    surfaced_items: Iterable[SurfacedItem],
    cited_item_ids: Iterable[str],
    detector: Optional[CitedUseDetector] = None,
    w_e: float = WEIGHT_E,
    w_v: float = WEIGHT_V,
    tx_anchored_sources: frozenset = TX_ANCHORED_SOURCES,
    oracle_verified: bool = False,
    consistency_ok: bool = True,
) -> SovereigntyScore:
    """Compute the per-reply sovereignty score `S = w_e·E + w_v·V`."""
    det = detector or CitedUseDetector()
    items = [it for it in (surfaced_items or [])
             if isinstance(it, SurfacedItem) and it.item_id]
    cited_ids = {str(i) for i in (cited_item_ids or []) if i}

    resp_tokens = det._tokenize_set(response_text or "")
    n_resp = len(resp_tokens)

    cited_items = [it for it in items if it.item_id in cited_ids]
    cited_count = len(cited_items)
    verified_cited = sum(1 for it in cited_items
                         if it.source in tx_anchored_sources)

    # E — union of cited items' salient tokens that actually appear in the
    # response (union so a token shared by two cited items is counted once),
    # over the salient response-token count.
    if n_resp and cited_items:
        attributed: set[str] = set()
        for it in cited_items:
            attributed |= det._salient_tokens(it) & resp_tokens
        e = len(attributed) / n_resp
    else:
        e = 0.0

    # V — verification share. Timechain-anchored cited fraction, lifted to 1.0
    # when the answer was oracle/sandbox-verified this turn, zeroed when the
    # reply failed the OVG consistency gate (module docstring).
    if not consistency_ok or not n_resp:
        # contradicted ground truth, or an empty reply that grounded nothing.
        v = 0.0
    elif oracle_verified:
        v = 1.0
    else:
        v = (verified_cited / cited_count) if cited_count else 0.0

    e = _clamp01(e)
    v = _clamp01(v)
    s = _clamp01(w_e * e + w_v * v)

    return SovereigntyScore(
        s=s, e=e, v=v,
        cited_count=cited_count,
        verified_cited_count=verified_cited,
        response_token_count=n_resp,
    )


def _clamp01(x: float) -> float:
    try:
        x = float(x)
    except Exception:
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x
