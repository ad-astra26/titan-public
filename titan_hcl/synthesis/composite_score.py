"""ACT-R composite retrieval score (arch)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Optional


# Defaults match arch; runtime values come from titan_params.toml.
DEFAULT_W_B = 1.0      # base-level activation weight
DEFAULT_W_S = 1.0      # spreading activation weight
DEFAULT_W_R = 1.0      # cosine relevance weight
DEFAULT_W_P = 1.0      # importance weight
DEFAULT_COLD_START_B = 0.5     # arch — cold items default to 0.5

# Floor for `(now - t_j)^(-d)` etc. inside base_level; mirrored here for
# the cold-start substitution boundary (any base_level ≤ this is treated
# as cold-start).
COLD_START_SENTINEL = float("-inf")


@dataclass
class Candidate:
    """One retrieval candidate fed into composite_score."""

    item_id: str
    cosine: float
    importance: float = 0.5
    payload: object = None     # opaque pointer (the original node dict / TX hash)


@dataclass
class ScoredCandidate:
    """A candidate annotated with the full composite breakdown for observability + debugging. Sort by `.score`
    descending.
    """

    candidate: Candidate
    score: float
    base_level: float              # raw B_i from activation lookup (may be -inf)
    norm_base_level: float         # z-scored over the candidate pool
    cosine: float                  # clamped [0,1]
    importance: float
    weights: tuple[float, float, float, float]    # (w_b, w_s, w_r, w_p)


def _zscore(values: list[float], cold_default: float) -> list[float]:
    """Z-score normalize a list of values. Cold-start sentinels (-inf) are SUBSTITUTED with `cold_default` BEFORE
    normalization so they don't poison the mean/std.
    """
    if not values:
        return []
    substituted = [
        cold_default if v == COLD_START_SENTINEL or not math.isfinite(v) else v
        for v in values
    ]
    n = len(substituted)
    if n == 1:
        return [0.0]
    mean = sum(substituted) / n
    var = sum((x - mean) ** 2 for x in substituted) / n
    std = math.sqrt(var)
    if std == 0.0:
        # All values identical — no signal in the activation axis.
        return [0.0] * n
    return [(x - mean) / std for x in substituted]


def composite_score(
    candidates: Iterable[Candidate],
    activation_lookup: Callable[[list[str]], dict[str, float]],
    spreading_lookup: Optional[Callable[[list[str]], dict[str, float]]] = None,
    *,
    w_b: float = DEFAULT_W_B,
    w_s: float = DEFAULT_W_S,
    w_r: float = DEFAULT_W_R,
    w_p: float = DEFAULT_W_P,
    cold_start_b: float = DEFAULT_COLD_START_B,
) -> list[ScoredCandidate]:
    """Score + sort candidates by composite retrieval score (arch)."""
    cands = list(candidates)
    if not cands:
        return []

    ids = [c.item_id for c in cands]
    activations = activation_lookup(ids) or {}
    base_levels = [activations.get(c.item_id, COLD_START_SENTINEL) for c in cands]
    norm_bs = _zscore(base_levels, cold_default=cold_start_b)

    if spreading_lookup is not None:
        spreading = spreading_lookup(ids) or {}
        spreads = [spreading.get(c.item_id, 0.0) for c in cands]
    else:
        spreads = [0.0] * len(cands)

    scored: list[ScoredCandidate] = []
    for c, b, nb, sp in zip(cands, base_levels, norm_bs, spreads):
        cos = max(0.0, min(1.0, c.cosine))     # defensive clamp
        imp = c.importance
        score = w_b * nb + w_s * sp + w_r * cos + w_p * imp
        scored.append(ScoredCandidate(
            candidate=c, score=score,
            base_level=b, norm_base_level=nb,
            cosine=cos, importance=imp,
            weights=(w_b, w_s, w_r, w_p),
        ))

    scored.sort(key=lambda sc: sc.score, reverse=True)
    return scored


__all__ = [
    "Candidate", "ScoredCandidate", "composite_score",
    "DEFAULT_W_B", "DEFAULT_W_S", "DEFAULT_W_R", "DEFAULT_W_P",
    "DEFAULT_COLD_START_B", "COLD_START_SENTINEL",
    "make_kuzu_spreading_lookup",
]


# ─── — Kuzu Concept-spine spreading-activation lookup ────


def _candidate_id_to_concept_id(item_id: str) -> str | None:
    """Extract the spine concept_id from a candidate item_id, or None if the item isn't concept-keyed. P4 spreading
    contributes ONLY to concept-keyed candidates because that's where the spine carries edges. Other item_id
    namespaces (`mem:`, `tc:`, `skill:`, `fork:`) get spreading = 0 in P4; later phases may extend the mapping as
    consolidation materializes more concept-spine entries.
    """
    if not item_id:
        return None
    if item_id.startswith("concept:"):
        rest = item_id[len("concept:"):]
        return rest.split(":v", 1)[0] or None
    return None


def make_kuzu_spreading_lookup(
    kuzu_reader,
    buffer_entities: list[str],
    *,
    S: float = 2.0,
    neighbor_fetch_cap: int = 50,
):
    """Build a spreading_lookup function bound to the current buffer state."""
    import math

    reachable: dict[str, float] = {}
    for buf in buffer_entities or []:
        if not buf:
            continue
        try:
            neighbors = kuzu_reader.spine_concept_neighbors(
                buf, limit=neighbor_fetch_cap,
            )
        except Exception:
            # Soft-fail per BridgeRecall contract.
            continue
        if not neighbors:
            continue
        fan_j = len(neighbors)
        contribution = S - math.log(fan_j)
        if contribution <= 0:
            # Very dense node (ln(fan_j) >= S) → no contribution. Matches
            # arch "saturation" intuition: ubiquitous concepts can't
            # discriminate, so they shouldn't pull the score.
            continue
        for nb_id, _nb_version in neighbors:
            reachable[nb_id] = reachable.get(nb_id, 0.0) + contribution

    def _lookup(item_ids: list[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for iid in item_ids:
            cid = _candidate_id_to_concept_id(iid)
            if cid is None:
                continue
            score = reachable.get(cid)
            if score is not None:
                out[iid] = score
        return out

    return _lookup
