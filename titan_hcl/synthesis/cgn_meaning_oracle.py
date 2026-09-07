"""`CGNMeaningOracle` (graduates the P4 stub)."""
from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Callable, Optional

from titan_hcl.synthesis.plugs import (
    ConceptRef,
    FeltContext,
    Grounding,
    MeaningStrand,
)

logger = logging.getLogger(__name__)


ConceptReader = Callable[[str, int], Optional[dict]]

CGNGrounder = Callable[[str, int, float, float, dict], Optional[dict]]


def _default_concept_reader(concept_id: str, version: int) -> Optional[dict]:
    """No-op reader — synthesis_worker MUST inject the real one at boot. Surfaces clearly in tests + logs (returns
    None → empty strand).
    """
    logger.debug(
        "[cgn_meaning_oracle] default concept_reader called for %s:v%d — "
        "synthesis_worker should inject a real reader", concept_id, version,
    )
    return None


def _default_cgn_grounder(
    concept_id: str, version: int, valence: float, arousal: float, neuromods: dict,
) -> Optional[dict]:
    """No-op grounder — synthesis_worker MUST inject the real one at boot."""
    logger.debug(
        "[cgn_meaning_oracle] default cgn_grounder called — synthesis_worker "
        "should inject a real grounder; returning degraded stub",
    )
    return None


class CGNMeaningOracle:
    """`MeaningOraclePlug` graduating `cgn_bridge.py`'s P4 stub."""

    oracle_id: str = "cgn"
    cost_class: str = "free"

    def __init__(
        self,
        *,
        concept_reader: ConceptReader = _default_concept_reader,
        cgn_grounder: CGNGrounder = _default_cgn_grounder,
        now_fn: Callable[[], float] = time.time,
    ):
        self._concept_reader = concept_reader
        self._cgn_grounder = cgn_grounder
        self._now_fn = now_fn

    # ── meaning_of ──────────────────────────────────────────────────────

    def meaning_of(self, concept: ConceptRef) -> MeaningStrand:
        """Read the four spine strands for a concept."""
        try:
            row = self._concept_reader(concept.concept_id, concept.version)
        except Exception:
            logger.exception(
                "[cgn_meaning_oracle] concept_reader raised for %s:v%d",
                concept.concept_id, concept.version,
            )
            row = None

        if not isinstance(row, dict):
            return MeaningStrand(concept=concept)

        return MeaningStrand(
            concept=concept,
            declarative_anchors=list(row.get("declarative_anchors", []) or []),
            procedural_anchors=list(row.get("procedural_anchors", []) or []),
            episodic_anchors=list(row.get("episodic_anchors", []) or []),
            felt_anchors=list(row.get("felt_anchors", []) or []),
        )

    # ── ground ──────────────────────────────────────────────────────────

    def ground(self, concept: ConceptRef, felt: FeltContext) -> Grounding:
        """Request CGN to ground this concept in the felt context."""
        valence = float(felt.valence)
        arousal = float(felt.arousal)
        neuromods = dict(felt.neuromods or {})

        result: Optional[dict] = None
        try:
            result = self._cgn_grounder(
                concept.concept_id, concept.version, valence, arousal, neuromods,
            )
        except Exception:
            logger.exception(
                "[cgn_meaning_oracle] cgn_grounder raised for %s:v%d",
                concept.concept_id, concept.version,
            )
            result = None

        if not isinstance(result, dict):
            # CGN degraded — surface a degraded Grounding (strength=0)
            # so consumer knows the felt strand is unattached. NEVER
            # invent a real grounding — /.
            return Grounding(
                concept=concept,
                grounding_id="",
                strength=0.0,
                ts=self._now_fn(),
            )

        grounding_id = str(result.get("grounding_id") or "")
        # Authored by CGN — if CGN didn't supply an id, we don't make one
        # up (the consumer can detect the missing id and re-request later).
        strength = float(result.get("strength", 0.0) or 0.0)
        # Clamp strength to [0, 1] defensively — out-of-range CGN reply
        # likely means schema drift; treat as degraded grounding.
        if not (0.0 <= strength <= 1.0):
            logger.warning(
                "[cgn_meaning_oracle] CGN returned strength=%s outside [0,1]; "
                "clamping to 0.0 (degraded)", strength,
            )
            strength = 0.0
        ts = float(result.get("ts", self._now_fn()) or self._now_fn())

        return Grounding(
            concept=concept,
            grounding_id=grounding_id,
            strength=strength,
            ts=ts,
        )


__all__ = (
    "CGNMeaningOracle",
    "ConceptReader",
    "CGNGrounder",
)
