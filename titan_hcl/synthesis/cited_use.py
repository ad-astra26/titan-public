"""CitedUseDetector — strict "LLM cited" gate heuristic (Synthesis Engine)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

__all__ = ["SurfacedItem", "CitedUseDetector", "knowledge_moment_signal"]


@dataclass
class SurfacedItem:
    """One retrieval item that was surfaced into LLM context for a chat turn."""

    item_id: str
    title: str = ""
    content_snippet: str = ""
    concept_ids: list[str] = field(default_factory=list)
    source: str = ""


# Token splitter: words of letters/digits/underscore. Used for the substring
# heuristic so we match on whole salient tokens, not arbitrary fragments.
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class CitedUseDetector:
    """Heuristic post-LLM cited-use detector."""

    def __init__(
        self,
        *,
        concept_overlap_min: int = 1,
        min_token_len: int = 4,
        max_salient_tokens: int = 40,
    ) -> None:
        self._concept_overlap_min = max(1, int(concept_overlap_min))
        self._min_token_len = max(1, int(min_token_len))
        self._max_salient_tokens = max(1, int(max_salient_tokens))

    # ── public API ────────────────────────────────────────────────────

    def detect(
        self,
        *,
        response_text: str,
        surfaced_items: Iterable[SurfacedItem],
        response_concept_ids: Optional[Iterable[str]] = None,
    ) -> list[str]:
        """Return the subset of `item_id`s that the response cited."""
        items = list(surfaced_items or [])
        if not items:
            return []

        resp = response_text or ""
        if not resp.strip():
            return []

        resp_tokens = self._tokenize_set(resp)
        resp_concepts = {str(c) for c in (response_concept_ids or []) if c}

        cited: list[str] = []
        for item in items:
            if not isinstance(item, SurfacedItem) or not item.item_id:
                continue
            if self._is_cited(item, resp_tokens, resp_concepts):
                cited.append(item.item_id)
        # Dedup, preserve order.
        seen: set[str] = set()
        out: list[str] = []
        for iid in cited:
            if iid not in seen:
                seen.add(iid)
                out.append(iid)
        return out

    # ── heuristics ────────────────────────────────────────────────────

    def _is_cited(
        self,
        item: SurfacedItem,
        resp_tokens: set[str],
        resp_concepts: set[str],
    ) -> bool:
        # Concept-overlap path.
        if resp_concepts and item.concept_ids:
            overlap = sum(
                1 for c in item.concept_ids if str(c) in resp_concepts
            )
            if overlap >= self._concept_overlap_min:
                return True
        # Substring (whole-token) path.
        salient = self._salient_tokens(item)
        if salient and salient & resp_tokens:
            return True
        return False

    def _salient_tokens(self, item: SurfacedItem) -> set[str]:
        """Salient tokens from the item's title + content snippet — the tokens whose presence in the response signals the
        item was used. Capped to bound work on long snippets.
        """
        text = f"{item.title} {item.content_snippet}"
        toks = [
            t.lower()
            for t in _TOKEN_RE.findall(text)
            if len(t) >= self._min_token_len
        ]
        if len(toks) > self._max_salient_tokens:
            toks = toks[: self._max_salient_tokens]
        return set(toks)

    def _tokenize_set(self, text: str) -> set[str]:
        return {
            t.lower()
            for t in _TOKEN_RE.findall(text)
            if len(t) >= self._min_token_len
        }


def knowledge_moment_signal(
    detector: "CitedUseDetector",
    surfaced_items: Iterable[SurfacedItem],
    response_text: str,
    *,
    response_concept_ids: Optional[Iterable[str]] = None,
) -> tuple[bool, bool, list[str]]:
    """Compute the per-turn knowledge-moment signal."""
    try:
        items = list(surfaced_items or [])
        if not items:
            return False, False, []
        cited = detector.detect(
            response_text=response_text,
            surfaced_items=items,
            response_concept_ids=response_concept_ids,
        )
        return True, bool(cited), list(cited)
    except Exception:
        return False, False, []
