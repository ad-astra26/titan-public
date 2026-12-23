"""Context assembler — the single place that merges a chat turn's recall sources into ONE source-tagged, content-
hash-deduplicated surfaced-item list ( P4; realises).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from titan_hcl.synthesis.cited_use import SurfacedItem
from titan_hcl.synthesis.memory_proof import NOT_CHECKED, PROVEN

__all__ = [
    "AssembledItem",
    "assemble",
    "render_grounded_block",
    "vcb_rows",
    "SOURCE_PRIORITY",
    "content_hash",
]

SOURCE_PRIORITY = ("recall", "vcb", "memory")

_WS_RE = re.compile(r"\s+")
_HASH_ID_LEN = 16          # stable id suffix for partitions with no native id
_SNIPPET_CAP = 512         # SurfacedItem content cap (matches PreHook stash)


@dataclass(frozen=True)
class AssembledItem:
    """One de-duplicated, source-tagged surfaced item."""

    item_id: str
    source: str
    content: str
    content_hash: str
    title: str = ""
    weight: float = 0.0
    concept_ids: tuple[str, ...] = ()
    meta: Mapping[str, Any] = field(default_factory=dict)

    def to_surfaced(self) -> SurfacedItem:
        """Project to the ``SurfacedItem`` the cited-use / sovereignty path eats."""
        return SurfacedItem(
            item_id=self.item_id,
            title=self.title,
            content_snippet=self.content[:_SNIPPET_CAP],
            concept_ids=list(self.concept_ids),
            source=self.source,
        )

    def to_stash_dict(self) -> dict[str, Any]:
        """Project to the dict shape the agno PreHook stashes in ``plugin._last_surfaced_items`` (read back via
        ``s.get(...)`` in the PostHook).
        """
        return {
            "item_id": self.item_id,
            "title": self.title,
            "content_snippet": self.content[:_SNIPPET_CAP],
            "concept_ids": list(self.concept_ids),
            "source": self.source,
        }


def content_hash(text: str) -> str:
    """Normalised (case-folded, whitespace-collapsed, stripped) SHA-256 of the content — the dedup key. Same fact
    rendered with different spacing/case hashes identically.
    """
    norm = _WS_RE.sub(" ", (text or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _row_content(row: Mapping[str, Any]) -> str:
    """Extract the dedup/display content from a partition row. Accepts the common keys across the three native shapes
    the caller adapts: ``content`` (assembler-native / VCB-adapted) or ``content_snippet`` (the recall stash
    dict).
    """
    return str(row.get("content") or row.get("content_snippet") or "").strip()


def assemble(
    *,
    vcb: Optional[Sequence[Mapping[str, Any]]] = None,
    memory: Optional[Sequence[Mapping[str, Any]]] = None,
    recall: Optional[Sequence[Mapping[str, Any]]] = None,
    max_items: int = 40,
) -> list[AssembledItem]:
    """Merge the three substrate partitions into one deduped, source-tagged list."""
    by_source = {"vcb": vcb, "memory": memory, "recall": recall}
    seen: dict[str, AssembledItem] = {}
    order: list[str] = []

    for source in SOURCE_PRIORITY:
        rows = by_source.get(source) or []
        for row in rows:
            if len(order) >= max_items:
                return [seen[h] for h in order]
            if not isinstance(row, Mapping):
                continue
            content = _row_content(row)
            if not content:
                continue
            h = content_hash(content)
            if h in seen:
                continue  # a higher-priority partition already took this content
            item_id = str(row.get("item_id") or "").strip() or f"{source}:{h[:_HASH_ID_LEN]}"
            try:
                weight = float(row.get("weight", 0.0) or 0.0)
            except (TypeError, ValueError):
                weight = 0.0
            concept_ids = tuple(str(c) for c in (row.get("concept_ids") or ()) if c)
            _meta = row.get("meta")
            item = AssembledItem(
                item_id=item_id,
                source=source,
                content=content,
                content_hash=h,
                title=str(row.get("title") or content[:120]),
                weight=weight,
                concept_ids=concept_ids,
                meta=dict(_meta) if isinstance(_meta, Mapping) else {},
            )
            seen[h] = item
            order.append(h)

    return [seen[h] for h in order]


# ─────────────────────────────────────────────────────────────────────────
# Render — the assembler DRIVES the one grounded prompt (P4 / handoff).
# ─────────────────────────────────────────────────────────────────────────

def vcb_rows(records: Sequence[Any]) -> list[dict]:
    """The records of the context builder as rows for `memory_proof.prove` and `assemble`. The item id
    ``vcb:<db_ref>`` is the one the cited-use attribution knows.
    """
    rows = []
    for record in records or ():
        content = getattr(record, "content", "") or ""
        if not content.strip():
            continue
        ref = getattr(record, "db_ref", "") or getattr(record, "source", "") or ""
        rows.append({"item_id": f"vcb:{ref}" if ref else "", "content": content, "title": ref,
                     "weight": float(getattr(record, "confidence", 0.0) or 0.0), "claim": (ref, None),
                     "meta": {"timestamp": getattr(record, "timestamp", 0.0) or 0.0}})
    return rows


def _label(item: "AssembledItem") -> str:
    return ((item.meta or {}).get("proof") or NOT_CHECKED).label((item.meta or {}).get("timestamp"))


def _vcb_store(item: "AssembledItem") -> str:
    """The store key a vcb item came from (for source-grouped display). The title carries VCB's ``db_ref``
    (``"knowledge_concepts:solana"`` → ``knowledge_concepts``).
    """
    ref = (item.title or "").strip()
    if ":" in ref:
        return ref.split(":", 1)[0]
    return ref or "inner state"


def render_grounded_block(
    items: Sequence["AssembledItem"], *, max_tokens: int = 2000
) -> str:
    """Render the deduped, source-tagged ``AssembledItem``s into ONE grounded markdown block for LLM injection."""
    if not items:
        return ""

    lines: list[str] = ["### Memory Recall"]
    token_est = 0.0
    _truncated = False

    def _emit(item: "AssembledItem", line: str) -> bool:
        """Append a line under the rolling token budget. Returns False once the budget is hit (caller stops). The label
        is not counted: it must not push a memory out.
        """
        nonlocal token_est, _truncated
        token_est += len(line.split()) * 1.3
        if token_est > max_tokens:
            lines.append("- *(truncated — token budget reached)*")
            _truncated = True
            return False
        lines.append(f"- {_label(item)} {line}")
        return True

    # ── vcb — grouped by store, chain-stamped ──────────────────────────────
    vcb_items = [it for it in items if it.source == "vcb"]
    by_store: dict[str, list["AssembledItem"]] = {}
    for it in vcb_items:
        by_store.setdefault(_vcb_store(it), []).append(it)
    for store, recs in by_store.items():
        if _truncated:
            break
        lines.append(f"**{store}:**")
        for it in recs:
            if not _emit(it, it.content):
                break
        lines.append("")

    # ── recall — Titan's own verified experience ───────────────────────────
    recall_items = [it for it in items if it.source == "recall"]
    if recall_items and not _truncated:
        lines.append("**Your own experience:**")
        for it in recall_items:
            if not _emit(it, f"[{it.weight:.2f}] {it.content[:300]}"):
                break
        lines.append("")

    # ── memory — consolidated legacy recall ────────────────────────────────
    memory_items = [it for it in items if it.source == "memory"]
    if memory_items and not _truncated:
        lines.append("**Recalled memory:**")
        for it in memory_items:
            if not _emit(it, it.content[:300]):
                break
        lines.append("")

    if any(getattr((it.meta or {}).get("proof"), "result", "") == PROVEN for it in items):
        lines.append("⚠ proven: your TimeChain recorded it then, and it is unaltered since; that does not make it true. "
                     "not proven: no block holds it.")
    lines.append("Only reference what is provided here. If asked about "
                 "something not in your memories, say honestly that you "
                 "don't recall.")
    return "\n".join(lines) + "\n\n"
