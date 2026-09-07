"""Pydantic schemas for bus message payloads — bus contract enforcement."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict


class _BusEvent(BaseModel):
    """Base class for all bus event schemas. Permissive on extra fields during the migration window (set forbid once
    all producers migrated).
    """

    model_config = ConfigDict(extra="ignore")


# ── Memory worker events ────────────────────────────────────


class MemoryStatus(_BusEvent):
    """MEMORY_STATUS_UPDATED — counts + readiness flags. Light by design."""

    persistent_count: int = 0
    mempool_size: int = 0
    cognee_ready: bool = False
    memory_backend_ready: bool = False
    updated_at: float = 0.0


class MemoryTopEvent(_BusEvent):
    """MEMORY_TOP_UPDATED — notification only."""

    updated_at: float
    count: int
    last_id: Optional[str] = None  # cache-bust hint for stale-detection


class MemoryMempoolEvent(_BusEvent):
    """MEMORY_MEMPOOL_UPDATED — notification only."""

    updated_at: float
    count: int


class MemoryTopologyEvent(_BusEvent):
    """MEMORY_TOPOLOGY_UPDATED — light cluster summary."""

    updated_at: float
    total_classified: int
    cluster_counts: dict[str, int] = {}


class MemoryKnowledgeGraphEvent(_BusEvent):
    """MEMORY_KNOWLEDGE_GRAPH_UPDATED — node/edge summary."""

    updated_at: float
    node_count: int = 0
    edge_count: int = 0
    entity_types: dict[str, int] = {}


# ── Registry — single source of truth ──────────────────────────────────


EVENT_SCHEMAS: dict[str, type[_BusEvent]] = {
    "MEMORY_STATUS_UPDATED": MemoryStatus,
    "MEMORY_TOP_UPDATED": MemoryTopEvent,
    "MEMORY_MEMPOOL_UPDATED": MemoryMempoolEvent,
    "MEMORY_TOPOLOGY_UPDATED": MemoryTopologyEvent,
    "MEMORY_KNOWLEDGE_GRAPH_UPDATED": MemoryKnowledgeGraphEvent,
}
"""Map msg_type → Pydantic schema class. Looked up by bus boundary validators on both send and receive paths."""
