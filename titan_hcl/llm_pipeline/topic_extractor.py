"""Topic-tag extractor — arch / topic-driven sidechain feed."""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)


MIN_TOPIC_CHARS = 4

# Hard cap on tags per TX — keeps the tag list lean even if the user
# turn mentions many known topics. arch tag list is unbounded
# the spec, but standing-bundle key churn benefits from a cap.
MAX_TAGS_PER_TURN = 10

# Topic-cache TTL — re-read knowledge_concepts every N seconds.
_RELOAD_TTL_S = 300.0

# Default knowledge_concepts DB path — overridable for tests.
_DEFAULT_DB_PATH = os.path.join("data", "inner_memory.db")


# ── Module-level cache (process-local) ───────────────────────────────

_cache_lock = threading.Lock()
_topic_cache: list[str] = []        # sorted by len desc, then alpha
_cache_loaded_at: float = 0.0
_db_path: str = _DEFAULT_DB_PATH


def set_db_path(path: str) -> None:
    """Override the knowledge_concepts DB path (test injection)."""
    global _db_path, _cache_loaded_at
    with _cache_lock:
        _db_path = path
        _cache_loaded_at = 0.0
        _topic_cache.clear()


def _load_topics() -> list[str]:
    """Read `knowledge_concepts.topic` column, filtered + sorted."""
    if not os.path.exists(_db_path):
        return []
    try:
        # read-only open (uri=true) — extractor must never lock the
        # writer (knowledge_worker). sqlite handles concurrent reads
        # cleanly under WAL.
        conn = sqlite3.connect(  # noqa: async-block — TTL-gated topic-cache refresh (rare); short cached sqlite read
            f"file:{_db_path}?mode=ro", uri=True, timeout=2.0)
        try:
            cur = conn.execute("SELECT topic FROM knowledge_concepts")
            raw = [r[0] for r in cur.fetchall() if r and r[0]]
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning(
            "[topic_extractor] knowledge_concepts read failed: %s", exc)
        return []
    # Filter + dedupe (case-folded) + sort by length desc / alpha asc.
    seen_lower: set[str] = set()
    filtered: list[str] = []
    for t in raw:
        if not isinstance(t, str):
            continue
        s = t.strip()
        if len(s) < MIN_TOPIC_CHARS:
            continue
        lower = s.casefold()
        if lower in seen_lower:
            continue
        seen_lower.add(lower)
        filtered.append(s)
    filtered.sort(key=lambda s: (-len(s), s.casefold()))
    return filtered


def _ensure_cache() -> list[str]:
    """Lazy-load + TTL-refresh the topic cache. Returns the current list."""
    global _cache_loaded_at, _topic_cache
    now = time.time()
    with _cache_lock:
        if (now - _cache_loaded_at) > _RELOAD_TTL_S or not _topic_cache:
            _topic_cache = _load_topics()
            _cache_loaded_at = now
        return list(_topic_cache)


def extract_topic_tags(
    user_prompt: Optional[str],
    agent_response: Optional[str],
    *,
    extra: Optional[list[str]] = None,
) -> list[str]:
    """Extract `topic:<topic>` tags for arch chat-TX tag list."""
    haystack_parts: list[str] = []
    if user_prompt:
        haystack_parts.append(str(user_prompt))
    if agent_response:
        haystack_parts.append(str(agent_response))
    if not haystack_parts:
        return [] if not extra else _normalize_extra(extra)
    haystack = " ".join(haystack_parts).casefold()

    matched: list[str] = []
    try:
        for topic in _ensure_cache():
            if topic.casefold() in haystack:
                matched.append(f"topic:{topic}")
                if len(matched) >= MAX_TAGS_PER_TURN:
                    break
    except Exception as exc:
        logger.warning(
            "[topic_extractor] match phase raised %s — returning empty", exc)
        matched = []

    # Merge caller extras (deduped, preserving cap).
    if extra:
        seen = set(matched)
        for e in _normalize_extra(extra):
            if e not in seen:
                matched.append(e)
                seen.add(e)
                if len(matched) >= MAX_TAGS_PER_TURN:
                    break
    return matched


def _normalize_extra(extra: list[str]) -> list[str]:
    """Coerce caller-supplied extras into the canonical `topic:<X>` shape."""
    out: list[str] = []
    for e in extra:
        if not e:
            continue
        s = str(e).strip()
        if not s:
            continue
        out.append(s if s.startswith("topic:") else f"topic:{s}")
    return out


def clear_cache_for_test() -> None:
    """Reset module cache — test fixtures only."""
    global _cache_loaded_at
    with _cache_lock:
        _topic_cache.clear()
        _cache_loaded_at = 0.0


__all__ = [
    "extract_topic_tags",
    "set_db_path",
    "clear_cache_for_test",
    "MIN_TOPIC_CHARS",
    "MAX_TAGS_PER_TURN",
]
