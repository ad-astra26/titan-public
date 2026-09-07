"""Per-session turn-index counter — arch chat-TX `turn_index` field."""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from collections import OrderedDict
from typing import Optional

logger = logging.getLogger(__name__)


# Cap on tracked sessions in the in-process cache. The JSON file may
# carry more (older sessions get loaded lazily as they recur); the cache
# evicts least-recently-touched once the cap is hit.
MAX_TRACKED_SESSIONS = 5000

# A chat_id is a short opaque session id; anything longer is a misuse (e.g. a
# serialized object repr). Clamp on write so the backing file can't bloat.
MAX_CHAT_ID_LEN = 256

MAX_STATE_FILE_BYTES = 8 * 1024 * 1024  # 8 MB — ~40x healthy worst case

# Default state-file location. Caller (synthesis_worker boot or
# agno_hooks) may override via `set_state_path`.
_DEFAULT_STATE_PATH = os.path.join("data", "conversation_turn_index.json")


# ── Module-level singleton state (process-local) ─────────────────────

# OrderedDict for LRU semantics — move_to_end on each access.
_cache: "OrderedDict[str, int]" = OrderedDict()
_cache_lock = threading.Lock()
_state_path: str = _DEFAULT_STATE_PATH
_loaded: bool = False


def set_state_path(path: str) -> None:
    """Override the state-file path (test injection / titan-local paths)."""
    global _state_path, _loaded
    with _cache_lock:
        _state_path = path
        _loaded = False
        _cache.clear()


def _ensure_loaded() -> None:
    """Lazy-load the JSON state file into the in-process cache."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    if not os.path.exists(_state_path):
        return
    try:
        _sz = os.path.getsize(_state_path)
        if _sz > MAX_STATE_FILE_BYTES:
            logger.error(
                "[turn_index_store] state file %s is %d bytes (> %d cap) — "
                "refusing to json.load (would OOM the chat path); starting "
                "fresh. A bad oversized key bloated it historically; _persist "
                "will rewrite a clean capped file on next write.",
                _state_path, _sz, MAX_STATE_FILE_BYTES)
            return
        with open(_state_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            logger.warning(
                "[turn_index_store] state file %s not a dict — starting fresh",
                _state_path)
            return
        # Preserve insertion order (post-Python 3.7 dict). Cap at
        # MAX_TRACKED_SESSIONS by dropping oldest entries; the file may
        # have grown beyond the cap, so trim on load.
        for chat_id, last_idx in list(data.items())[-MAX_TRACKED_SESSIONS:]:
            try:
                _cache[str(chat_id)] = int(last_idx)
            except (TypeError, ValueError):
                continue
    except Exception as exc:
        logger.warning(
            "[turn_index_store] failed to load state file %s: %s — starting "
            "fresh", _state_path, exc)


def _persist(snapshot: dict) -> None:
    """Atomic tmp+rename write of a cache SNAPSHOT to the JSON state file."""
    parent = os.path.dirname(_state_path) or "."
    try:
        os.makedirs(parent, exist_ok=True)
    except Exception as exc:
        logger.warning(
            "[turn_index_store] mkdir(%s) failed: %s", parent, exc)
        return
    try:
        fd, tmp_path = tempfile.mkstemp(
            prefix=".turn_index.", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, separators=(",", ":"))
            os.replace(tmp_path, _state_path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
    except Exception as exc:
        logger.warning(
            "[turn_index_store] persist to %s failed: %s "
            "(in-process cache still correct; restart loses delta)",
            _state_path, exc)


def next_turn_index(chat_id: str) -> int:
    """Return the next turn_index for `chat_id` (0-based first turn)."""
    cid = str(chat_id or "")
    if not cid:
        return 0
    if len(cid) > MAX_CHAT_ID_LEN:
        logger.warning(
            "[turn_index_store] oversized chat_id (%d chars) — clamping to %d; "
            "caller should pass a plain session id, not an object repr",
            len(cid), MAX_CHAT_ID_LEN)
        cid = cid[:MAX_CHAT_ID_LEN]
    with _cache_lock:
        _ensure_loaded()
        if cid in _cache:
            prev = _cache[cid]
            new = prev + 1
        else:
            new = 0
            # Evict LRU if cache is full (drop oldest = first key).
            if len(_cache) >= MAX_TRACKED_SESSIONS:
                _cache.popitem(last=False)
        _cache[cid] = new
        _cache.move_to_end(cid)
        # snapshot under the lock, write OUTSIDE it so the fsync-class
        # disk write never stalls the chat hot path while holding the lock.
        snapshot = dict(_cache)
    _persist(snapshot)
    return new


def peek_turn_index(chat_id: str) -> Optional[int]:
    """Return the LAST issued turn_index for `chat_id` without incrementing."""
    cid = str(chat_id or "")
    if not cid:
        return None
    with _cache_lock:
        _ensure_loaded()
        return _cache.get(cid)


def clear_cache_for_test() -> None:
    """Reset module state — test fixtures only."""
    global _loaded
    with _cache_lock:
        _cache.clear()
        _loaded = False


__all__ = [
    "next_turn_index",
    "peek_turn_index",
    "set_state_path",
    "clear_cache_for_test",
    "MAX_TRACKED_SESSIONS",
]
