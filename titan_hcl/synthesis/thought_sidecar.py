"""ThoughtSidecar — lock-free ``tx_hash → promoted-thought content`` store."""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

SIDECAR_NAME = "thought_sidecar.db"

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS thought_content ("
    " tx_hash TEXT PRIMARY KEY,"
    " node_id INTEGER,"
    " user_prompt TEXT,"
    " agent_response TEXT,"
    " memory_type TEXT,"
    " fork TEXT,"
    " felt TEXT,"          # felt-at-lived-time JSON; filled in C
    " ts DOUBLE,"
    " hash_version INTEGER NOT NULL DEFAULT 1)"  # what its hash covers: promotion_anchor._text_hashes
)


def _sidecar_path(data_dir: str) -> str:
    return os.path.join(data_dir, SIDECAR_NAME)


class ThoughtSidecar:
    """Writer side — owned by memory_worker. sqlite-WAL, internally serialized."""

    def __init__(self, data_dir: str):
        self._path = _sidecar_path(data_dir)
        os.makedirs(os.path.dirname(self._path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self._path, check_same_thread=False, timeout=5.0)
        # WAL → concurrent cross-process readers alongside this single writer.
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(_SCHEMA)
        # CREATE TABLE IF NOT EXISTS does not alter an existing table: the columns added later.
        present = {row[1] for row in self._conn.execute("PRAGMA table_info(thought_content)")}
        for column, kind in (("felt", "TEXT"), ("hash_version", "INTEGER NOT NULL DEFAULT 1")):
            if column not in present:
                self._conn.execute(f"ALTER TABLE thought_content ADD COLUMN {column} {kind}")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_tc_node ON thought_content(node_id)")
        self._conn.commit()

    def put(self, *, tx_hash: str, node_id, user_prompt: str,
            agent_response: str, memory_type: str, fork: str,
            hash_version: int, ts: Optional[float] = None, felt: Optional[str] = None) -> None:
        """Upsert one promoted thought's content keyed by its per-TX hash. felt = the felt-at-lived-time JSON
        (neuromod_context) the thought carried; None for thoughts with no felt snapshot. Idempotent (INSERT OR
        REPLACE) — re-promotion / re-run is safe. Never raises (a sidecar write must not break promotion).
        """
        if not tx_hash:
            return
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT OR REPLACE INTO thought_content "
                    "(tx_hash, node_id, user_prompt, agent_response, "
                    "memory_type, fork, felt, ts, hash_version) VALUES (?,?,?,?,?,?,?,?,?)",
                    (tx_hash, node_id, user_prompt, agent_response,
                     memory_type, fork, felt,
                     ts if ts is not None else time.time(), hash_version),
                )
                self._conn.commit()
            except Exception as e:
                logger.warning("[ThoughtSidecar] put failed for %s: %s",
                               str(tx_hash)[:12], e)

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


class ThoughtSidecarReader:
    """Read-only, lock-free reader for any consumer process (recall deref)."""

    def __init__(self, data_dir: str, timeout_s: float = 2.0):
        self._path = _sidecar_path(data_dir)
        self._timeout_s = timeout_s
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = threading.Lock()

    def _ensure(self) -> Optional[sqlite3.Connection]:
        if self._conn is not None:
            return self._conn
        if not os.path.exists(self._path):
            return None
        try:
            conn = sqlite3.connect(
                self._path, check_same_thread=False, timeout=self._timeout_s)
            conn.execute("PRAGMA query_only=1")
            conn.row_factory = sqlite3.Row
            self._conn = conn
        except Exception as e:
            logger.debug("[ThoughtSidecarReader] open failed: %s", e)
            return None
        return self._conn

    @staticmethod
    def _as_dict(row) -> dict:
        """A file its writer has not opened since version 2 came has no version column: those rows are version 1."""
        return {"hash_version": 1, **dict(row)}

    def get(self, tx_hash: str) -> Optional[dict]:
        """Return ``{tx_hash, node_id, user_prompt, agent_response, memory_type, fork, felt, ts, hash_version}`` for
        ``tx_hash`` or ``None``. Soft-fail.
        """
        if not tx_hash:
            return None
        with self._lock:
            conn = self._ensure()
            if conn is None:
                return None
            try:
                row = conn.execute(
                    "SELECT * FROM thought_content "
                    "WHERE tx_hash = ? LIMIT 1", (tx_hash,)).fetchone()
                return self._as_dict(row) if row is not None else None
            except Exception as e:
                logger.debug("[ThoughtSidecarReader] get %s failed: %s",
                             str(tx_hash)[:12], e)
                return None

    def find(self, *, tx_hashes=(), node_ids=()) -> list:
        """The rows with one of these hashes or node ids. Raises when the store cannot be read: for a proof, "I could not
        look" must not turn into an answer of its own.
        """
        tx_hashes, node_ids = list(tx_hashes), list(node_ids)
        with self._lock:
            conn = self._ensure()
            if conn is None:
                raise FileNotFoundError(f"{SIDECAR_NAME} cannot be opened")
            rows = conn.execute(
                f"SELECT * FROM thought_content WHERE tx_hash IN ({','.join('?' * len(tx_hashes))}) "
                f"OR node_id IN ({','.join('?' * len(node_ids))})", tx_hashes + node_ids).fetchall()
            return [self._as_dict(r) for r in rows]

    def keys(self) -> list:
        """Every stored memory's hash. Soft-fail → ``[]``."""
        with self._lock:
            conn = self._ensure()
            if conn is None:
                return []
            try:
                return [r[0] for r in conn.execute("SELECT tx_hash FROM thought_content")]
            except Exception as e:
                logger.warning("[ThoughtSidecarReader] keys failed: %s", e)
                return []

    def iter_all(self, *, limit: int = 5000) -> list:
        """Return up to limit sidecar rows (newest-first) as dicts — for the indexer (embed real thoughts into the spine,
        keyed by tx_hash). Materializes the result (not a live cursor) so the reader lock isn't held across the
        caller's iteration. Soft-fail → ``[]``.
        """
        with self._lock:
            conn = self._ensure()
            if conn is None:
                return []
            try:
                rows = conn.execute(
                    "SELECT * FROM thought_content "
                    "ORDER BY ts DESC LIMIT ?", (int(limit),)).fetchall()
                return [self._as_dict(r) for r in rows]
            except Exception as e:
                logger.debug("[ThoughtSidecarReader] iter_all failed: %s", e)
                return []

    def iter_since(self, *, since_ts: float, limit: int = 5000) -> list:
        """Return up to ``limit`` sidecar rows with ``ts > since_ts`` (newest-first) as dicts — the Phase-D consolidation
        mine source (real promoted thoughts within the consolidation window). Materializes the result (reader lock not
        held across the caller's iteration). Soft-fail → ``[]``.
        """
        with self._lock:
            conn = self._ensure()
            if conn is None:
                return []
            try:
                rows = conn.execute(
                    "SELECT * FROM thought_content "
                    "WHERE ts > ? ORDER BY ts DESC LIMIT ?",
                    (float(since_ts), int(limit))).fetchall()
                return [self._as_dict(r) for r in rows]
            except Exception as e:
                logger.debug("[ThoughtSidecarReader] iter_since failed: %s", e)
                return []

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None


__all__ = ["ThoughtSidecar", "ThoughtSidecarReader", "SIDECAR_NAME"]
