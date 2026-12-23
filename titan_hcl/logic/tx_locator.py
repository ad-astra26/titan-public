"""Which block holds a memory: the way from a stored key to its sealed block, and the seal over the old texts."""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Callable, Optional

from titan_hcl.logic.timechain import FORK_MAIN, BlockPayload, sha256, walk_chain_file

logger = logging.getLogger("TimeChain")

TEXT_SEAL_SOURCE = "memory_text_seal"
_BLOCKS_BETWEEN_HEARTBEATS = 2000

_SCHEMA = """
    CREATE TABLE IF NOT EXISTS tx_locator (
        tx_hash16    TEXT NOT NULL,   -- the 16 characters a block keeps of a transaction's hash
        content_hash TEXT,            -- whole; NULL for what was sealed before 2026-12-23
        ref          TEXT,
        block_hash   BLOB NOT NULL,   -- block_index knows its chain, height, time and place in the file
        PRIMARY KEY (tx_hash16, block_hash)
    ) WITHOUT ROWID;
    CREATE INDEX IF NOT EXISTS idx_tl_content ON tx_locator(content_hash) WHERE content_hash IS NOT NULL;
    CREATE TABLE IF NOT EXISTS tx_locator_progress (fork_id INTEGER PRIMARY KEY, file_offset INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS memory_text_seal (
        tx_hash    TEXT PRIMARY KEY,  -- a memory whose own hash covers only the start of its text
        text_hash  TEXT NOT NULL,     -- the hash over its whole text, one leaf of the sealed root
        block_hash BLOB NOT NULL
    ) WITHOUT ROWID;
"""


class TxLocator:
    """The writer's side, owned by the TimeChain worker."""

    def __init__(self, timechain):
        self._tc = timechain
        self._sidecar_dir = str(Path(timechain._data_dir).parent)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
        conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._tc._index_db_path))
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    def record(self, block_hash: bytes, summaries: list) -> None:
        """A block was just sealed: its transactions with a reference can be found from now on."""
        rows = [(s["hash"], s.get("content"), s["ref"], block_hash) for s in summaries if s.get("ref")]
        if rows:
            self._write(rows)

    def _write(self, rows: list, progress: Optional[tuple] = None) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.executemany("INSERT OR REPLACE INTO tx_locator (tx_hash16, content_hash, ref, block_hash) "
                                 "VALUES (?,?,?,?)", rows)
                if progress:
                    conn.execute("INSERT OR REPLACE INTO tx_locator_progress (fork_id, file_offset) VALUES (?,?)",
                                 progress)
        finally:
            conn.close()

    def catch_up(self, heartbeat: Callable[[], None]) -> dict:
        """Read what the chain files hold beyond the last point read; the first time that is everything."""
        from titan_hcl.logic.timechain_v2 import resolve_batch_summaries
        from titan_hcl.synthesis.thought_sidecar import ThoughtSidecarReader
        reader = ThoughtSidecarReader(self._sidecar_dir)
        memories = {tx[:16] for tx in reader.keys()}
        reader.close()
        conn = self._connect()
        try:
            read_to = dict(conn.execute("SELECT fork_id, file_offset FROM tx_locator_progress"))
        finally:
            conn.close()
        blocks = found = 0
        for fork_id in sorted(self._tc._fork_tips):
            path = self._tc._get_chain_file_path(fork_id)
            if not path.exists():
                continue
            start = read_to.get(fork_id, 0)
            if start > path.stat().st_size:
                start = 0  # someone repaired this chain by hand
            rows, end = [], start
            for piece in walk_chain_file(path, start):
                if piece.kind != "block":
                    continue
                blocks += 1
                end = piece.end
                try:
                    content = piece.to_block().payload.content
                    summaries = resolve_batch_summaries(content) if isinstance(content, dict) else []
                except Exception as e:  # noqa: BLE001 — one unreadable block hides no other
                    logger.warning("[TxLocator] fork %d byte %d is not readable: %s", fork_id, piece.offset, e)
                    continue
                block_hash = sha256(piece.header_bytes)
                rows += [(s["hash"], s.get("content"), s.get("ref"), block_hash) for s in summaries or []
                         if s.get("ref") or s["hash"] in memories]
                if blocks % _BLOCKS_BETWEEN_HEARTBEATS == 0:
                    self._write(rows, (fork_id, end))
                    found, rows = found + len(rows), []
                    heartbeat()
            if end != read_to.get(fork_id, 0):
                self._write(rows, (fork_id, end))
                found += len(rows)
        conn = self._connect()
        try:
            located = {r[0] for r in conn.execute("SELECT DISTINCT tx_hash16 FROM tx_locator")}
        finally:
            conn.close()
        result = {"blocks_read": blocks, "found": found, "memories": len(memories),
                  "waiting": len(memories - located)}
        logger.info("[TxLocator] %d blocks read, %d memories known, %d of them in no block yet",
                    blocks, result["memories"], result["waiting"])
        return result

    def seal_old_texts(self) -> Optional[object]:
        """One block that covers the WHOLE text of the memories whose own hash covers only its start."""
        from titan_hcl.synthesis.merkle import merkle_root_hex
        from titan_hcl.synthesis.promotion_anchor import HASH_VERSION, stored_thought_hash
        from titan_hcl.synthesis.thought_sidecar import ThoughtSidecarReader
        reader = ThoughtSidecarReader(self._sidecar_dir)
        try:
            old = [r for r in reader.iter_all(limit=-1) if r["hash_version"] < HASH_VERSION]
        finally:
            reader.close()
        conn = self._connect()
        try:
            covered = {r[0] for r in conn.execute("SELECT tx_hash FROM memory_text_seal")}
            sealed_before = [bytes(r[0]) for r in conn.execute(
                "SELECT block_hash FROM block_index WHERE source = ?", (TEXT_SEAL_SOURCE,))]
        finally:
            conn.close()
        if sealed_before and not covered:
            logger.error("[TxLocator] the lines under the sealed text root are gone; nothing is sealed again, "
                         "because a memory changed since would then count as covered")
            return None
        fresh = [r for r in old if r["tx_hash"] not in covered]
        changed = [r["tx_hash"] for r in fresh if stored_thought_hash(r) != r["tx_hash"]]
        if changed:
            logger.error("[TxLocator] %d stored memories do not match their own hash and are not covered: %s",
                         len(changed), ", ".join(t[:16] for t in changed[:5]))
        lines = sorted((stored_thought_hash({**r, "hash_version": HASH_VERSION}), r["tx_hash"])
                       for r in fresh if r["tx_hash"] not in set(changed))
        if not lines:
            return None
        root = merkle_root_hex(text_hash for text_hash, _ in lines)
        block = self._tc.commit_block(
            fork_id=FORK_MAIN, epoch_id=0, pot_nonce=1, chi_spent=0.0, neuromod_state={},
            payload=BlockPayload(
                thought_type="main", source=TEXT_SEAL_SOURCE, significance=1.0, confidence=1.0,
                tags=[TEXT_SEAL_SOURCE],
                content={"event": "MEMORY_TEXTS_SEALED", "count": len(lines), "text_root": root,
                         "hash_version": HASH_VERSION, "leaves": "sorted hashes of the whole memories",
                         "covers": "unaltered since this block, not since each memory was made"}))
        if block is None:
            return None
        conn = self._connect()
        try:
            with conn:
                conn.executemany("INSERT INTO memory_text_seal (tx_hash, text_hash, block_hash) VALUES (?,?,?)",
                                 [(tx, text, block.block_hash) for text, tx in lines])
        finally:
            conn.close()
        logger.info("[TxLocator] whole texts of %d memories sealed in main block #%d, root %s",
                    len(lines), block.header.block_height, root)
        return block
