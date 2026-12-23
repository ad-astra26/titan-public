"""Is this memory the one that was sealed? The one check, asked for every memory that is shown to the model."""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from titan_hcl.logic.timechain import sha256, walk_chain_file
from titan_hcl.logic.timechain_v2 import canonical_content_hash, resolve_batch_summaries
from titan_hcl.logic.tx_locator import TEXT_SEAL_SOURCE
from titan_hcl.synthesis.chain_reader import chain_file_for
from titan_hcl.synthesis.merkle import merkle_root_hex
from titan_hcl.synthesis.promotion_anchor import HASH_VERSION, stored_thought
from titan_hcl.synthesis.thought_sidecar import ThoughtSidecarReader

logger = logging.getLogger(__name__)

PROVEN, WAITING, CHANGED, NO_RECORD = "proven", "waiting", "changed", "no record"

_SEALED_WITHIN_S = 3600.0
_LOCKED_DATABASE_S = 0.2
_BLOCKS_KEPT = 256


@dataclass(frozen=True)
class Proof:
    result: str
    reason: str = ""
    sealed_at: Optional[float] = None
    fork_id: Optional[int] = None
    block_height: Optional[int] = None
    text_covered_since: Optional[float] = None  # None on a proven memory: only the first 100 characters are covered


@dataclass(frozen=True)
class _Block:
    header: object
    content: dict
    sealed: dict  # the 16 characters kept of each transaction's hash → its summary


class MemoryProof:
    def __init__(self, data_dir: str):
        self._data_dir = Path(data_dir)
        self._sidecar = ThoughtSidecarReader(str(data_dir), timeout_s=_LOCKED_DATABASE_S)
        self._index: Optional[sqlite3.Connection] = None
        self._blocks: OrderedDict[bytes, _Block] = OrderedDict()
        self._whole_texts: dict[str, tuple] = {}  # tx hash → (hash of the whole text, sealed at)
        self._text_seals_read: set = set()
        self._lock = threading.Lock()

    def check(self, claims: Sequence[tuple]) -> list[Proof]:
        """One proof per claim, in order. A claim is `(reference, text)`: a transaction hash or `memory_nodes:<id>`, and
        the `(user_prompt, agent_response)` about to be shown, or None for the stored text.
        """
        with self._lock:
            try:
                return self._check(claims)
            except Exception as e:  # noqa: BLE001 — fails closed: what cannot be checked is not proven
                logger.warning("[MemoryProof] %d memories could not be checked: %s", len(claims), e)
                return [Proof(NO_RECORD, f"could not be checked: {e}")] * len(claims)

    def _check(self, claims: Sequence[tuple]) -> list[Proof]:
        nodes = {ref: int(ref.split(":", 1)[1]) for ref, _ in claims
                 if ref.startswith("memory_nodes:") and ref.split(":", 1)[1].lstrip("-").isdigit()}
        rows: dict = {}
        for row in self._sidecar.find(tx_hashes=[ref for ref, _ in claims if ref not in nodes], node_ids=nodes.values()):
            rows.setdefault(row["tx_hash"], []).append(row)
            rows.setdefault(f"memory_nodes:{row['node_id']}", []).append(row)
        blocks = self._where({row["tx_hash"][:16] for found in rows.values() for row in found})
        return [self._one(rows.get(ref, []), text, blocks) for ref, text in claims]

    def _one(self, rows: list, text: Optional[tuple], blocks: dict) -> Proof:
        """A node can have been sealed more than once; the proof is for the version that fits the text shown."""
        if not rows:
            return Proof(NO_RECORD, "no sealed memory under this reference")
        for row in rows:
            shown = row if text is None else {**row, "user_prompt": text[0] or "", "agent_response": text[1] or ""}
            payload, tx_hash = stored_thought(shown)
            if tx_hash == row["tx_hash"]:
                return self._sealed(shown, payload, blocks.get(tx_hash[:16], []))
        return Proof(CHANGED, "its text does not give the hash it was sealed with")

    def _sealed(self, row: dict, payload: dict, places: list) -> Proof:
        tx_hash, content_hash = row["tx_hash"], canonical_content_hash(payload["content"]).hex()
        for place in places:
            block = self._block(bytes(place["block_hash"]), place["fork_id"], place["file_offset"])
            summary = block and block.sealed.get(tx_hash[:16])
            if not summary or summary.get("content", content_hash) != content_hash:
                continue
            sealed_at = covered = float(block.header.timestamp)
            if row["hash_version"] < HASH_VERSION:
                whole, covered = self._whole_text_of(tx_hash)
                if whole and whole != stored_thought({**row, "hash_version": HASH_VERSION})[1]:
                    return Proof(CHANGED, "its text is not the one under the sealed text root")
            return Proof(PROVEN, "", sealed_at, int(block.header.fork_id), int(block.header.block_height), covered)
        if places:
            return Proof(NO_RECORD, "the block it should be in does not hold it")
        if abs(time.time() - float(row["ts"])) < _SEALED_WITHIN_S:
            return Proof(WAITING, "not in a block yet")
        return Proof(NO_RECORD, "in no block")

    # ── the chain ────────────────────────────────────────────────────

    def _ask(self, sql: str, args: Sequence = ()) -> list:
        if self._index is None:
            path = self._data_dir / "timechain" / "index.db"
            if not path.exists():
                raise FileNotFoundError("the chain has no index")
            self._index = sqlite3.connect(str(path), check_same_thread=False, timeout=_LOCKED_DATABASE_S)
            self._index.execute("PRAGMA query_only=1")
            self._index.row_factory = sqlite3.Row
        return self._index.execute(sql, list(args)).fetchall()

    def _where(self, keys: set) -> dict:
        """The index says where to look; the block decides."""
        found: dict = {}
        if keys:
            for row in self._ask("SELECT l.tx_hash16, l.block_hash, b.fork_id, b.file_offset FROM tx_locator l "
                                 "JOIN block_index b ON b.block_hash = l.block_hash "
                                 f"WHERE l.tx_hash16 IN ({','.join('?' * len(keys))}) ORDER BY b.timestamp", keys):
                found.setdefault(row["tx_hash16"], []).append(row)
        return found

    def _block(self, block_hash: bytes, fork_id: int, offset: int) -> Optional[_Block]:
        """The block with this hash, when the chain file really holds it, whole and unaltered."""
        if block_hash in self._blocks:
            self._blocks.move_to_end(block_hash)
            return self._blocks[block_hash]
        path = chain_file_for(self._data_dir, fork_id)
        piece = next(walk_chain_file(path, offset), None) if path.exists() else None
        if piece is None or piece.kind != "block" or not piece.payload_ok or sha256(piece.header_bytes) != block_hash:
            logger.warning("[MemoryProof] chain %d has no whole block %s at byte %d", fork_id, block_hash.hex()[:16], offset)
            return None
        content = piece.to_block().payload.content
        content = content if isinstance(content, dict) else {}
        block = _Block(piece.header, content, {s["hash"]: s for s in resolve_batch_summaries(content)})
        self._blocks[block_hash] = block
        if len(self._blocks) > _BLOCKS_KEPT:
            self._blocks.popitem(last=False)
        return block

    def _whole_text_of(self, tx_hash: str) -> tuple:
        """For a memory whose own hash covers only its start: the hash of its whole text and since when it is sealed."""
        if tx_hash not in self._whole_texts:
            for seal in self._ask("SELECT block_hash, fork_id, file_offset FROM block_index WHERE source = ?",
                                  (TEXT_SEAL_SOURCE,)):
                block_hash = bytes(seal["block_hash"])
                if block_hash in self._text_seals_read:
                    continue
                self._text_seals_read.add(block_hash)
                block = self._block(block_hash, seal["fork_id"], seal["file_offset"])
                lines = self._ask("SELECT tx_hash, text_hash FROM memory_text_seal WHERE block_hash = ?", (block_hash,))
                if block is None or merkle_root_hex(sorted(r["text_hash"] for r in lines)) != block.content.get("text_root"):
                    logger.error("[MemoryProof] the lines under the sealed text root do not give that root; "
                                 "old memories count as covered only at their start")
                    continue
                self._whole_texts.update({r["tx_hash"]: (r["text_hash"], float(block.header.timestamp)) for r in lines})
        return self._whole_texts.get(tx_hash, (None, None))

    def close(self) -> None:
        self._sidecar.close()
        if self._index is not None:
            self._index.close()
            self._index = None


def check_stored_memories(data_dir: str, limit: int) -> dict:
    """The newest `limit` stored memories against their blocks: counts, and which ones are not proven (never their
    text).
    """
    reader = ThoughtSidecarReader(data_dir)
    keys = [row["tx_hash"] for row in reader.iter_all(limit=limit)]
    reader.close()
    proofs = MemoryProof(data_dir)
    try:
        found = [(key, proof) for at in range(0, len(keys), 500)
                 for key, proof in zip(keys[at:at + 500], proofs.check([(k, None) for k in keys[at:at + 500]]))]
    finally:
        proofs.close()
    return {"checked": len(found),
            **{result: sum(p.result == result for _, p in found) for result in (PROVEN, WAITING, CHANGED, NO_RECORD)},
            "whole_text_covered": sum(p.text_covered_since is not None for _, p in found),
            "not_proven": [{"tx": key[:16], "result": p.result, "reason": p.reason}
                           for key, p in found if p.result != PROVEN][:100]}


__all__ = ["PROVEN", "WAITING", "CHANGED", "NO_RECORD", "Proof", "MemoryProof", "check_stored_memories"]
