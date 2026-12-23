"""Is this memory the one that was sealed? The one check, asked for every memory that is shown to the model."""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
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
_ONE_ALERT_PER_MEMORY_S = 365 * 86400.0


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


@dataclass(frozen=True)
class Proof:
    result: str
    reason: str = ""
    made_at: Optional[float] = None
    sealed_at: Optional[float] = None
    fork_id: Optional[int] = None
    block_height: Optional[int] = None
    text_covered_since: Optional[float] = None  # None on a proven memory: only the first 100 characters are covered

    def label(self, dated: Optional[float] = None) -> str:
        """The words that stand before this memory in what the model reads. `dated` is what its store says."""
        try:
            when = datetime.fromtimestamp(float(self.made_at or dated), tz=timezone.utc).strftime("%Y-%m-%d %H:%M, ")
        except (TypeError, ValueError, OSError, OverflowError):
            when = ""
        if self.result != PROVEN:
            return f"[{when}{'not sealed yet' if self.result == WAITING else 'not proven'}]"
        since = "" if self.sealed_at - self.made_at < 86400 else f" since {_day(self.sealed_at)}"
        whole = (" (only how it begins)" if self.text_covered_since is None else
                 "" if self.text_covered_since - self.sealed_at < 86400 else
                 f" (whole text since {_day(self.text_covered_since)})")
        return f"[{when}proven{since}{whole}, block #{self.block_height}]"


NOT_CHECKED = Proof(NO_RECORD, "not checked")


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
        return [self._one(rows[ref], text, blocks) if ref in rows else self._block_itself(ref) for ref, text in claims]

    def _block_itself(self, ref: str) -> Proof:
        """The older half of the recall index names whole blocks; their text is read from the block, so the block is the
        memory.
        """
        if len(ref) == 64 and not set(ref) - set("0123456789abcdef"):
            for row in self._ask("SELECT block_hash, fork_id, file_offset FROM block_index WHERE block_hash = ?",
                                 (bytes.fromhex(ref),)):
                block = self._block(bytes(row["block_hash"]), row["fork_id"], row["file_offset"])
                if block:
                    at = float(block.header.timestamp)
                    return Proof(PROVEN, "", at, at, int(block.header.fork_id), int(block.header.block_height), at)
        return Proof(NO_RECORD, "no sealed memory under this reference")

    def _one(self, rows: list, text: Optional[tuple], blocks: dict) -> Proof:
        """A node can have been sealed more than once; the proof is for the version that fits the text shown."""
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
            return Proof(PROVEN, "", float(row["ts"]), sealed_at, int(block.header.fork_id), int(block.header.block_height), covered)
        if places:
            return Proof(NO_RECORD, "the block it should be in does not hold it")
        if abs(time.time() - float(row["ts"])) < _SEALED_WITHIN_S:
            return Proof(WAITING, "not in a block yet", float(row["ts"]))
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

    def warm_up(self) -> None:
        """"""
        with self._lock:
            try:
                self._whole_text_of("")
            except Exception as e:  # noqa: BLE001 — the first check tries again
                logger.info("[MemoryProof] not warmed up: %s", e)

    def close(self) -> None:
        self._sidecar.close()
        if self._index is not None:
            self._index.close()
            self._index = None


def prove(proofs: Optional[MemoryProof], *partitions: Sequence[dict]) -> list[list]:
    """Every memory about to be shown, checked in one go. Each row brings its `claim`; it gets its `proof` in `meta`."""
    rows = [row for partition in partitions for row in partition]
    start = time.perf_counter()
    found = proofs.check([row["claim"] for row in rows]) if proofs is not None and rows else [NOT_CHECKED] * len(rows)
    for row, proof in zip(rows, found):
        row["meta"] = {**(row.get("meta") or {}), "proof": proof}
    if rows:
        count = {result: sum(p.result == result for p in found) for result in (PROVEN, WAITING, CHANGED, NO_RECORD)}
        logger.info("[MemoryProof] %d memories checked in %.0f ms: %s", len(rows), (time.perf_counter() - start) * 1000,
                    ", ".join(f"{n} {result}" for result, n in count.items() if n))
    changed = sorted({row["claim"][0] for row in rows if row["meta"]["proof"].result == CHANGED})
    for ref in changed:
        logger.error("[MemoryProof] %s is not what was sealed; it is not used", ref)
        from titan_hcl.utils.maker_alert import send_maker_alert
        send_maker_alert(f"A memory was changed after it was sealed: {ref} . It is not used and nothing was repaired.",
                         f"memory_proof.changed:{ref}", rate_limit_seconds=_ONE_ALERT_PER_MEMORY_S)
    return [[row for row in partition if row["meta"]["proof"].result != CHANGED] for partition in partitions]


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


__all__ = ["PROVEN", "WAITING", "CHANGED", "NO_RECORD", "NOT_CHECKED", "Proof", "MemoryProof", "prove",
           "check_stored_memories"]
