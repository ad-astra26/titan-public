"""Merkle-root helpers for hypothesis-fork graduation + tombstone proofs."""
from __future__ import annotations

import hashlib
from typing import Iterable


def _h(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def merkle_root_hex(leaves: Iterable[str]) -> str:
    """Pairwise SHA-256 Merkle root over hex-encoded leaves."""
    leaf_bytes: list[bytes] = []
    for h in leaves:
        leaf_bytes.append(bytes.fromhex(h))
    if not leaf_bytes:
        return _h(b"").hex()

    # Single-leaf duplication so the root is always SHA-256(a||b), never the
    # bare leaf — keeps the verifier's tree-walk uniform.
    level: list[bytes] = leaf_bytes
    if len(level) == 1:
        return _h(level[0] + level[0]).hex()

    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            nxt.append(_h(level[i] + level[i + 1]))
        level = nxt
    return level[0].hex()


__all__ = ("merkle_root_hex",)
