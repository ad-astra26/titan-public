"""`MerkleProofStrategy` (default everywhere)."""
from __future__ import annotations

import hashlib
import logging
from typing import Iterable, Optional, Union

from titan_hcl.synthesis.merkle import merkle_root_hex
from titan_hcl.synthesis.plugs import Proof

logger = logging.getLogger(__name__)


MerkleInput = Union[bytes, Iterable[Union[bytes, str]]]


def _normalize_leaves(payload: MerkleInput) -> list[str]:
    """Convert assorted payload shapes into a list of hex-encoded leaves."""
    if isinstance(payload, (bytes, bytearray)):
        return [hashlib.sha256(bytes(payload)).hexdigest()]
    leaves: list[str] = []
    for leaf in payload:
        if isinstance(leaf, (bytes, bytearray)):
            leaves.append(hashlib.sha256(bytes(leaf)).hexdigest())
        elif isinstance(leaf, str):
            # If the caller passes pre-hashed hex, keep it; otherwise hash the string.
            stripped = leaf.strip()
            if len(stripped) == 64 and all(c in "0123456789abcdefABCDEF" for c in stripped):
                leaves.append(stripped.lower())
            else:
                leaves.append(hashlib.sha256(stripped.encode("utf-8")).hexdigest())
        else:
            raise TypeError(f"Unsupported leaf type {type(leaf).__name__}")
    return leaves


class MerkleProofStrategy:
    """ProofStrategyPlug — Merkle root commitments."""

    strategy: str = "merkle"

    def commit(self, payload: MerkleInput) -> Proof:
        """Compute the Merkle root over the payload."""
        leaves = _normalize_leaves(payload)
        root_hex = merkle_root_hex(leaves)
        return Proof(
            strategy="merkle",
            commitment=bytes.fromhex(root_hex),
            payload_ref=None,
            cost=0.0,
        )

    def verify(self, proof: Proof, payload: Optional[MerkleInput] = None) -> bool:
        """Re-walk the leaves and compare roots. Merkle verification REQUIRES the payload (or its leaves) — without it
        returns False (the proof is unverifiable by design).
        """
        if payload is None:
            return False
        if proof.strategy != "merkle":
            return False
        leaves = _normalize_leaves(payload)
        recomputed = merkle_root_hex(leaves)
        try:
            return proof.commitment == bytes.fromhex(recomputed)
        except ValueError:
            return False


__all__ = ("MerkleProofStrategy",)
