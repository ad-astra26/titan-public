"""IntegrityKit — the ONE integrity helper shared by build and restore."""
from __future__ import annotations

import logging
from typing import Optional

from . import diff_encoders
from .backup_zk_commit import compute_event_merkle_root

logger = logging.getLogger("titan.backup.integrity_kit")


class IntegrityKit:
    """Stateless integrity helpers (no `self` god-state). Async-friendly: every method is pure CPU/IO over file paths
    or hex strings — the caller decides whether to off-load to a thread.
    """

    @staticmethod
    def sha256_file(path: str) -> str:
        """Streamed sha256 of a file's bytes (hex). Single source of truth = the encoders' `file_merkle_root` (so a
        tarball's IntegrityKit hash and its encoder-side per-file hash can never drift).
        """
        return diff_encoders.file_merkle_root(path)

    @staticmethod
    def verify_tarball(path: str, expected_sha256: str) -> bool:
        """True iff the on-disk tarball's sha256 == the expected arc (over the PLAINTEXT tarball — Mode-B verifies AFTER
        decrypt). The content-layer tamper check of restore-time verification.
        """
        actual = IntegrityKit.sha256_file(path)
        if actual != expected_sha256:
            logger.warning("[integrity_kit] tarball sha mismatch for %s: "
                           "expected %s got %s", path, expected_sha256, actual)
            return False
        return True

    @staticmethod
    def event_merkle(personality_merkle_root: str, timechain_merkle_root: str,
                     soul_merkle_root: Optional[str] = None) -> str:
        """step 1 — wraps `compute_event_merkle_root` verbatim (ONE event Merkle root per event; formula UNCHANGED)."""
        return compute_event_merkle_root(
            personality_merkle_root, timechain_merkle_root, soul_merkle_root)

    @staticmethod
    def verify_chain_link(event_prev_id: Optional[str],
                          expected_prev_id: Optional[str]) -> bool:
        """MANIFEST-plane chain linkage: an event's recorded `prev_event_id` must equal the actual predecessor's id; a
        baseline's prev is None. A break = an orphaned / unrestorable chain.
        """
        if event_prev_id != expected_prev_id:
            logger.warning("[integrity_kit] chain-link break: prev=%r expected=%r",
                           event_prev_id, expected_prev_id)
            return False
        return True
