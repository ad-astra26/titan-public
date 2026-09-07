"""ZK Vault Merkle commit per backup event."""

from __future__ import annotations

import hashlib
import re
from typing import Optional

ZK_COMMIT_MEMO_VERSION = 2
# Solana memo program v1 caps at 566 bytes input; we stay well under
ZK_COMMIT_MEMO_MAX_BYTES = 200


def zero_merkle_root() -> str:
    """64 hex chars of zero — used as soul_merkle_root for non-soul events (Sunday-only soul tier). Distinct from a
    real all-zero hash because nothing legitimate sha256-hashes to zero in practice.
    """
    return "00" * 32


def compute_event_merkle_root(
    personality_merkle_root: str,
    timechain_merkle_root: str,
    soul_merkle_root: Optional[str] = None,
) -> str:
    """step 1."""
    soul = soul_merkle_root if soul_merkle_root is not None else zero_merkle_root()
    for label, h in (("personality", personality_merkle_root),
                     ("timechain", timechain_merkle_root),
                     ("soul", soul)):
        if not isinstance(h, str) or len(h) != 64:
            raise ValueError(
                f"{label}_merkle_root must be 64 hex chars (32 bytes), "
                f"got len={len(h) if isinstance(h, str) else type(h).__name__}"
            )
        try:
            bytes.fromhex(h)
        except ValueError as e:
            raise ValueError(
                f"{label}_merkle_root is not valid hex: {e}"
            ) from None

    combined = (
        bytes.fromhex(personality_merkle_root)
        + bytes.fromhex(timechain_merkle_root)
        + bytes.fromhex(soul)
    )
    assert len(combined) == 96, "canonical concat must be 96 bytes"
    return hashlib.sha256(combined).hexdigest()


def build_zk_memo(
    event_id: str,
    event_merkle_root: str,
    prev_event_merkle_root: Optional[str] = None,
) -> str:
    """step 2 — build the v=2 memo string."""
    if not isinstance(event_id, str) or not event_id:
        raise ValueError("event_id must be a non-empty string")
    if len(event_merkle_root) != 64:
        raise ValueError(
            f"event_merkle_root must be 64 hex chars, got len={len(event_merkle_root)}"
        )
    prev_fragment = (
        prev_event_merkle_root[:16] if prev_event_merkle_root else "genesis"
    )
    memo = (
        f"v={ZK_COMMIT_MEMO_VERSION};"
        f"event_id={event_id};"
        f"root={event_merkle_root[:32]};"
        f"prev={prev_fragment}"
    )
    if len(memo.encode("utf-8")) > ZK_COMMIT_MEMO_MAX_BYTES:
        raise ValueError(
            f"Memo length {len(memo.encode('utf-8'))} exceeds max "
            f"{ZK_COMMIT_MEMO_MAX_BYTES} — shorten event_id or hash fragments"
        )
    return memo


ZK_MEMO_V2_PATTERN = re.compile(
    r"^v=2;event_id=(?P<event_id>[^;]+);"
    r"root=(?P<root>[0-9a-f]{32});"
    r"prev=(?P<prev>[0-9a-f]{16}|genesis)$"
)


def parse_zk_memo(memo: str) -> Optional[dict]:
    """Inverse of build_zk_memo. Returns parsed dict or None if malformed."""
    m = ZK_MEMO_V2_PATTERN.match(memo)
    if not m:
        return None
    return {
        "event_id": m.group("event_id"),
        "root": m.group("root"),
        "prev": m.group("prev"),
    }
