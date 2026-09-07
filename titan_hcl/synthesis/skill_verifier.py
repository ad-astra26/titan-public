"""SkillVerifier — first-invocation `compiled_from` re-verification."""
from __future__ import annotations

import logging
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)


class _ChainReaderLike(Protocol):
    """Minimal contract for the chain reader: resolve content_hash → block dict."""
    def read_tx_by_content_hash(self, h: str) -> Optional[dict]: ...


class SkillVerifier:
    """first-invocation chain-resolve + content-hash check."""

    def __init__(
        self,
        *,
        skill_store: Any,
        chain_reader: _ChainReaderLike,
        outer_memory_writer: Any,
        bus_emit: Optional[Any] = None,
    ):
        self._store = skill_store
        self._chain = chain_reader
        self._writer = outer_memory_writer
        self._bus_emit = bus_emit

    def verify_skill(self, skill_id: str) -> bool:
        """Return True on pass, False on reject."""
        if not skill_id:
            return False
        skill = self._store.read_skill(skill_id)
        if skill is None:
            logger.debug("[SkillVerifier] skill %s not found — refuse", skill_id)
            return False
        # Already verified — short-circuit. EEL B1: "pass" = a delegatable
        # positive cell exists (utility_score = best-positive-cell time_cost > 0);
        # a rejected skill has all cells negative → utility_score 0.0 → False.
        if skill.get("verified_at") is not None:
            return float(skill.get("utility_score") or 0.0) > 0.0
        compiled_from = skill.get("compiled_from") or []
        if not compiled_from:
            return self._reject(skill_id, reason="empty_compiled_from")

        # Walk every source tx_hash; any miss / hash mismatch → reject.
        for tx_hash in compiled_from:
            if not isinstance(tx_hash, str) or not tx_hash:
                return self._reject(skill_id, reason="malformed_tx_hash")
            try:
                block = self._chain.read_tx_by_content_hash(tx_hash)
            except Exception as e:
                logger.warning(
                    "[SkillVerifier] chain_reader raised for %s: %s — reject", tx_hash, e,
                )
                return self._reject(skill_id, reason=f"chain_reader_exception:{type(e).__name__}",
                                   compiled_from=compiled_from)
            if block is None:
                return self._reject(skill_id, reason=f"chain_resolve_miss:{tx_hash[:16]}",
                                   compiled_from=compiled_from)
            block_hash = block.get("content_hash") or block.get("tx_hash")
            if block_hash and block_hash != tx_hash:
                return self._reject(skill_id, reason=f"content_hash_mismatch:{tx_hash[:16]}",
                                   compiled_from=compiled_from)

        # All sources resolved + match — verify
        return self._accept(skill_id, compiled_from=compiled_from)

    def is_eligible(self, skill_id: str) -> bool:
        """Convenience: True iff the skill has been verified AND has a delegatable positive cell (EEL B1: utility_score =
        best-positive-cell time_cost > 0; a rejected skill flips all cells negative → utility_score 0.0 → False).
        """
        skill = self._store.read_skill(skill_id)
        if skill is None:
            return False
        if skill.get("verified_at") is None:
            return False
        return float(skill.get("utility_score") or 0.0) > 0.0

    # ── Internals ─────────────────────────────────────────────────────

    def _accept(self, skill_id: str, *, compiled_from: list) -> bool:
        self._store.mark_verified(skill_id)
        try:
            self._writer.write_skill_lifecycle_tx(
                skill_id=skill_id, event_kind="verified",
                compiled_from=list(compiled_from or []),
            )
        except Exception as e:
            logger.warning("[SkillVerifier] write_skill_lifecycle_tx (verified) failed: %s", e)
        self._emit("META_SKILL_VERIFIED", {
            "skill_id": skill_id,
            "compiled_from_count": len(compiled_from or []),
        })
        return True

    def _reject(self, skill_id: str, *, reason: str, compiled_from: Optional[list] = None) -> bool:
        self._store.mark_rejected(skill_id, reason=reason)
        try:
            self._writer.write_skill_lifecycle_tx(
                skill_id=skill_id, event_kind="rejected",
                reason=reason,
                compiled_from=list(compiled_from or []),
            )
        except Exception as e:
            logger.warning("[SkillVerifier] write_skill_lifecycle_tx (rejected) failed: %s", e)
        self._emit("META_SKILL_REJECTED", {
            "skill_id": skill_id,
            "reason": reason,
        })
        return False

    def _emit(self, event: str, payload: dict) -> None:
        if self._bus_emit is None:
            return
        try:
            self._bus_emit(event, payload)
        except Exception as e:
            logger.warning("[SkillVerifier] bus_emit %s failed: %s", event, e)
