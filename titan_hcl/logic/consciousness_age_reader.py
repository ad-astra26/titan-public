"""consciousness_age_reader — sub-µs SHM reader for the emergent epoch counter."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import msgpack

from titan_hcl.core.state_registry import (
    StateRegistryReader,
    ensure_shm_root,
    resolve_titan_id,
)
from titan_hcl.logic.consciousness_age_state_specs import (
    CONSCIOUSNESS_AGE_SLOT,
    CONSCIOUSNESS_AGE_SPEC,
)

logger = logging.getLogger(__name__)


class ConsciousnessAgeReader:
    """Sub-µs SHM-direct reader for ``consciousness_age.bin::age_epochs``."""

    def __init__(self, titan_id: Optional[str] = None,
                 shm_root: Optional[Path] = None) -> None:
        self._titan_id = titan_id or resolve_titan_id()
        self._shm_root: Path = shm_root or ensure_shm_root(self._titan_id)
        self._r_state = StateRegistryReader(
            CONSCIOUSNESS_AGE_SPEC, self._shm_root)
        self._fallback_count = 0
        logger.debug(
            "[ConsciousnessAgeReader] initialized — titan_id=%s shm_root=%s "
            "slot=%s", self._titan_id, self._shm_root, CONSCIOUSNESS_AGE_SLOT)

    def get_age_epochs(self) -> int:
        """Lifetime emergent epoch count (int). 0 on cold-boot / read failure (the grandfather signal — never raises)."""
        try:
            raw = self._r_state.read_variable()
        except Exception as e:  # noqa: BLE001 — cold-boot / slot-absent tolerant
            self._fallback_count += 1
            if self._fallback_count == 1:
                logger.info(
                    "[ConsciousnessAgeReader] FIRST FALLBACK: read raised %s — "
                    "returning 0 (grandfather) until producer first publish",
                    type(e).__name__)
            return 0
        if raw is None:
            self._fallback_count += 1
            return 0
        try:
            decoded = msgpack.unpackb(raw, raw=False)
        except Exception as e:  # noqa: BLE001
            self._fallback_count += 1
            logger.warning("[ConsciousnessAgeReader] msgpack decode raised: %s", e)
            return 0
        if not isinstance(decoded, dict):
            return 0
        try:
            return int(decoded.get("age_epochs", 0) or 0)
        except (TypeError, ValueError):
            return 0

    def get_age_snapshot(self) -> tuple[int, float]:
        """`(age_epochs, ts)` from a single SHM read — the live anchor pair the Titan-time translator measures the per-
        Titan epoch↔wall-clock rate from (BRAIN: the rate drifts/differs per Titan and is NEVER hardcoded). `ts` is
        the publisher's wall-clock at last publish (NOT a boot anchor). Returns `(0, 0.0)` on cold-boot / read failure
        (the grandfather signal — never raises).
        """
        try:
            raw = self._r_state.read_variable()
        except Exception:  # noqa: BLE001 — cold-boot / slot-absent tolerant
            self._fallback_count += 1
            return 0, 0.0
        if raw is None:
            self._fallback_count += 1
            return 0, 0.0
        try:
            decoded = msgpack.unpackb(raw, raw=False)
        except Exception as e:  # noqa: BLE001
            self._fallback_count += 1
            logger.warning("[ConsciousnessAgeReader] msgpack decode raised: %s", e)
            return 0, 0.0
        if not isinstance(decoded, dict):
            return 0, 0.0
        try:
            return int(decoded.get("age_epochs", 0) or 0), float(decoded.get("ts", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0, 0.0


__all__ = ("ConsciousnessAgeReader",)
