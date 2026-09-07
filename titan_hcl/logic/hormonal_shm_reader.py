"""HormonalShmReader — sub-ms reader for cognitive_worker's NNS-hosted HormonalSystem state."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from titan_hcl.core.state_registry import (
    NNS_HORMONAL_STATE,
    StateRegistryReader,
    ensure_shm_root,
    resolve_titan_id,
)

logger = logging.getLogger(__name__)

HORMONE_NAMES: tuple[str, ...] = (
    "REFLEX", "FOCUS", "INTUITION", "IMPULSE", "METABOLISM",      # 5 inner
    "CREATIVITY", "CURIOSITY", "EMPATHY", "REFLECTION",
    "INSPIRATION", "VIGILANCE",                                    # 6 outer
)

# Field axis indexes (within the (11, 4) ndarray) — same as
# hormonal_worker.FIELD_*.
_FIELD_LEVEL = 0
_FIELD_THRESHOLD = 1
_FIELD_REFRACTORY = 2
_FIELD_PEAK_LEVEL = 3


class HormonalShmReader:
    """Sub-ms SHM-direct reader for hormonal_state.bin (11×4 float32 LE)."""

    def __init__(self, titan_id: Optional[str] = None,
                 shm_root: Optional[Path] = None) -> None:
        self._titan_id = titan_id or resolve_titan_id()
        self._shm_root: Path = shm_root or ensure_shm_root(self._titan_id)
        self._reader = StateRegistryReader(NNS_HORMONAL_STATE, self._shm_root)
        self._fallback_count = 0
        logger.debug(
            "[HormonalShmReader] initialized — titan_id=%s shm_root=%s",
            self._titan_id, self._shm_root)

    def _read_array(self) -> Optional[np.ndarray]:
        try:
            arr = self._reader.read()
        except Exception as e:
            self._fallback_count += 1
            if self._fallback_count == 1:
                logger.info(
                    "[HormonalShmReader] FIRST FALLBACK: read raised %s — "
                    "using cold defaults until hormonal_worker first publish",
                    type(e).__name__)
            return None
        if arr is None:
            self._fallback_count += 1
            return None
        if arr.shape != (len(HORMONE_NAMES), 4):
            self._fallback_count += 1
            logger.warning(
                "[HormonalShmReader] shape mismatch: expected (%d, 4), got %s",
                len(HORMONE_NAMES), arr.shape)
            return None
        return arr

    # ── Public surface ────────────────────────────────────────────────

    def get_hormone_levels(self) -> dict[str, float]:
        """Return `{hormone_name: level}` (the dict shape evaluator expects). Empty dict if slot absent / unreadable /
        mis-shaped.
        """
        arr = self._read_array()
        if arr is None:
            return {}
        return {
            name: float(arr[i, _FIELD_LEVEL])
            for i, name in enumerate(HORMONE_NAMES)
        }

    def get_hormone_state(self) -> dict[str, dict[str, float]]:
        """Return full per-hormone state dict `{hormone_name: {level, threshold, refractory, peak_level}}`. Empty dict on
        read failure. Mirrors `hormonal_worker.decode_hormonal_state(arr)`.
        """
        arr = self._read_array()
        if arr is None:
            return {}
        return {
            name: {
                "level": float(arr[i, _FIELD_LEVEL]),
                "threshold": float(arr[i, _FIELD_THRESHOLD]),
                "refractory": float(arr[i, _FIELD_REFRACTORY]),
                "peak_level": float(arr[i, _FIELD_PEAK_LEVEL]),
            }
            for i, name in enumerate(HORMONE_NAMES)
        }
