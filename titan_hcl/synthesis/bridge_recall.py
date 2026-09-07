"""BridgeRecall — watermark-gated cross-process read of activation_state."""
from __future__ import annotations

import logging
import os
import struct
import threading
from typing import Optional

import numpy as np

from titan_hcl.core.state_registry import (
    RegistrySpec,
    StateRegistryReader,
    resolve_shm_root,
)

logger = logging.getLogger(__name__)

# Default freshness tolerance: 300s = 5× the 60s recompute interval. If
# the worker hasn't recomputed in 5 cycles, treat the state as stale and
# degrade. Tunable per consumer.
DEFAULT_FRESHNESS_WINDOW_S = 300.0

# Mirror of titan_hcl/modules/synthesis_worker.py constants — kept inline
# to avoid importing the worker module (which pulls in DuckDB at import-
# time even in read-only consumer processes that never write).
_SYNTH_STATUS_SLOT_NAME = "synth_status"
_SYNTH_STATUS_PAYLOAD_BYTES = 24       # struct '<ddII'
_SYNTH_STATUS_SCHEMA_VERSION = 1


def _build_synth_status_spec() -> RegistrySpec:
    """Build the RegistrySpec mirroring SynthStatusWriter (must stay in sync)."""
    return RegistrySpec(
        name=_SYNTH_STATUS_SLOT_NAME,
        dtype=np.dtype(np.uint8),
        shape=(_SYNTH_STATUS_PAYLOAD_BYTES,),
        feature_flag="",
        schema_version=_SYNTH_STATUS_SCHEMA_VERSION,
        variable_size=True,
    )


class BridgeRecall:
    """Read-only consumer of synth_status.bin watermark + activation_state."""

    def __init__(
        self,
        titan_id: Optional[str] = None,
        db_path: Optional[str] = None,
        freshness_window_s: float = DEFAULT_FRESHNESS_WINDOW_S,
    ) -> None:
        from titan_hcl.core.state_registry import resolve_titan_id
        self._titan_id = resolve_titan_id(titan_id)
        if db_path is None:
            data_dir = os.environ.get("TITAN_DATA_DIR", "data")
            db_path = os.path.join(data_dir, "titan_memory.duckdb")
        self._db_path = db_path
        self._freshness_window_s = freshness_window_s

        # Watermark reader — built lazily (SHM slot may not exist yet at
        # consumer import time; synthesis_worker boots later).
        self._spec = _build_synth_status_spec()
        self._reader: Optional[StateRegistryReader] = None
        self._reader_lock = threading.Lock()

        # DuckDB read-only — also lazy; opening it before the writer has
        # created the file would create an empty DB and silently mask the
        # real one.
        self._duck_conn = None
        self._duck_lock = threading.Lock()
        self._duck_error_logged = False

    # ── watermark ───────────────────────────────────────────────────────

    def read_watermark(self) -> Optional[tuple[float, float, int, int]]:
        """Read the current synth_status.bin payload."""
        with self._reader_lock:
            if self._reader is None:
                shm_root = resolve_shm_root(self._titan_id)
                self._reader = StateRegistryReader(self._spec, shm_root)
            payload = self._reader.read_variable()
        if payload is None or len(payload) != _SYNTH_STATUS_PAYLOAD_BYTES:
            return None
        return struct.unpack("<ddII", payload)

    def is_fresh(self, now: float) -> bool:
        """True if the watermark is fresh enough for the consumer to trust activation_state reads. False → caller should
        degrade.
        """
        wm = self.read_watermark()
        if wm is None:
            return False
        last_consistent_event_ts, last_recompute_ts, _, _ = wm
        # Either signal counts as "the worker has done work recently."
        most_recent = max(last_consistent_event_ts, last_recompute_ts)
        if most_recent == 0.0:
            return False
        return (now - most_recent) <= self._freshness_window_s

    # ── activation lookup ──────────────────────────────────────────────

    def activation_lookup(self, item_ids: list[str]) -> dict[str, float]:
        """Read `base_level` for the requested item_ids via the JSON activation snapshot synthesis_worker exports each
        recompute pass.
        """
        if not item_ids:
            return {}

        import time as _time
        if not self.is_fresh(_time.time()):
            return {}

        # Snapshot path = sibling of self._db_path
        snapshot_path = os.path.join(
            os.path.dirname(self._db_path) or ".",
            "activation_snapshot.json")
        if not os.path.exists(snapshot_path):
            return {}

        with self._duck_lock:
            # Lazy-cache the snapshot — re-read only on mtime change.
            try:
                mtime = os.path.getmtime(snapshot_path)
                if not hasattr(self, "_snapshot_cache") \
                        or self._snapshot_mtime != mtime:
                    import json
                    with open(snapshot_path) as f:
                        self._snapshot_cache = json.load(f)
                    self._snapshot_mtime = mtime
            except Exception as exc:
                if not self._duck_error_logged:
                    logger.warning(
                        "[BridgeRecall] snapshot read failed (%s): %s "
                        "— degrading to cosine-only",
                        snapshot_path, exc)
                    self._duck_error_logged = True
                return {}
            snapshot = self._snapshot_cache or {}

        out: dict[str, float] = {}
        for item_id in item_ids:
            v = snapshot.get(item_id)
            if v is None:
                continue
            try:
                out[item_id] = float(v)
            except (TypeError, ValueError):
                continue
        return out


    def read_bundle(
        self, entity_class: str, entity_id: str, fork: str,
    ) -> list[dict]:
        """Read the materialized standing-contract bundle for `(entity_class, entity_id, fork)` via the cross-process
        snapshot file synthesis_worker exports each recompute pass.
        """
        snapshot_path = self._resolve_bundle_snapshot_path()
        if not os.path.exists(snapshot_path):
            return []

        import time as _time
        if not self.is_fresh(_time.time()):
            return []

        composite_key = f"{entity_class}|{entity_id}|{fork}"

        with self._duck_lock:
            # Lazy-cache the bundle snapshot — re-read only on mtime change.
            try:
                mtime = os.path.getmtime(snapshot_path)
                if not hasattr(self, "_bundle_snapshot_cache") \
                        or self._bundle_snapshot_mtime != mtime:
                    import json
                    with open(snapshot_path) as f:
                        self._bundle_snapshot_cache = json.load(f)
                    self._bundle_snapshot_mtime = mtime
            except Exception as exc:
                if not getattr(self, "_bundle_error_logged", False):
                    logger.warning(
                        "[BridgeRecall] bundle snapshot read failed (%s): "
                        "%s — degrading to empty",
                        snapshot_path, exc)
                    self._bundle_error_logged = True
                return []
            snapshot = self._bundle_snapshot_cache or {}

        bundles = snapshot.get("bundles", {}) if isinstance(snapshot, dict) else {}
        result = bundles.get(composite_key, [])
        if not isinstance(result, list):
            return []
        return [dict(r) for r in result if isinstance(r, dict)]

    def _resolve_bundle_snapshot_path(self) -> str:
        """Resolve `data/bundle_snapshot.json` (or shadow equivalent) — sibling of synthesis.duckdb, NOT of self._db_path
        (titan_memory.duckdb).
        """
        # Mirror synthesis_worker's path resolution:
        #   db_path = os.path.join(data_dir, "synthesis.duckdb")
        #   snapshot_path = os.path.join(data_dir, BUNDLE_SNAPSHOT_NAME)
        data_dir = os.environ.get("TITAN_DATA_DIR", "data")
        from titan_hcl.synthesis.standing_store import BUNDLE_SNAPSHOT_NAME
        return os.path.join(data_dir, BUNDLE_SNAPSHOT_NAME)

    def close(self) -> None:
        with self._reader_lock:
            if self._reader is not None:
                try:
                    self._reader.close()
                except Exception:
                    pass
                self._reader = None
        with self._duck_lock:
            if self._duck_conn is not None:
                try:
                    self._duck_conn.close()
                except Exception:
                    pass
                self._duck_conn = None


# ── process-singleton accessor ─────────────────────────────────────────

_bridge_recall_singleton: Optional[BridgeRecall] = None
_bridge_recall_lock = threading.Lock()


def get_bridge_recall(
    titan_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> BridgeRecall:
    """Process-local BridgeRecall singleton. Construct once per process (cheap — no I/O at construction; SHM + DuckDB
    attach lazily on first read).
    """
    global _bridge_recall_singleton
    with _bridge_recall_lock:
        if _bridge_recall_singleton is None:
            _bridge_recall_singleton = BridgeRecall(
                titan_id=titan_id, db_path=db_path)
    return _bridge_recall_singleton


__all__ = [
    "BridgeRecall", "get_bridge_recall",
    "DEFAULT_FRESHNESS_WINDOW_S",
]
