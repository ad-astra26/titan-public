"""titan_hcl/core/disk_health_state.py — the disk-health SHM state slot."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import msgpack
import numpy as np

from .state_registry import (
    RegistrySpec,
    StateRegistryReader,
    StateRegistryWriter,
    ensure_shm_root,
    resolve_shm_root,
)

#: 2 KB is ample: the payload is a fixed-shape flat dict of scalars + two short paths.
DISK_HEALTH_STATE_PAYLOAD_BYTES: int = 2 * 1024
#: CONTAINER byte-layout version (state_registry slot header). 1 = first shipped shape.
DISK_HEALTH_STATE_SCHEMA_VERSION: int = 1
#: PAYLOAD logical-schema version, advertised inside the msgpack and read tolerantly.
DISK_HEALTH_STATE_PAYLOAD_VERSION: int = 1

_DISK_HEALTH_STATE_SLOT_NAME = "disk_health_state"


@dataclass(frozen=True)
class DiskHealthStateEntry:
    """The disk's published state. `state` mirrors `DiskState`: ``healthy | warning | critical | emergency``."""
    state: str = "healthy"
    free_bytes: int = 0
    total_bytes: int = 0
    path: str = ""
    reserve_armed: bool = False
    reserve_bytes: int = 0
    reserve_path: str = ""
    #: Wall-clock of the last STATE CHANGE (not the last poll) — so a reader can tell
    #: "critical for 2 seconds" from "critical for two hours" without keeping history.
    last_transition_at: float = 0.0
    #: Wall-clock of the last write. A reader MUST treat a stale `written_at` as
    #: unknown rather than as the last known state: a frozen publisher and a healthy
    #: disk look identical otherwise, which is the failure this whole slot exists to end.
    written_at: float = field(default_factory=time.time)
    schema_version: int = DISK_HEALTH_STATE_PAYLOAD_VERSION

    def as_wire_dict(self) -> dict[str, Any]:
        return {
            "state": str(self.state),
            "free_bytes": int(self.free_bytes),
            "total_bytes": int(self.total_bytes),
            "path": str(self.path),
            "reserve_armed": bool(self.reserve_armed),
            "reserve_bytes": int(self.reserve_bytes),
            "reserve_path": str(self.reserve_path),
            "last_transition_at": float(self.last_transition_at),
            "written_at": float(self.written_at),
            "schema_version": int(self.schema_version),
        }

    @classmethod
    def from_wire_dict(cls, d: dict[str, Any]) -> "DiskHealthStateEntry":
        return cls(
            state=str(d.get("state", "healthy")),
            free_bytes=int(d.get("free_bytes", 0)),
            total_bytes=int(d.get("total_bytes", 0)),
            path=str(d.get("path", "")),
            reserve_armed=bool(d.get("reserve_armed", False)),
            reserve_bytes=int(d.get("reserve_bytes", 0)),
            reserve_path=str(d.get("reserve_path", "")),
            last_transition_at=float(d.get("last_transition_at", 0.0)),
            written_at=float(d.get("written_at", 0.0)),
            schema_version=int(d.get("schema_version",
                                     DISK_HEALTH_STATE_PAYLOAD_VERSION)),
        )


def make_disk_health_state_registry_spec() -> RegistrySpec:
    return RegistrySpec(
        name=_DISK_HEALTH_STATE_SLOT_NAME,
        dtype=np.dtype(np.uint8),
        shape=(DISK_HEALTH_STATE_PAYLOAD_BYTES,),
        feature_flag="",
        schema_version=DISK_HEALTH_STATE_SCHEMA_VERSION,
        variable_size=True,
    )


class DiskHealthStateWriter:
    """Single-writer for `disk_health_state.bin`, owned by the titan_hcl process."""

    def __init__(self, *, titan_id: Optional[str] = None) -> None:
        shm_root: Path = ensure_shm_root(titan_id)
        self._spec = make_disk_health_state_registry_spec()
        self._writer = StateRegistryWriter(self._spec, shm_root)
        self._entry = DiskHealthStateEntry()
        # One writer PROCESS; this serialises its threads — the monitor's poll
        # thread and any reserve arm/release on another. Mirrors TitanHclStateWriter.
        self._lock = threading.Lock()
        self._publish()

    @property
    def entry(self) -> DiskHealthStateEntry:
        return self._entry

    def update(self, *, state: Optional[str] = None,
               free_bytes: Optional[int] = None,
               total_bytes: Optional[int] = None,
               path: Optional[str] = None,
               reserve_armed: Optional[bool] = None,
               reserve_bytes: Optional[int] = None,
               reserve_path: Optional[str] = None) -> DiskHealthStateEntry:
        """Mutate the in-memory entry then publish. Only supplied fields change."""
        with self._lock:
            now = time.time()
            prev = self._entry
            changed = state is not None and str(state) != prev.state
            self._entry = DiskHealthStateEntry(
                state=prev.state if state is None else str(state),
                free_bytes=prev.free_bytes if free_bytes is None else int(free_bytes),
                total_bytes=prev.total_bytes if total_bytes is None else int(total_bytes),
                path=prev.path if path is None else str(path),
                reserve_armed=(prev.reserve_armed if reserve_armed is None
                               else bool(reserve_armed)),
                reserve_bytes=(prev.reserve_bytes if reserve_bytes is None
                               else int(reserve_bytes)),
                reserve_path=(prev.reserve_path if reserve_path is None
                              else str(reserve_path)),
                last_transition_at=now if changed else prev.last_transition_at,
                written_at=now,
            )
            self._publish()
            return self._entry

    def _publish(self) -> int:
        payload = msgpack.packb(self._entry.as_wire_dict(), use_bin_type=True)
        return self._writer.write_variable(payload)

    def close(self) -> None:
        try:
            self._writer.close()
        except Exception:  # noqa: BLE001 — teardown must never raise
            pass


class DiskHealthStateReader:
    """Read-only view of `disk_health_state.bin` — the api's path to disk state."""

    def __init__(self, *, titan_id: Optional[str] = None) -> None:
        shm_root: Path = resolve_shm_root(titan_id)
        self._spec = make_disk_health_state_registry_spec()
        self._reader = StateRegistryReader(self._spec, shm_root)

    def read(self) -> Optional[DiskHealthStateEntry]:
        raw: Optional[bytes] = self._reader.read_variable()
        if raw is None or len(raw) == 0:
            return None
        try:
            d = msgpack.unpackb(raw, raw=False)
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(d, dict):
            return None
        try:
            return DiskHealthStateEntry.from_wire_dict(d)
        except Exception:  # noqa: BLE001
            return None

    def close(self) -> None:
        try:
            self._reader.close()
        except Exception:  # noqa: BLE001
            pass
