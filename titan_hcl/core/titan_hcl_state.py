"""titan_hcl/core/titan_hcl_state.py — orchestrator state slot."""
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

# 8 KB holds the fixed-shape counter dict + the canonical module roster
# (~44 (name, boot_priority, pid) triples ≈ 1.6 KB msgpack; 8 KB leaves headroom).
TITAN_HCL_STATE_PAYLOAD_BYTES: int = 8 * 1024
TITAN_HCL_STATE_SCHEMA_VERSION: int = 2
TITAN_HCL_STATE_PAYLOAD_VERSION: int = 3


@dataclass(frozen=True)
class TitanHclStateEntry:
    """Per — the orchestrator's published fleet-readiness snapshot."""
    fleet_ready: bool = False                  # all MANDATORY modules state=RUNNING
    fleet_optional_ready: bool = False         # all OPTIONAL_POST_BOOT modules state=RUNNING
    boot_phase: str = "booting_a"
    mandatory_total: int = 0
    mandatory_ready: int = 0
    post_boot_total: int = 0
    post_boot_ready: int = 0
    lazy_total: int = 0
    roster: tuple = ()
    boot_started_at: float = 0.0
    fleet_ready_at: float = 0.0
    fleet_optional_ready_at: float = 0.0
    schema_version: int = TITAN_HCL_STATE_PAYLOAD_VERSION
    written_at: float = field(default_factory=time.time)

    def as_wire_dict(self) -> dict[str, Any]:
        return {
            "fleet_ready": bool(self.fleet_ready),
            "fleet_optional_ready": bool(self.fleet_optional_ready),
            "boot_phase": str(self.boot_phase),
            "mandatory_total": int(self.mandatory_total),
            "mandatory_ready": int(self.mandatory_ready),
            "post_boot_total": int(self.post_boot_total),
            "post_boot_ready": int(self.post_boot_ready),
            "lazy_total": int(self.lazy_total),
            # v3: list-of-triples [name, prio, pid]. Old (v2) readers that hit
            # their list-of-pairs branch read (name, prio) and ignore pid → safe.
            "roster": [[str(n), str(p), int(pid)] for n, p, pid in self.roster],
            "boot_started_at": float(self.boot_started_at),
            "fleet_ready_at": float(self.fleet_ready_at),
            "fleet_optional_ready_at": float(self.fleet_optional_ready_at),
            "schema_version": int(self.schema_version),
            "written_at": float(self.written_at),
        }

    @classmethod
    def from_wire_dict(cls, d: dict[str, Any]) -> "TitanHclStateEntry":
        raw_roster = d.get("roster") or {}
        if isinstance(raw_roster, dict):  # v2 dict {name: prio} → pid=0
            roster = tuple((str(k), str(v), 0) for k, v in raw_roster.items())
        else:  # list encoding — v2 2-tuples (pid=0) or v3 3-tuples
            roster = tuple(
                (str(p[0]), str(p[1]), int(p[2]) if len(p) >= 3 else 0)
                for p in raw_roster if len(p) >= 2)
        return cls(
            fleet_ready=bool(d.get("fleet_ready", False)),
            fleet_optional_ready=bool(d.get("fleet_optional_ready", False)),
            boot_phase=str(d.get("boot_phase", "booting_a")),
            mandatory_total=int(d.get("mandatory_total", 0)),
            mandatory_ready=int(d.get("mandatory_ready", 0)),
            post_boot_total=int(d.get("post_boot_total", 0)),
            post_boot_ready=int(d.get("post_boot_ready", 0)),
            lazy_total=int(d.get("lazy_total", 0)),
            roster=roster,
            boot_started_at=float(d.get("boot_started_at", 0.0)),
            fleet_ready_at=float(d.get("fleet_ready_at", 0.0)),
            fleet_optional_ready_at=float(d.get("fleet_optional_ready_at", 0.0)),
            schema_version=int(d.get("schema_version", TITAN_HCL_STATE_PAYLOAD_VERSION)),
            written_at=float(d.get("written_at", time.time())),
        )


_TITAN_HCL_STATE_SLOT_NAME = "titan_hcl_state"


def make_titan_hcl_state_registry_spec() -> RegistrySpec:
    return RegistrySpec(
        name=_TITAN_HCL_STATE_SLOT_NAME,
        dtype=np.dtype(np.uint8),
        shape=(TITAN_HCL_STATE_PAYLOAD_BYTES,),
        feature_flag="",
        schema_version=TITAN_HCL_STATE_SCHEMA_VERSION,
        variable_size=True,
    )


class TitanHclStateWriter:
    """Orchestrator-side single-writer for `titan_hcl_state.bin`."""

    def __init__(self, *, titan_id: Optional[str] = None) -> None:
        shm_root: Path = ensure_shm_root(titan_id)
        self._spec = make_titan_hcl_state_registry_spec()
        self._writer = StateRegistryWriter(self._spec, shm_root)
        self._entry: TitanHclStateEntry = TitanHclStateEntry(
            boot_started_at=time.time())
        self._lock = threading.Lock()
        self._publish()

    @property
    def entry(self) -> TitanHclStateEntry:
        return self._entry

    def update(
        self,
        *,
        fleet_ready: Optional[bool] = None,
        fleet_optional_ready: Optional[bool] = None,
        boot_phase: Optional[str] = None,
        mandatory_total: Optional[int] = None,
        mandatory_ready: Optional[int] = None,
        post_boot_total: Optional[int] = None,
        post_boot_ready: Optional[int] = None,
        lazy_total: Optional[int] = None,
        roster: Optional[tuple] = None,
    ) -> TitanHclStateEntry:
        """Mutate the in-memory entry then publish to SHM."""
        with self._lock:
            now = time.time()
            new = TitanHclStateEntry(
                fleet_ready=(self._entry.fleet_ready if fleet_ready is None
                             else bool(fleet_ready)),
                fleet_optional_ready=(self._entry.fleet_optional_ready
                                      if fleet_optional_ready is None
                                      else bool(fleet_optional_ready)),
                boot_phase=(self._entry.boot_phase if boot_phase is None
                            else str(boot_phase)),
                mandatory_total=(self._entry.mandatory_total
                                 if mandatory_total is None
                                 else int(mandatory_total)),
                mandatory_ready=(self._entry.mandatory_ready
                                 if mandatory_ready is None
                                 else int(mandatory_ready)),
                post_boot_total=(self._entry.post_boot_total
                                 if post_boot_total is None
                                 else int(post_boot_total)),
                post_boot_ready=(self._entry.post_boot_ready
                                 if post_boot_ready is None
                                 else int(post_boot_ready)),
                lazy_total=(self._entry.lazy_total if lazy_total is None
                            else int(lazy_total)),
                # Normalize to (name, prio, pid) triples; tolerate 2-tuples
                # from callers that don't yet supply pid (→ pid=0).
                roster=(self._entry.roster if roster is None
                        else tuple(
                            (str(t[0]), str(t[1]), int(t[2]) if len(t) >= 3 else 0)
                            for t in roster)),
                boot_started_at=self._entry.boot_started_at,
                fleet_ready_at=(now if (fleet_ready and not self._entry.fleet_ready)
                                else self._entry.fleet_ready_at),
                fleet_optional_ready_at=(
                    now if (fleet_optional_ready
                            and not self._entry.fleet_optional_ready)
                    else self._entry.fleet_optional_ready_at),
            )
            self._entry = new
            self._publish()
            return new

    def _publish(self) -> int:
        payload = msgpack.packb(self._entry.as_wire_dict(), use_bin_type=True)
        return self._writer.write_variable(payload)

    def close(self) -> None:
        try:
            self._writer.close()
        except Exception:
            pass


class TitanHclStateReader:
    """Read-only view of `titan_hcl_state.bin`. Used by kernel-rs + guardian_hcl + observatory + api."""

    def __init__(self, *, titan_id: Optional[str] = None) -> None:
        shm_root: Path = resolve_shm_root(titan_id)
        self._spec = make_titan_hcl_state_registry_spec()
        self._reader = StateRegistryReader(self._spec, shm_root)

    def read(self) -> Optional[TitanHclStateEntry]:
        raw: Optional[bytes] = self._reader.read_variable()
        if raw is None or len(raw) == 0:
            return None
        try:
            d = msgpack.unpackb(raw, raw=False)
        except Exception:
            return None
        if not isinstance(d, dict):
            return None
        try:
            return TitanHclStateEntry.from_wire_dict(d)
        except Exception:
            return None

    def close(self) -> None:
        try:
            self._reader.close()
        except Exception:
            pass
