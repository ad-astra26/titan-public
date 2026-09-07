"""Microkernel — Shadow Core Swap protocol module."""
from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import msgpack


# ── Constants ───────────────────────────────────────────────────────

#: Schema version for RuntimeSnapshot. Bumping requires a fall-through
#: in verify_compatible() — old snapshots are refused, orchestrator does
# clean-restart instead. Version 1 = initial.
SNAPSHOT_SCHEMA_VERSION = 1

#: Default location for runtime snapshot files (overridable per-call).
#: Lives on /tmp because we want it gone after reboot — it's a transient
#: handoff between the hibernating kernel and the shadow boot.
DEFAULT_SNAPSHOT_DIR = Path("/tmp/titan/shadow")
DEFAULT_SNAPSHOT_NAME = "runtime.msgpack"

READINESS_GRACE_SECONDS = 120.0
READINESS_POLL_INTERVAL = 1.0
READINESS_REPORT_TIMEOUT = 5.0  # per-poll wait for worker reports
READINESS_PENDING_NOTIFY_INTERVAL = 5.0  # how often we re-publish PENDING during wait

HIBERNATE_ACK_TIMEOUT_BY_LAYER: dict[str, float] = {
    "L0": 5.0,
    "L1": 5.0,
    "L2": 8.0,
    "L3": 10.0,
}

SHADOW_BOOT_TIMEOUT = 120.0

#: Dream cycle special soft-blocker handling — wait this long for natural
#: completion before gentle wake (sets fatigue → wake threshold).
DREAM_MAX_WAIT_SECONDS = 180.0

#: Ping-pong port pair for shadow boot (Q6 confirmed). Orchestrator picks
#: whichever is currently free (i.e. the one not listed in active_api_port).
PING_PONG_PORTS = (7777, 7779)


# ── Blocker dataclasses ─────────────────────────────────────────────

@dataclass(frozen=True)
class HardBlocker:
    """A cognitive activity that MUST complete before hibernate can fire."""
    name: str
    eta_seconds: float
    since: float

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "eta_seconds": float(self.eta_seconds), "since": float(self.since)}


@dataclass(frozen=True)
class SoftBlocker:
    """A cognitive activity that CAN be paused at a natural boundary."""
    name: str
    eta_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "eta_seconds": float(self.eta_seconds), "metadata": dict(self.metadata)}


# ── Readiness report ────────────────────────────────────────────────

@dataclass
class ReadinessReport:
    """Worker's response to UPGRADE_READINESS_QUERY."""
    src: str
    ready: bool
    hard: list[HardBlocker] = field(default_factory=list)
    soft: list[SoftBlocker] = field(default_factory=list)
    module_health: str = "ok"

    def __post_init__(self) -> None:
        # Invariant: ready ⇔ no blockers
        computed_ready = (not self.hard) and (not self.soft)
        if self.ready != computed_ready:
            # Trust the lists; ready is derived
            object.__setattr__(self, "ready", computed_ready)

    def to_payload(self) -> dict[str, Any]:
        return {
            "src": self.src,
            "ready": self.ready,
            "hard": [b.to_dict() for b in self.hard],
            "soft": [b.to_dict() for b in self.soft],
            "module_health": self.module_health,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ReadinessReport:
        hard = [HardBlocker(**b) for b in payload.get("hard", [])]
        soft = [SoftBlocker(**b) for b in payload.get("soft", [])]
        return cls(
            src=payload["src"],
            ready=payload.get("ready", False),
            hard=hard,
            soft=soft,
            module_health=payload.get("module_health", "ok"),
        )


# ── Hibernate ack ──────────────────────────────────────────────────

@dataclass
class HibernateAck:
    """Worker's response to HIBERNATE."""
    src: str
    layer: str
    state_paths: list[str] = field(default_factory=list)
    state_checksum: str = ""
    elapsed_ms: float = 0.0

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> HibernateAck:
        return cls(
            src=payload["src"],
            layer=payload["layer"],
            state_paths=list(payload.get("state_paths", [])),
            state_checksum=payload.get("state_checksum", ""),
            elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
        )


# ── Runtime snapshot (kernel state across the swap) ─────────────────

@dataclass
class RuntimeSnapshot:
    """Kernel-side state serialized to disk during HIBERNATE phase."""
    kernel_version: str
    soul_current_gen: int
    titan_id: str
    registry_seqs: dict[str, int]
    guardian_modules: list[str]
    bus_subscriber_count: int
    written_at: float
    event_id: str
    schema_version: int = SNAPSHOT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Serialization ───────────────────────────────────────────────────

def default_snapshot_path(snapshot_dir: Path | str | None = None) -> Path:
    """Return the canonical snapshot path, ensuring its parent directory exists."""
    if snapshot_dir is None:
        snapshot_dir = DEFAULT_SNAPSHOT_DIR
    p = Path(snapshot_dir) / DEFAULT_SNAPSHOT_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def serialize_snapshot(snap: RuntimeSnapshot, path: Path | str) -> Path:
    """Write `snap` to `path` atomically using msgpack."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = msgpack.packb(snap.to_dict(), use_bin_type=True)
    tmp.write_bytes(payload)
    tmp.replace(path)
    return path


def deserialize_snapshot(path: Path | str) -> RuntimeSnapshot:
    """Read a RuntimeSnapshot from disk."""
    path = Path(path)
    raw = path.read_bytes()
    payload = msgpack.unpackb(raw, raw=False)
    return RuntimeSnapshot(
        kernel_version=payload["kernel_version"],
        soul_current_gen=int(payload["soul_current_gen"]),
        titan_id=payload["titan_id"],
        registry_seqs=dict(payload.get("registry_seqs", {})),
        guardian_modules=list(payload.get("guardian_modules", [])),
        bus_subscriber_count=int(payload.get("bus_subscriber_count", 0)),
        written_at=float(payload.get("written_at", 0.0)),
        event_id=str(payload.get("event_id", "")),
        schema_version=int(payload.get("schema_version", 1)),
    )


# ── Compatibility verification ──────────────────────────────────────

def verify_compatible(
    snap: RuntimeSnapshot,
    target_titan_id: str,
    target_modules: list[str],
    *,
    max_age_seconds: float = 300.0,
    now: float | None = None,
) -> tuple[bool, str]:
    """Check whether `snap` can safely be restored on this kernel."""
    now = now if now is not None else time.time()

    if snap.schema_version != SNAPSHOT_SCHEMA_VERSION:
        return (
            False,
            f"schema_version mismatch: snapshot={snap.schema_version} "
            f"target={SNAPSHOT_SCHEMA_VERSION}",
        )

    if snap.titan_id != target_titan_id:
        return (
            False,
            f"titan_id mismatch: snapshot={snap.titan_id!r} target={target_titan_id!r}",
        )

    age = now - snap.written_at
    if age > max_age_seconds:
        return (
            False,
            f"snapshot stale: age={age:.1f}s > max_age={max_age_seconds:.1f}s",
        )

    snap_modules = set(snap.guardian_modules)
    target_set = set(target_modules)
    missing_in_target = snap_modules - target_set
    if missing_in_target:
        return (
            False,
            f"target missing modules from snapshot: {sorted(missing_in_target)}",
        )

    return True, "ok"


# ── Event ID + checksum helpers ─────────────────────────────────────

def new_event_id() -> str:
    """Generate a fresh UUID4 string for an upgrade event."""
    return uuid.uuid4().hex


def sha256_of_files(paths: list[str | Path]) -> str:
    """Compute a stable SHA-256 over the contents of multiple files in order."""
    h = hashlib.sha256()
    for p in paths:
        path = Path(p)
        h.update(str(path).encode())
        h.update(b"\x00")
        if path.is_file():
            h.update(path.read_bytes())
        else:
            h.update(b"<MISSING>")
        h.update(b"\x00")
    return h.hexdigest()
