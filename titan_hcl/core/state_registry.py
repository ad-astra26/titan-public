"""StateRegistry — L0 shared-memory state registries ( triple-buffer)."""
from __future__ import annotations

import logging
import mmap
import os
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from titan_hcl._phase_c_constants import (
    SHM_BUFFER_COUNT,
    SHM_BUFFER_META_BYTES,
    SHM_BUFFER_META_STRUCT,
    SHM_HEADER_BYTES,
    SHM_HEADER_STRUCT,
)

logger = logging.getLogger(__name__)

# ── Constants (re-exported from auto-generated -driven module) ────

HEADER_SIZE = SHM_HEADER_BYTES  # 16
HEADER_STRUCT = SHM_HEADER_STRUCT  # "<QII"
BUFFER_META_SIZE = SHM_BUFFER_META_BYTES  # 16
BUFFER_META_STRUCT = SHM_BUFFER_META_STRUCT  # "<QII"
BUFFER_COUNT = SHM_BUFFER_COUNT  # 3
SCHEMA_VERSION = 1  # default per-spec; overridden per-slot

# Bit positions for header_seq atomic word
_VERSION_SHIFT = 8
_IDX_MASK = 0xFF
_IDX_MAX = BUFFER_COUNT - 1  # 2


# ── Declarative spec ────────────────────────────────────────────────


@dataclass(frozen=True)
class RegistrySpec:
    """Immutable spec for a state registry."""

    name: str
    dtype: np.dtype
    shape: tuple[int, ...]
    feature_flag: str = ""
    schema_version: int = SCHEMA_VERSION
    variable_size: bool = False

    @property
    def payload_bytes(self) -> int:
        """Max payload bytes (= actual when variable_size=False)."""
        return int(np.prod(self.shape)) * self.dtype.itemsize

    @property
    def total_bytes(self) -> int:
        """Total bytes preallocated: header + 3 × (buffer_meta + max payload)."""
        return HEADER_SIZE + BUFFER_COUNT * (BUFFER_META_SIZE + self.payload_bytes)


# ── Path resolution ─────────────────────────────────────────────────


def resolve_titan_id(explicit: str | None = None) -> str:
    """Resolve the Titan ID using the canonical precedence chain. Matches
    `titan_hcl.logic.emot_shm_protocol._resolve_titan_id` so all per-Titan shm paths share a single source of
    truth.
    """
    if explicit:
        return str(explicit)
    try:
        import json
        proj_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        identity_path = os.path.join(proj_root, "data", "titan_identity.json")
        if os.path.exists(identity_path):
            with open(identity_path) as f:
                tid = json.load(f).get("titan_id")
            if tid:
                return str(tid)
    except Exception:
        pass
    env_id = os.environ.get("TITAN_ID")
    if env_id:
        return str(env_id)
    return "T1"


def resolve_shm_root(titan_id: str | None = None) -> Path:
    """Return the shm root directory."""
    env = os.environ.get("TITAN_SHM_ROOT")
    if env:
        return Path(env)
    resolved = resolve_titan_id(titan_id)
    return Path(f"/dev/shm/titan_{resolved}")


def ensure_shm_root(titan_id: str | None = None) -> Path:
    """Create the shm root dir if missing; return the Path."""
    root = resolve_shm_root(titan_id)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _preallocate_file(path: Path, total_bytes: int) -> None:
    """Ensure the file exists at exactly total_bytes, zero-filled. Safe to call multiple times. Never truncates a
    correctly-sized file.
    """
    if path.exists() and path.stat().st_size == total_bytes:
        return
    with open(path, "wb") as f:
        f.write(b"\x00" * total_bytes)


# ── Header pack/unpack helpers ──────────────────────────────────────


def _pack_header_seq(version: int, ready_idx: int) -> int:
    """Compose header_seq u64 from version + ready_idx."""
    return ((version & ((1 << 56) - 1)) << _VERSION_SHIFT) | (ready_idx & _IDX_MASK)


def _unpack_header_seq(seq: int) -> tuple[int, int]:
    """Extract (version, ready_idx) from header_seq u64."""
    return (seq >> _VERSION_SHIFT, seq & _IDX_MASK)


def _buffer_offset(idx: int, payload_capacity: int) -> int:
    """Byte offset of buffer ``idx`` within the slot mmap."""
    return HEADER_SIZE + idx * (BUFFER_META_SIZE + payload_capacity)


def _compute_buffer_crc32(wall_ns: int, payload_bytes: int, payload: bytes) -> int:
    """CRC32 over the buffer's [0:12] meta prefix (wall_ns + payload_bytes) + payload."""
    prefix = struct.pack("<QI", wall_ns, payload_bytes)
    return zlib.crc32(prefix + payload) & 0xFFFFFFFF


# ── Writer ──────────────────────────────────────────────────────────


class StateRegistryWriter:
    """Single-writer triple-buffer registry writer."""

    def __init__(self, spec: RegistrySpec, shm_root: Path):
        self.spec = spec
        self.path = shm_root / f"{spec.name}.bin"
        # Writer state: version starts at 0, last_idx at IDX_MAX so
        # first publish lands on idx 0.
        self._version = 0
        self._last_idx = _IDX_MAX

        _preallocate_file(self.path, spec.total_bytes)
        self._fd = os.open(self.path, os.O_RDWR)
        self._mm = mmap.mmap(
            self._fd,
            spec.total_bytes,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        # Write fixed header (constants); header_seq starts 0 = uninitialized.
        struct.pack_into(
            HEADER_STRUCT, self._mm, 0,
            0,                       # header_seq
            spec.schema_version,
            spec.payload_bytes,      # payload_capacity (= N)
        )
        self._publish(b"\x00" * spec.payload_bytes)

    # -- internal --------------------------------------------------------

    def _publish(self, payload: bytes) -> int:
        """Triple-buffer publish — used by write/write_variable + create init."""
        next_idx = (self._last_idx + 1) % BUFFER_COUNT
        off = _buffer_offset(next_idx, self.spec.payload_bytes)

        wall_ns = time.time_ns()
        payload_len = len(payload)

        # Step 1: write metadata prefix (wall_ns + payload_bytes) at [off:off+12].
        struct.pack_into("<QI", self._mm, off, wall_ns, payload_len)
        # Step 2: write payload at [off+16 : off+16+payload_len].
        self._mm[off + BUFFER_META_SIZE : off + BUFFER_META_SIZE + payload_len] = payload
        # Step 3: compute CRC and write at [off+12:off+16].
        crc = _compute_buffer_crc32(wall_ns, payload_len, payload)
        struct.pack_into("<I", self._mm, off + 12, crc)
        new_version = self._version + 1
        new_seq = _pack_header_seq(new_version, next_idx)
        struct.pack_into("<Q", self._mm, 0, new_seq)
        # Step 5: update local state.
        self._last_idx = next_idx
        self._version = new_version
        return new_version

    # -- hot path ----------------------------------------------------

    def write(self, array: np.ndarray) -> int:
        """Triple-buffer publish of a fixed-size ndarray. Returns the new version. Raises ValueError on shape/dtype
        mismatch.
        """
        if array.dtype != self.spec.dtype or array.shape != self.spec.shape:
            raise ValueError(
                f"Registry {self.spec.name}: expected "
                f"{self.spec.dtype}{self.spec.shape}, got "
                f"{array.dtype}{array.shape}"
            )
        if not array.flags["C_CONTIGUOUS"]:
            array = np.ascontiguousarray(array)
        return self._publish(array.tobytes())

    # variable-size hot path

    def write_variable(self, payload: bytes) -> int:
        """Triple-buffer publish of a variable-size payload (S4). Total payload must fit within ``spec.payload_bytes``
        (the per-buffer capacity). Returns the new version.
        """
        if not self.spec.variable_size:
            raise ValueError(
                f"Registry {self.spec.name}: write_variable() requires "
                f"variable_size=True; use write(ndarray) for fixed specs"
            )
        if len(payload) > self.spec.payload_bytes:
            raise ValueError(
                f"Registry {self.spec.name}: payload {len(payload)}B "
                f"exceeds preallocated max {self.spec.payload_bytes}B"
            )
        return self._publish(payload)

    # -- introspection ----------------------------------------------

    @property
    def version(self) -> int:
        return self._version

    @property
    def seq(self) -> int:
        """Backward-compat alias (legacy callers expected SeqLock counter)."""
        return self._version

    def close(self) -> None:
        """Called at process shutdown only; not on hot path."""
        try:
            self._mm.close()
        finally:
            os.close(self._fd)


# ── Reader ──────────────────────────────────────────────────────────


class StateRegistryReader:
    """Persistent-mmap triple-buffer registry reader. Stateless aside from the open mmap handle. Safe to use from any
    layer/process.
    """

    def __init__(self, spec: RegistrySpec, shm_root: Path):
        self.spec = spec
        self.path = shm_root / f"{spec.name}.bin"
        self._mm: mmap.mmap | None = None
        self._fd: int | None = None
        self._elem_count = int(np.prod(spec.shape))
        self._fallback_logged = False

    # -- internal --------------------------------------------------

    def _attach(self) -> bool:
        if self._mm is not None:
            return True
        try:
            if not self.path.exists():
                return False
            if self.path.stat().st_size != self.spec.total_bytes:
                return False
            self._fd = os.open(self.path, os.O_RDONLY)
            self._mm = mmap.mmap(
                self._fd,
                self.spec.total_bytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ,
            )
            return True
        except Exception as e:
            logger.debug(
                "[StateRegistryReader] attach failed for %s: %s",
                self.spec.name, e,
            )
            return False

    def _fallback(self, reason: str) -> None:
        if not self._fallback_logged:
            logger.info(
                "[StateRegistryReader] %s fallback (reason=%s) — legacy path",
                self.spec.name, reason,
            )
            self._fallback_logged = True
        return None

    # -- hot path ---------------------------------------------------

    def read(self) -> Optional[np.ndarray]:
        """Triple-buffer read. Returns a fresh ndarray (owned by caller) or ``None`` on uninitialized/corrupt/lapped.
        Zero retries.
        """
        if self._mm is None and not self._attach():
            return self._fallback("not_attached")

        mm = self._mm
        N = self.spec.payload_bytes  # per-buffer capacity

        # Step 1: atomic Acquire-load of header_seq.
        s1 = struct.unpack_from("<Q", mm, 0)[0]
        version1, idx = _unpack_header_seq(s1)

        if version1 == 0:
            return self._fallback("uninitialized")
        if idx > _IDX_MAX:
            return self._fallback(f"ready_idx_out_of_range({idx})")

        # Step 2: schema check (constant — never updated by writer).
        schema_ver = struct.unpack_from("<I", mm, 8)[0]
        if schema_ver != self.spec.schema_version:
            return self._fallback(f"schema_mismatch({schema_ver})")

        # Step 3: read per-buffer metadata.
        off = _buffer_offset(idx, N)
        wall_ns, payload_bytes, stored_crc = struct.unpack_from(BUFFER_META_STRUCT, mm, off)

        # Fixed-size sanity: actual must match expected.
        if payload_bytes != N:
            return self._fallback(f"size_mismatch({payload_bytes}!={N})")

        # Step 4: copy payload via numpy zero-copy view + defensive .copy()
        view = np.frombuffer(
            mm,
            dtype=self.spec.dtype,
            count=self._elem_count,
            offset=off + BUFFER_META_SIZE,
        ).reshape(self.spec.shape)
        snapshot = view.copy()

        # Step 5: verify CRC32 over (meta prefix + payload).
        computed = _compute_buffer_crc32(wall_ns, payload_bytes, snapshot.tobytes())
        if computed != stored_crc:
            return self._fallback("buffer_crc_mismatch")

        # Step 6: atomic Acquire-load of header_seq again — version-delta check.
        s2 = struct.unpack_from("<Q", mm, 0)[0]
        version2 = s2 >> _VERSION_SHIFT
        delta = (version2 - version1) & ((1 << 56) - 1)
        if delta > _IDX_MAX:
            return self._fallback(f"reader_lapped(delta={delta})")

        return snapshot

    def read_meta(self) -> Optional[dict]:
        """Cheap header-only read — returns publish state + age. Returns None if unattached or uninitialized."""
        if self._mm is None and not self._attach():
            return None
        mm = self._mm
        s = struct.unpack_from("<Q", mm, 0)[0]
        version, idx = _unpack_header_seq(s)
        if version == 0:
            return None
        if idx > _IDX_MAX:
            return None
        schema_version, payload_capacity = struct.unpack_from("<II", mm, 8)
        off = _buffer_offset(idx, payload_capacity)
        wall_ns, payload_bytes, crc = struct.unpack_from(BUFFER_META_STRUCT, mm, off)
        return {
            "version": version,
            "ready_idx": idx,
            "seq": version,  # backward-compat alias
            "schema_version": schema_version,
            "payload_capacity": payload_capacity,
            "payload_bytes": payload_bytes,
            "wall_ns": wall_ns,
            "buffer_crc32": crc,
            "age_seconds": (time.time_ns() - wall_ns) / 1e9,
            "write_in_progress": False,  # always False post- — atomic publish
        }

    # variable-size hot path

    def read_variable(self) -> Optional[bytes]:
        """Triple-buffer variable-size read (S4). Returns actual payload bytes (size = per-buffer payload_bytes from
        metadata; may be less than capacity). Zero retries.
        """
        if not self.spec.variable_size:
            return self._fallback("not_variable_spec")

        if self._mm is None and not self._attach_variable():
            return self._fallback("not_attached")

        mm = self._mm
        N = self.spec.payload_bytes  # per-buffer capacity

        s1 = struct.unpack_from("<Q", mm, 0)[0]
        version1, idx = _unpack_header_seq(s1)

        if version1 == 0:
            return self._fallback("uninitialized")
        if idx > _IDX_MAX:
            return self._fallback(f"ready_idx_out_of_range({idx})")

        schema_ver = struct.unpack_from("<I", mm, 8)[0]
        if schema_ver != self.spec.schema_version:
            return self._fallback(f"schema_mismatch({schema_ver})")

        off = _buffer_offset(idx, N)
        wall_ns, payload_bytes, stored_crc = struct.unpack_from(BUFFER_META_STRUCT, mm, off)

        if payload_bytes > N:
            return self._fallback(f"size_overflow({payload_bytes}>{N})")

        snapshot = bytes(mm[off + BUFFER_META_SIZE : off + BUFFER_META_SIZE + payload_bytes])

        computed = _compute_buffer_crc32(wall_ns, payload_bytes, snapshot)
        if computed != stored_crc:
            return self._fallback("buffer_crc_mismatch")

        s2 = struct.unpack_from("<Q", mm, 0)[0]
        version2 = s2 >> _VERSION_SHIFT
        delta = (version2 - version1) & ((1 << 56) - 1)
        if delta > _IDX_MAX:
            return self._fallback(f"reader_lapped(delta={delta})")

        return snapshot

    def _attach_variable(self) -> bool:
        """Variant of _attach for variable-size specs — file size still matches total_bytes (preallocated to capacity)."""
        if self._mm is not None:
            return True
        try:
            if not self.path.exists():
                return False
            if self.path.stat().st_size != self.spec.total_bytes:
                return False
            self._fd = os.open(self.path, os.O_RDONLY)
            self._mm = mmap.mmap(
                self._fd,
                self.spec.total_bytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ,
            )
            return True
        except Exception as e:
            logger.debug(
                "[StateRegistryReader] attach_variable failed for %s: %s",
                self.spec.name, e,
            )
            return False

    def close(self) -> None:
        try:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
        except Exception:
            pass


# ── Bank — factory + feature-flag lookup ───────────────────────────


class RegistryBank:
    """Lazy-instantiated writers + readers keyed by RegistrySpec.name."""

    def __init__(self, titan_id: str | None = None, config: dict | None = None):
        self.titan_id = titan_id
        self.config = config or {}
        self.shm_root = ensure_shm_root(titan_id)
        self._writers: dict[str, StateRegistryWriter] = {}
        self._readers: dict[str, StateRegistryReader] = {}

    def writer(self, spec: RegistrySpec) -> StateRegistryWriter:
        if spec.name not in self._writers:
            self._writers[spec.name] = StateRegistryWriter(spec, self.shm_root)
        return self._writers[spec.name]

    def reader(self, spec: RegistrySpec) -> StateRegistryReader:
        if spec.name not in self._readers:
            self._readers[spec.name] = StateRegistryReader(spec, self.shm_root)
        return self._readers[spec.name]

    def is_enabled(self, spec: RegistrySpec) -> bool:
        """Check the registry's feature flag in config."""
        key = spec.feature_flag
        if not key:
            return True
        parts = key.split(".")
        cur: object = self.config
        for p in parts:
            if not isinstance(cur, dict) or p not in cur:
                return False
            cur = cur[p]
        return bool(cur)

    def close_all(self) -> None:
        for w in self._writers.values():
            w.close()
        for r in self._readers.values():
            r.close()
        self._writers.clear()
        self._readers.clear()


# ── Canonical registry declarations ────────────────────────────────

# 162D Trinity state — L1 owned, written by spirit_loop's snapshot-builder
# thread. Layout matches #2 TITAN_SELF composition.
TRINITY_STATE = RegistrySpec(
    name="trinity_state",
    dtype=np.dtype("<f4"),
    shape=(162,),
    feature_flag="microkernel.shm_trinity_enabled",
)

NEUROMOD_STATE = RegistrySpec(
    name="neuromod_state",
    dtype=np.dtype("<f4"),
    shape=(6, 4),
    feature_flag="microkernel.shm_neuromod_enabled",
    schema_version=2,
)

NEUROMOD_INPUTS = RegistrySpec(
    name="neuromod_inputs",
    dtype=np.dtype("u1"),
    shape=(4096,),
    feature_flag="microkernel.shm_neuromod_enabled",
    schema_version=1,
    variable_size=True,
)

# 11-hormone state — Python L2 owned (NEW).
HORMONAL_STATE = RegistrySpec(
    name="hormonal_state",
    dtype=np.dtype("<f4"),
    shape=(11, 4),
    feature_flag="microkernel.shm_hormonal_enabled",
)

NNS_HORMONAL_STATE = RegistrySpec(
    name="nns_hormonal_state",
    dtype=np.dtype("<f4"),
    shape=(11, 4),
    feature_flag="microkernel.shm_nns_hormonal_enabled",
)

# Consciousness epoch counter — L1 owned, monotonic uint64.
EPOCH_COUNTER = RegistrySpec(
    name="epoch_counter",
    dtype=np.dtype("<u8"),
    shape=(1,),
    feature_flag="microkernel.shm_epoch_enabled",
)

PI_HEARTBEAT_STATE = RegistrySpec(
    name="pi_heartbeat",
    dtype=np.dtype([("phase", "<f4"), ("pulse_count", "<u8")]),
    shape=(1,),
)

# 45D inner spirit tensor (SAT-15 + CHIT-15 + ANANDA-15) — L1 owned.
INNER_SPIRIT_45D = RegistrySpec(
    name="inner_spirit_45d",
    dtype=np.dtype("<f4"),
    shape=(45,),
    feature_flag="microkernel.shm_spirit_fast_enabled",
)

# Sphere clocks state — L1 owned.
SPHERE_CLOCKS_STATE = RegistrySpec(
    name="sphere_clocks",
    dtype=np.dtype("<f4"),
    shape=(6, 7),
    feature_flag="microkernel.shm_sphere_clocks_enabled",
)

# Chi circulation state — L1 owned.
CHI_STATE = RegistrySpec(
    name="chi_state",
    dtype=np.dtype("<f4"),
    shape=(6,),
    feature_flag="microkernel.shm_chi_enabled",
)

# TitanVM NS program registers — L1 owned.
TITANVM_REGISTERS = RegistrySpec(
    name="titanvm_registers",
    dtype=np.dtype("<f4"),
    shape=(11, 4),
    feature_flag="microkernel.shm_titanvm_enabled",
)

NS_PROGRAM_URGENCIES_INPUT = RegistrySpec(
    name="ns_program_urgencies_input",
    dtype=np.dtype("<f4"),
    shape=(11,),
    feature_flag="microkernel.shm_titanvm_enabled",
    schema_version=1,
)

TRAJECTORY_STATE = RegistrySpec(
    name="trajectory_state",
    dtype=np.dtype("<f4"),
    shape=(2,),
    feature_flag="microkernel.shm_titanvm_enabled",
    schema_version=1,
)

CGN_BETA_STATE = RegistrySpec(
    name="cgn_beta_state",
    dtype=np.dtype("<f4"),
    shape=(8,),
    feature_flag="microkernel.shm_cgn_format_alignment_enabled",
    schema_version=1,
)

INNER_SELF_INSIGHT = RegistrySpec(
    name="inner_self_insight",
    dtype=np.dtype("u1"),
    shape=(1024,),
    schema_version=1,
    variable_size=True,
)

SELF_REFLECTION_STATE = RegistrySpec(
    name="self_reflection_state",
    dtype=np.dtype("u1"),
    shape=(4096,),
    schema_version=1,
    variable_size=True,
)

CODING_EXPLORER_STATE = RegistrySpec(
    name="coding_explorer_state",
    dtype=np.dtype("u1"),
    shape=(4096,),
    schema_version=1,
    variable_size=True,
)

# Identity — L0 owned.
IDENTITY = RegistrySpec(
    name="identity",
    dtype=np.dtype("u1"),
    shape=(96,),
    feature_flag="microkernel.shm_identity_enabled",
)

# CGN live weights — L2 owned (variable size).
CGN_LIVE_WEIGHTS = RegistrySpec(
    name="cgn_live_weights",
    dtype=np.dtype("u1"),
    shape=(262144,),
    feature_flag="microkernel.shm_cgn_format_alignment_enabled",
    variable_size=True,
)

# 5D inner body tensor — L1 owned.
INNER_BODY_5D = RegistrySpec(
    name="inner_body_5d",
    dtype=np.dtype("<f4"),
    shape=(5,),
    feature_flag="microkernel.shm_body_fast_enabled",
)

# 15D inner mind tensor — L1 owned.
INNER_MIND_15D = RegistrySpec(
    name="inner_mind_15d",
    dtype=np.dtype("<f4"),
    shape=(15,),
    feature_flag="microkernel.shm_mind_fast_enabled",
)



OUTER_BODY_5D = RegistrySpec(
    name="outer_body_5d",
    dtype=np.dtype("<f4"),
    shape=(5,),
)

OUTER_MIND_15D = RegistrySpec(
    name="outer_mind_15d",
    dtype=np.dtype("<f4"),
    shape=(15,),
)

OUTER_SPIRIT_45D = RegistrySpec(
    name="outer_spirit_45d",
    dtype=np.dtype("<f4"),
    shape=(45,),
)

# 30D topology slot — kernel-side writer.
TOPOLOGY_30D = RegistrySpec(
    name="topology_30d",
    dtype=np.dtype("<f4"),
    shape=(30,),
)
