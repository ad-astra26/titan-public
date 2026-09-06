"""synthesis_worker — Python L2 module, sole writer (G21 / INV-Syn-3) for
the synthesis engine's activation_state table + synth_status.bin SHM
watermark.

Synthesis Engine Phase 1 (D-SPEC-123, SPEC v1.56.0 §25 / §9.B `synthesis_worker`
block). Phase 1 of `rFP_outer_memory_enhancement.md §18`.

What this worker owns:
  1. activation_state DuckDB writes — record_access + 60s recompute of B_i
     per arch §5.2 (use-gated reinforcement INV-Syn-5: only items the LLM
     cited / acted upon).
  2. synth_status.bin SHM watermark writer (G21 sole writer) — exposes the
     `last_consistent_event_ts` watermark that cross-process consumers use
     to BridgeRecall-gate their DuckDB+Kuzu reads (INV-Syn-4 / G18).
  3. Plug registries (substrate / truth-oracle / meaning-oracle / proof /
     tool) — instantiated empty in Phase 1; concrete plugs register per
     phase per arch §3.3.
  4. Phase 2: StandingBundleStore writes (G21 / association_bundles), the
     post-seal hook's MAINTAIN_BUNDLE consumer.
  5. Phase 2D: EngineRecall — process-local contract-driven recall
     coordinator. Constructs its own RuleEvaluator (with index.db R/O
     handle + lazy FAISS reader) and exposes a process-local accessor
     so future in-process consumers (agno tool layer, bridge) can use
     contract-driven recall without a sync bus.request (INV-Syn-2 / G19).

Bus subscriptions:
  • MEMORY_RETRIEVAL_USED — use-gated record_access (INV-Syn-5)
  • MAINTAIN_BUNDLE       — Phase 2 standing-contract maintenance event
                            (D-P2-4): post-seal contract hook emits one
                            per sealed TX matching an active contract
                            with action="maintain_bundle"; routed to the
                            StandingBundleStore.maintain() hot path.
  • KERNEL_EPOCH_TICK     — 60s recompute cadence trigger (loose — actual
                            recompute runs on a wall-clock timer in a
                            daemon thread, the tick just nudges it forward
                            on the kernel's heartbeat for observability)
  • MODULE_SHUTDOWN       — clean exit

Bus publications (non-blocking per §8.0.ter D-SPEC-48):
  • MODULE_HEARTBEAT         — every 30s
  • (MODULE_READY retired — Phase 11 §11.I.2 SHM slot state=booted is the contract)
  • SYNTHESIS_RECOMPUTE_DONE — every 60s, observability only

Periodic work pattern: per
`feedback_recv_queue_except_empty_periodic_trap.md` periodic work runs in
SEPARATE daemon threads (heartbeat + recompute), NEVER inside `except
Empty:` after `recv_queue.get(timeout=...)` — the recv loop only handles
inbound messages.

The recompute loop is a no-op until `MEMORY_RETRIEVAL_USED` events arrive
(Phase 1.5+ producers — none today). Worker boots clean either way.
"""
from __future__ import annotations

import faulthandler
import json
import logging
import os
import struct
import threading

from titan_hcl.utils.gil_yield import PhaseYielder as _PhaseYielder
import time
from queue import Empty
from typing import Any, Optional

import duckdb
import msgpack

from titan_hcl import bus
from titan_hcl.bus import (
    CGN_CONCEPT_GROUNDED,
    DREAM_STATE_CHANGED,
    ENGRAM_FELT_CANDIDATE,
    KERNEL_EPOCH_TICK,
    KNOWLEDGE_MOMENT,
    MAINTAIN_BUNDLE,
    MEMORY_RETRIEVAL_USED,
    MODULE_HEARTBEAT,
    MODULE_PROBE_REQUEST,
    MODULE_SHUTDOWN,
    RETRIEVAL_SAMPLE,
    RESEARCH_CONCEPT_SEED,
    SELF_LEARN_MACRO_READY,
    SELF_LEARN_REWARD,
    SYNTHESIS_FORK_COMMAND,
    TOOL_CALL_VERDICT_RECORD,
    TURN_REASONING_RECORD,
    MAKER_ASSESSMENT_RECORD,
    MAKER_FACT_RECORD,
    MAKER_PRESENCE_VERIFIED,
    PERSON_TURN_PRESENCE,
    CYCLE_CLOSED,
    TIMECHAIN_SEALED,
    SYNTHESIS_FORK_COMMAND_RESULT,
    SYNTHESIS_BUFFER_COMMAND,
    SYNTHESIS_RECOMPUTE_DONE,
    USER_FEEDBACK_SIGNAL,
    KNOWLEDGE_REUSE_HIT,
    make_msg,
)
from titan_hcl.synthesis.activation import (
    DEFAULT_DECAY_D,
    DEFAULT_WINDOW_N,
    ActivationState,
    base_level,
    base_level_batch,
    record_access,
)
from titan_hcl.synthesis.standing_store import (
    BUNDLE_SNAPSHOT_NAME,
    DEFAULT_MAX_ENTITIES,
    DEFAULT_RING_SIZE,
    StandingBundleStore,
)
from titan_hcl.synthesis.recall import EngineRecall
from titan_hcl.synthesis.writer import (
    SynthesisWriter,
    BOOT_SYNC_TIMEOUT_S,
    WriterQueueFull,
    bulk_lane,
    guard_conn,
    resolve_writer,
)
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev
from titan_hcl.errors import ModuleError, ModuleErrorCode
from titan_hcl.bus import publish_module_error
from titan_hcl.params import get_params
from titan_hcl.utils.silent_swallow import swallow_warn

# Process-local EngineRecall singleton (PLAN §2D). Constructed during
# synthesis_worker_main boot; exposed via get_engine_recall() so future
# in-process consumers (e.g. an agno tool wrapper that lives inside this
# worker) can drive contract-driven recall without a sync bus.request
# (INV-Syn-2 / G19). Cross-process consumers must NOT use this — they go
# through BridgeRecall.
_engine_recall_singleton: Optional[EngineRecall] = None
_engine_recall_lock = threading.Lock()


def get_engine_recall() -> Optional[EngineRecall]:
    """Return the process-local EngineRecall instance, or None when this
    process is not the synthesis_worker (the worker is the only writer
    of `_engine_recall_singleton`). Other processes can publish recall
    requests on the bus (Phase 3+ surface) or use BridgeRecall directly
    for the watermark-gated reader path."""
    with _engine_recall_lock:
        return _engine_recall_singleton


def _set_engine_recall(er: Optional[EngineRecall]) -> None:
    """Internal — synthesis_worker_main writes the singleton at boot."""
    global _engine_recall_singleton
    with _engine_recall_lock:
        _engine_recall_singleton = er

logger = logging.getLogger(__name__)


def _synth_tel():
    """Lazy synthesis-worker Telemetry (RFP_worker_telemetry §7.B). Never raises
    → None on failure so instrumentation can't break the synthesis loop."""
    try:
        from titan_hcl.logic.worker_telemetry import get_telemetry
        return get_telemetry("synthesis")
    except Exception:  # noqa: BLE001
        return None


# Phase 11 §11.I.3 / §11.I.5 (Chunk 11N) — module-level readiness sentinel.
# Flipped True after ActivationStore + StandingBundleStore + EngineRecall init
# complete. Gates SHM-slot heartbeat (see _heartbeat_loop) so titan_hcl's
# 1Hz SHM poll + MODULE_PROBE_REQUEST dispatcher see real liveness.
_WORKER_READY: bool = False


HEARTBEAT_INTERVAL_S = 30.0
# Freeze-watchdog deadline (2026-06-05 heartbeat-timeout hunt). The heartbeat
# thread re-arms a faulthandler all-thread stack dump every beat; if the process
# freezes (a thread holds the GIL or blocks a lock) and the heartbeat loop cannot
# re-arm within this many seconds, faulthandler dumps EVERY thread's stack to
# stderr → the journal, naming the exact frozen op. Sized < the 60s guardian
# heartbeat_timeout so the dump lands BEFORE the kill, and > HEARTBEAT_INTERVAL_S
# so a healthy beat always cancels+re-arms it (no dump in steady state).
HB_FREEZE_DUMP_S = 50.0
# Recompute-pass duration above which we log a WARNING regardless of pass count
# (a single slow pass on the recompute thread is a prime heartbeat-freeze suspect).
RECOMPUTE_SLOW_WARN_MS = 10_000
# Bounded boot-alive window (root-cause fix 2026-06-04): the heartbeat thread
# emits the SHM heartbeat DURING boot (not just after _WORKER_READY) up to this
# many seconds, so a slow boot under a respawn cascade reports ALIVE instead of
# being false-detected as CRASHED (shm_pid_dead). Generous enough to ride out a
# cascade; bounded so a GENUINELY stuck boot still stops heartbeating and gets
# restarted (no hidden hang). State stays starting/booted; readiness stays
# probe-gated (SPEC §11.I.2 / §11.I.7).
BOOT_HEARTBEAT_GRACE_S = 300.0
RECOMPUTE_INTERVAL_S = 60.0          # arch §5.2 60s recompute cadence
SYNTH_STATUS_SLOT_NAME = "synth_status"     # /dev/shm/titan_<id>/synth_status.bin
SYNTH_STATUS_PAYLOAD_BYTES = 24             # struct '<ddII'

# Cross-process activation snapshot. DuckDB 1.5+ enforces an exclusive
# file lock even for read_only opens, so the writer process (this worker)
# cannot share data/synthesis.duckdb with reader processes (memory_worker
# in particular). Workaround: export a small JSON snapshot of the
# activation_state {item_id -> base_level} mapping after each recompute
# pass. Readers consume the snapshot file (no DB lock), gated by the
# same synth_status.bin watermark for freshness. Snapshot atomic via
# write-tmp + os.replace.
ACTIVATION_SNAPSHOT_NAME = "activation_snapshot.json"

# WAL-hygiene (bugfix 2026-06-05) — checkpoint the synthesis_spine Kuzu graph
# whenever its un-checkpointed `.wal` crosses this size, so its replay-on-open
# cost stays small. Kept low: a Guardian-supervised module is killed (never
# cleanly closed), so the only thing that ever clears the WAL is an explicit
# checkpoint. (T2 2026-06-05: a 632 KB WAL already replayed to +420 MB.)
_KUZU_WAL_CHECKPOINT_MB = 4.0

# Phase 4 FU-1 — concept-spine cross-process read surface. synthesis_worker
# exports the full Kuzu spine state to JSON each 60s recompute pass; the api
# process reads this snapshot (NOT the Kuzu file directly) per the same
# pattern as ACTIVATION_SNAPSHOT_NAME + BUNDLE_SNAPSHOT_NAME. Kuzu 0.11's
# read_only=True still acquires the exclusive write lock — cross-process
# reads MUST go through this snapshot.
SPINE_SNAPSHOT_NAME = "spine_snapshot.json"

# Phase 5 §P5.I — hypothesis-fork cross-process read surface. Mirrors
# SPINE_SNAPSHOT_NAME (Phase 4 FU-1) for the same reason: synthesis_worker
# is the sole writer (INV-Syn-8) to hypothesis_forks DuckDB + HypothesisFork
# Kuzu nodes; the api process reads this JSON snapshot, never the DBs
# directly.
FORKS_SNAPSHOT_NAME = "forks_snapshot.json"

# Phase 1 plug-registry container — instantiated empty; concrete plugs land
# per phase per arch §3.3.
_PLUG_KINDS = ("substrate", "truth_oracle", "meaning_oracle", "proof", "tool")


# ─────────────────────────────────────────────────────────────────────────
# Plug registry
# ─────────────────────────────────────────────────────────────────────────

class PlugRegistry:
    """Per-kind plug registry. Phase 1 holds nothing — concrete plugs
    register per phase (arch §3.3): Phase 2 = Timechain SubstratePlug;
    Phase 4 = Kuzu/FAISS substrates; Phase 6 = TruthOraclePlug concrete
    (coding_sandbox / solana_rpc / web_api / x_oracle), MeaningOraclePlug
    (CGN), ProofStrategyPlug (Merkle / ZK), ToolPlug (coding_sandbox /
    events_teacher / knowledge / x_research).
    """

    def __init__(self) -> None:
        self._by_kind: dict[str, dict[str, Any]] = {k: {} for k in _PLUG_KINDS}

    def register(self, kind: str, plug_id: str, plug: Any) -> None:
        if kind not in self._by_kind:
            raise ValueError(f"unknown plug kind: {kind!r}; "
                             f"expected one of {_PLUG_KINDS}")
        self._by_kind[kind][plug_id] = plug

    def get(self, kind: str, plug_id: str) -> Optional[Any]:
        return self._by_kind.get(kind, {}).get(plug_id)

    def list(self, kind: str) -> list[str]:
        return list(self._by_kind.get(kind, {}).keys())

    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._by_kind.items()}


# ─────────────────────────────────────────────────────────────────────────
# synth_status.bin SHM watermark writer
# ─────────────────────────────────────────────────────────────────────────

class SynthStatusWriter:
    """Sole writer (G21 / INV-Syn-3) for synth_status.bin — the SHM
    watermark cross-process BridgeRecall readers gate every DuckDB+Kuzu
    query on (INV-Syn-4 / G18).

    Payload layout (24 bytes, little-endian, struct '<ddII'):
        f64 last_consistent_event_ts   — most recent monotonic event ts
                                          the synthesis_worker has fully
                                          committed to activation_state
        f64 last_recompute_ts          — last 60s recompute pass timestamp
        u32 items_tracked              — current size of activation_state
        u32 recompute_count            — monotonic recompute pass counter
    """

    def __init__(self, titan_id: str) -> None:
        from titan_hcl.core.state_registry import (
            RegistrySpec,
            StateRegistryWriter,
            ensure_shm_root,
        )
        import numpy as np

        self._spec = RegistrySpec(
            name=SYNTH_STATUS_SLOT_NAME,
            dtype=np.dtype(np.uint8),
            shape=(SYNTH_STATUS_PAYLOAD_BYTES,),
            feature_flag="",                # always-on
            schema_version=1,
            variable_size=True,
        )
        shm_root = ensure_shm_root(titan_id)
        self._writer = StateRegistryWriter(self._spec, shm_root)
        # Boot-state values; published lazily on first publish() call.
        self._last_consistent_event_ts = 0.0
        self._last_recompute_ts = 0.0
        self._items_tracked = 0
        self._recompute_count = 0

    def publish(
        self,
        last_consistent_event_ts: Optional[float] = None,
        last_recompute_ts: Optional[float] = None,
        items_tracked: Optional[int] = None,
        recompute_count_increment: int = 0,
    ) -> None:
        """Update + publish in one call. Any None arg keeps the previous
        value. `recompute_count_increment` is an offset (typically 1)."""
        if last_consistent_event_ts is not None:
            self._last_consistent_event_ts = last_consistent_event_ts
        if last_recompute_ts is not None:
            self._last_recompute_ts = last_recompute_ts
        if items_tracked is not None:
            self._items_tracked = items_tracked
        if recompute_count_increment:
            self._recompute_count += recompute_count_increment

        payload = struct.pack(
            "<ddII",
            self._last_consistent_event_ts,
            self._last_recompute_ts,
            self._items_tracked,
            self._recompute_count,
        )
        assert len(payload) == SYNTH_STATUS_PAYLOAD_BYTES
        self._writer.write_variable(payload)

    def close(self) -> None:
        self._writer.close()


# ─────────────────────────────────────────────────────────────────────────
# activation_state DuckDB persistence
# ─────────────────────────────────────────────────────────────────────────

class ActivationStore:
    """Sole-writer DuckDB persistence for activation_state (G21 / INV-Syn-3).

    In-memory cache + lazy persistence: record_access mutates the in-mem
    ActivationState then writes back on each recompute pass (batches access
    log updates to keep the hot path cheap).
    """

    def __init__(self, db_path: str, writer: Any = None) -> None:
        self._db_path = db_path
        # ── Single-writer-thread discipline (INV-Syn single-writer / G21 at
        # the THREAD level; AUDIT_synthesis_engine_crashloop_concurrency_
        # 20260602.md). This connection is the ONE shared synthesis.duckdb
        # handle (ActivationStore + StandingBundleStore + ActrBufferStore +
        # HypothesisForkStore + OracleSpendStore + ProceduralSkillStore all
        # use it). DuckDB Connections are NOT thread-safe → it is created AND
        # only ever invoked on the single SynthesisWriter thread. guard_conn()
        # raises WriterThreadViolation on any off-thread .execute(), so a
        # forgotten submit() fails loudly in tests instead of segfaulting in
        # production. Tests pass no writer → a synchronous InlineWriter runs
        # ops inline. (Process-level sole-writer per G21 / INV-Syn-3 still
        # holds: synthesis_worker owns its own data/synthesis.duckdb file;
        # cross-process readers use atomic JSON snapshots, never this handle.)
        self._writer = resolve_writer(writer)
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        # BOOT_SYNC_TIMEOUT_S (not the 30s steady-state default): this is the
        # boot-CRITICAL connect+schema+load. Under a respawn cascade the writer
        # thread can be CPU-starved, so it gets room to complete instead of a
        # TimeoutError crash on init (root-cause fix 2026-06-04 — T1 mainnet).
        self._conn = guard_conn(
            self._writer,
            self._writer.submit_sync(
                lambda: duckdb.connect(db_path), timeout=BOOT_SYNC_TIMEOUT_S))
        # Cache resumes ACT-R activation across restarts. Schema + resume-load
        # run on the writer thread (boot is single-threaded, so they complete
        # before any other thread submits an op).
        self._cache: dict[str, ActivationState] = {}
        self._writer.submit_sync(self._init_schema, timeout=BOOT_SYNC_TIMEOUT_S)
        self._writer.submit_sync(self._load_existing, timeout=BOOT_SYNC_TIMEOUT_S)

    def _init_schema(self) -> None:
        # CREATE TABLE IF NOT EXISTS is idempotent across restarts. Mirrors the
        # schema previously in core/direct_memory.py (D-SPEC-123 v1; relocated
        # 2026-05-23 to resolve the cross-worker lock conflict).
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS activation_state (
                item_id TEXT PRIMARY KEY,
                last_access DOUBLE,
                access_log BLOB,
                access_count INTEGER DEFAULT 0,
                first_access DOUBLE,
                base_level DOUBLE DEFAULT 0.0,
                last_recompute DOUBLE DEFAULT 0.0
            )
        """)

    def _load_existing(self) -> None:
        rows = self._conn.execute(
            "SELECT item_id, last_access, access_log, access_count, "
            "first_access, base_level, last_recompute FROM activation_state"
        ).fetchall()
        for item_id, last_access, log_blob, count, first, base, recompute in rows:
            log: list[float] = []
            if log_blob:
                try:
                    log = list(msgpack.unpackb(log_blob, raw=False))
                except Exception as exc:
                    logger.warning(
                        "[synthesis_worker] corrupt access_log for %s: %s "
                        "(starting fresh)", item_id, exc)
                    log = []
            self._cache[item_id] = ActivationState(
                item_id=item_id,
                last_access=last_access or 0.0,
                access_log=log,
                access_count=count or 0,
                first_access=first or 0.0,
                base_level=base or 0.0,
                last_recompute=recompute or 0.0,
            )
        if self._cache:
            logger.info(
                "[synthesis_worker] loaded %d activation_state rows from %s",
                len(self._cache), self._db_path)

    def record_access(self, item_id: str, ts: float) -> None:
        """Use-gated reinforcement entry point (INV-Syn-5). Called from the
        recv loop on MEMORY_RETRIEVAL_USED."""
        state = self._cache.get(item_id)
        if state is None:
            state = ActivationState(item_id=item_id)
            self._cache[item_id] = state
        record_access(state, ts)

    def recompute_and_persist(
        self,
        now: float,
        d: float = DEFAULT_DECAY_D,
        window_n: int = DEFAULT_WINDOW_N,
    ) -> int:
        """Recompute every cached state's B_i and persist to DuckDB.
        Returns the count of rows actually upserted (states that changed).
        """
        states = list(self._cache.values())
        if not states:
            return 0
        # VECTORIZED B_i (GIL-RELEASING) — the per-item pure-Python loop over
        # ~1500 items held the GIL ~50s and STARVED the synthesis heartbeat →
        # guardian heartbeat_timeout crash-loop (root-caused 2026-06-10;
        # feedback_no_bulk_cpu_on_worker_thread_gil_starves_heartbeat). numpy
        # releases the GIL during the C-level reduction, so the separate
        # heartbeat thread runs while B_i is computed. base_level_batch is
        # numerically identical to base_level (test_activation_vectorized_
        # recompute) — only the GIL behaviour + wall-time change (50s → sub-s).
        bis = base_level_batch(states, now, d=d, window_n=window_n)
        rows: list[tuple] = []
        # Residual loop is cheap (float compares + tuple packing, no pow/log) —
        # microseconds, not the old 50s; the heavy math is now the vectorized op.
        for state, new_bi in zip(states, bis):
            new_bi = float(new_bi)
            if new_bi != state.base_level or state.last_recompute == 0.0:
                state.base_level = new_bi
                state.last_recompute = now
                rows.append(self._row_tuple(state))
        # rows are immutable tuples → the DuckDB upsert is submitted as ONE batch
        # op to the writer thread (heavy persist never runs on this thread, never
        # races another handle user).
        if rows:
            self._writer.submit(lambda: self._persist_rows(rows))
        return len(rows)

    def export_snapshot(self, snapshot_path: str) -> int:
        """Atomic JSON export of {item_id -> base_level} for cross-process
        readers (DuckDB 1.5+ exclusive-lock workaround). Cold-start sentinels
        (-inf, NaN) are filtered out — readers treat absent items as
        cold-start by default. Returns the count of items written.
        """
        import math
        payload: dict[str, float] = {}
        for state in self._cache.values():
            bl = state.base_level
            if bl is None or not math.isfinite(bl):
                continue
            payload[state.item_id] = bl
        os.makedirs(os.path.dirname(snapshot_path) or ".", exist_ok=True)
        tmp_path = snapshot_path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp_path, snapshot_path)
        return len(payload)

    def _row_tuple(self, state: ActivationState) -> tuple:
        """Materialize an immutable upsert row from a live state — called under
        the caller's cache_lock so the writer op never reads mutating state."""
        log_blob = msgpack.packb(state.access_log, use_bin_type=True)
        # base_level may be -inf for cold-start states; DuckDB DOUBLE supports
        # infinities natively, so this round-trips cleanly.
        return (state.item_id, state.last_access, log_blob, state.access_count,
                state.first_access, state.base_level, state.last_recompute)

    def _persist_rows(self, rows: list[tuple]) -> None:
        """SET-BASED vectorized upsert on the writer thread (INV-Syn-3 sole writer).

        ROOT-CAUSE FIX (2026-06-10, verified via py-spy + microbench): DuckDB's
        `executemany` is ROW-BY-ROW, and per-row `ON CONFLICT DO UPDATE` is its
        columnar/OLAP pathological worst case — 1519 rows took ~10.5s on an idle
        box / ~30s on a contended one, and since the recompute marks ALL rows
        changed every 60s (B_i decays with `now`), it ran every pass and BLOCKED
        the entire SynthesisWriter queue (export/tx-index/skill-drain all stacked
        behind it → 30s submit_sync timeouts → guardian heartbeat_timeout class).
        A pyarrow-registered set-based upsert is ONE vectorized statement: ~157ms
        for 1519 rows (66× faster). ON CONFLICT DO UPDATE (NOT INSERT OR REPLACE —
        that DELETE+INSERTs + churns the PK ART index, the 2026-06-01 crash class)."""
        if not rows:
            return
        import pyarrow as pa
        cols = list(zip(*rows))   # transpose row-tuples → columns (order = _row_tuple)
        tbl = pa.table({
            "item_id": cols[0], "last_access": cols[1], "access_log": cols[2],
            "access_count": cols[3], "first_access": cols[4],
            "base_level": cols[5], "last_recompute": cols[6],
        })
        self._conn.register("_activation_stage", tbl)
        try:
            self._conn.execute(
                "INSERT INTO activation_state "
                "(item_id, last_access, access_log, access_count, first_access, "
                " base_level, last_recompute) "
                "SELECT item_id, last_access, access_log, access_count, "
                "       first_access, base_level, last_recompute "
                "FROM _activation_stage "
                "ON CONFLICT (item_id) DO UPDATE SET "
                "last_access=excluded.last_access, access_log=excluded.access_log, "
                "access_count=excluded.access_count, "
                "first_access=excluded.first_access, "
                "base_level=excluded.base_level, "
                "last_recompute=excluded.last_recompute")
        finally:
            self._conn.unregister("_activation_stage")

    def items_tracked(self) -> int:
        return len(self._cache)

    def bulk_base_level(self, item_ids: list[str]) -> dict[str, float]:
        """Phase 2 D-P2-1 — bulk activation lookup for EngineRecall's
        composite-score pass. Returns `{item_id: base_level}` ONLY for
        items present in the in-memory cache; absent items are omitted
        (composite_score substitutes cold-start). Pure read; never raises."""
        out: dict[str, float] = {}
        cache = self._cache
        for iid in item_ids:
            state = cache.get(iid)
            if state is None:
                continue
            out[iid] = state.base_level
        return out

    def close(self) -> None:
        # §11.H.3 + AUDIT §C (rFP §P2): force a final DuckDB CHECKPOINT before
        # close so the WAL is durably flushed on graceful shutdown (kill-respawn
        # boots fresh from synthesis.duckdb). _persist's INSERTs already
        # autocommit per statement (DuckDB default — committed txns are
        # WAL-recovered even on SIGKILL), so this only guards the
        # WAL-not-yet-checkpointed window, not uncommitted data.
        def _op() -> None:
            try:
                self._conn.execute("CHECKPOINT")
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[synthesis_worker] CHECKPOINT on close failed: %s", e)
            self._conn.close()
        self._writer.submit_sync(_op)


# ─────────────────────────────────────────────────────────────────────────
# Worker loops
# ─────────────────────────────────────────────────────────────────────────

def _send(send_queue, msg_type: str, src: str, dst: str,
          payload: dict, rid: Optional[str] = None) -> None:
    """Non-blocking publish helper (§8.0.ter D-SPEC-48 compliance)."""
    try:
        send_queue.put_nowait(make_msg(msg_type, src, dst, payload, rid=rid))
    except Exception as e:
        logger.warning(
            "[synthesis_worker] _send %s → %s failed: %s", msg_type, dst, e)


def _correctness_aware_reward_msgs(*, decision_feats, policy_action, tool_action,
                                   goal_class, oracle_id, parent_tool_call_tx) -> list:
    """Fix 1 (§24.10) — the two SELF_LEARN_REWARD payloads emitted when the policy
    chose a NON-tool action whose numeric claim the OVG POST-backstop had to
    SALVAGE (verdict "false" → the chosen action's answer was WRONG; coding_sandbox
    computed the right value). Reward by the verification OUTCOME, not the turn-
    judge's QUALITY score: credit `tool` (+1, it produced the right value) AND
    penalize the chosen action (−1, it failed). Both `source="oracle"` (objective
    correctness, the top authority rank). Pure → unit-testable; the caller _sends
    each + graphs the C1 salvage record."""
    return [
        {"features": list(decision_feats), "action": int(tool_action),
         "reward": 1.0, "goal_class": goal_class, "oracle_id": oracle_id,
         "policy_action": policy_action, "parent_tool_call_tx": parent_tool_call_tx,
         "source": "oracle"},
        {"features": list(decision_feats), "action": int(policy_action),
         "reward": -1.0, "goal_class": goal_class,
         "policy_action": policy_action, "parent_tool_call_tx": parent_tool_call_tx,
         "source": "oracle"},
    ]


def _heartbeat_loop(send_queue, name: str,
                    stop_event: threading.Event,
                    state_writer: Optional[Any] = None,
                    boot_deadline: Optional[float] = None) -> None:
    """Daemon thread — MODULE_HEARTBEAT every 30s.

    Phase 11 §11.I.5 (Chunk 11N): also publishes
    ModuleStateWriter.heartbeat() on the SHM slot when `state_writer` is
    provided so guardian_hcl's SHM-staleness detector + observatory
    `/v6/readiness` see fresh data. SHM heartbeat suppressed while
    `_WORKER_READY` is False so the slot stays in "starting"/"booted"
    until the recv-loop probe handler transitions it to "running".
    """
    _hb_last = time.monotonic()
    # RFP_worker_telemetry §7.C/C5 — point the freeze-watchdog dump at the
    # telemetry freeze sink so the all-thread stack at a freeze is PERSISTED
    # (ingested into freeze_dumps, survives the kill) instead of only going to
    # the transient journal. None → telemetry off → keep the default stderr dump.
    _freeze_fp = None
    try:
        _hb_tel = _synth_tel()
        if _hb_tel is not None:
            _freeze_fp = _hb_tel.freeze_dump_file()
    except Exception:  # noqa: BLE001 — never let telemetry break the watchdog
        _freeze_fp = None
    while not stop_event.is_set():
        # Freeze-watchdog (2026-06-05): re-arm a faulthandler all-thread stack
        # dump at the TOP of every beat. A healthy next beat (≤30s) cancels +
        # re-arms it; if THIS process freezes (a thread holds the GIL, or
        # heartbeat() blocks on _write_lock) the loop cannot re-arm within
        # HB_FREEZE_DUMP_S → faulthandler dumps EVERY thread's stack. The dump
        # goes to the telemetry freeze sink (→ freeze_dumps, §7.C/C5) when
        # available, else stderr → the journal, naming the exact frozen op
        # BEFORE the 60s guardian kill.
        try:
            faulthandler.cancel_dump_traceback_later()
            if _freeze_fp is not None:
                faulthandler.dump_traceback_later(
                    HB_FREEZE_DUMP_S, repeat=False, file=_freeze_fp)
            else:
                faulthandler.dump_traceback_later(HB_FREEZE_DUMP_S, repeat=False)
        except Exception:  # never let the watchdog break the heartbeat
            pass
        _hb_gap = time.monotonic() - _hb_last
        _hb_last = time.monotonic()
        _send(send_queue, MODULE_HEARTBEAT, name, "guardian", {})
        if state_writer is not None:
            # Emit the SHM heartbeat once READY (steady state) OR during boot
            # while still within the boot-grace window (root-cause fix
            # 2026-06-04). A slow boot under a respawn cascade then reports
            # ALIVE (state stays starting/booted — heartbeat() preserves state;
            # readiness stays probe-gated) instead of being false-detected as
            # CRASHED via a stale slot and killed mid-init. Past the boot
            # deadline a still-not-ready worker stops heartbeating → a genuinely
            # stuck boot is caught by EMPTY/CRASHED supervision (no hidden hang).
            _booting_ok = (boot_deadline is not None
                           and time.monotonic() < boot_deadline)
            if _WORKER_READY or _booting_ok:
                _hb_w0 = time.monotonic()
                try:
                    state_writer.heartbeat()
                except Exception as _hb_err:
                    # NEVER silent (directive_error_visibility / SPEC §11.I.4):
                    # a failed SHM heartbeat write is exactly how the slot goes
                    # stale → guardian heartbeat_timeout. Surface it in the journal
                    # AND on the MODULE_ERROR cascade (WARN = informational, no
                    # restart impact) so the next freeze names its own cause.
                    logger.warning(
                        "[synthesis_worker] HB WRITE FAILED — state_writer."
                        "heartbeat() raised %r — SHM slot will go stale → "
                        "guardian heartbeat_timeout", _hb_err, exc_info=True)
                    try:
                        publish_module_error(send_queue, ModuleError(
                            module_name=name, subsystem="heartbeat",
                            error_code=ModuleErrorCode.SHM_WRITE_FAILED,
                            severity=_phase11_sev.WARN,
                            message="synthesis SHM heartbeat write failed",
                            detail=repr(_hb_err)))
                    except Exception as _casc_err:
                        logger.debug(
                            "[synthesis_worker] HB error cascade publish failed: "
                            "%s", _casc_err)
                else:
                    # A large GAP since the last beat = this thread was starved
                    # (GIL held by a bulk op on another thread). A large WRITE
                    # duration = heartbeat() blocked on ModuleStateWriter._write_lock
                    # (a slow concurrent publish). Either → SHM slot stale →
                    # guardian heartbeat_timeout. Log BOTH so a near-miss is visible
                    # even when faulthandler's harder threshold didn't trip.
                    _hb_write_ms = (time.monotonic() - _hb_w0) * 1000.0
                    if _WORKER_READY and (_hb_gap > HEARTBEAT_INTERVAL_S * 1.5
                                          or _hb_write_ms > 2000.0):
                        logger.warning(
                            "[synthesis_worker] HB SLOW — gap=%.1fs write=%.0fms "
                            "(expected gap ~%.1fs, write <100ms) — heartbeat path "
                            "delayed; SHM slot at risk of staleness",
                            _hb_gap, _hb_write_ms, HEARTBEAT_INTERVAL_S)
            else:
                logger.warning(
                    "[synthesis_worker] HB SUPPRESSED — not READY + past boot "
                    "grace (%.0fs into life) — SHM slot stale, guardian will "
                    "restart a genuinely stuck boot", _hb_gap)
        stop_event.wait(HEARTBEAT_INTERVAL_S)
    # Loop exiting (shutdown) — disarm the freeze-watchdog so a clean stop
    # never trips a spurious dump.
    try:
        faulthandler.cancel_dump_traceback_later()
    except Exception:
        pass


def _tx_index_loop(tx_index_holder: dict, stop_event: threading.Event,
                   interval_s: float, name: str) -> None:
    """Daemon thread — incrementally index new chain TXs into the tx_hash FAISS
    shards on its OWN cadence (G13, AUDIT §5.3). Decoupled from the recompute
    loop so a slow embed (the embedder lazy-load is seconds) never delays the
    SHM freshness watermark publish that cross-process BridgeRecall consumers
    gate on. No-op until the builder is wired (holder default). FAISS writes
    route through the single SynthesisWriter (Option C)."""
    stop_event.wait(min(interval_s, 10.0))
    while not stop_event.is_set():
        try:
            tx_index_holder["fn"]()
        except Exception as e:
            logger.debug("[synthesis_worker] tx_index tick failed: %s", e)
        stop_event.wait(interval_s)


def _publish_affective_nudge(send_queue: Any, name: str, shm_bank: Any,
                             affective_runtime: Any, signal_type: str,
                             nudge: Any, modulator: str) -> None:
    """Compose a fired affective nudge onto the neuromod substrate + log. Shared
    by the §7.A/§7.C drain-tick taps AND the §7.D (D.2) MAKER_PRESENCE_VERIFIED
    recv handler. `developmental_age` is read from SHM and passed through (the
    dev-gate inside apply_external_nudge was removed fleet-wide — it had silently
    suppressed every external nudge; see the affective arc scars)."""
    if nudge is None or nudge.magnitude <= 0.0:
        return
    dev_age = 0.0
    if shm_bank is not None:
        try:
            pi = shm_bank.read_pi_heartbeat() or {}
            dev_age = float(pi.get("developmental_age", 0.0) or 0.0)
        except Exception:
            dev_age = 0.0
    _send(send_queue, bus.NEUROMOD_EXTERNAL_NUDGE, name, "neuromod", {
        "nudge_map": {modulator: nudge.target},
        "max_delta": nudge.magnitude,
        "developmental_age": dev_age,
        "source": "affective_grounding",
    })
    _net_steps = getattr(getattr(affective_runtime, "net", None),
                         "trained_steps", 0)
    logger.info(
        "[synthesis_worker] affective nudge — signal=%s valence=%+d "
        "surprise=%.3f mag=%.4f target=%.1f src=%s (val=%.3f mu=%.3f n=%d "
        "dev=%.2f)",
        signal_type, nudge.valence, nudge.surprise, nudge.magnitude,
        nudge.target, "net" if _net_steps >= 1 else "formula",
        nudge.rate, nudge.mu_before, nudge.n, dev_age)


def _failure_revisit_loop(failed_store: Any, stop_event: threading.Event,
                          name: str, send_queue: Any,
                          chat_activity: Optional[dict] = None) -> None:
    """Unified failure-replay DRIVER (EEL-B2 / mastery §7.P9). Idle, off-hot-path,
    OWN cadence. Per tick it claims ONE unresolved past failure and publishes a
    `bus.IMPULSE` carrying a `_revisit` marker → plugin._agency_loop → the agency
    P8.2 corrector re-runs THAT problem; the outcome fans out to both reward sinks.

    🔒 GATE (Maker 2026-06-19): the real blocker for ANY background-learning loop is
    resource contention with LIVE /chat serving users — so this driver PAUSES while
    chat is active (a chat post-turn event seen within `failure_replay_chat_quiet_s`)
    and RESUMES when quiet; the problem stays pending+durable, never dropped. It is
    NOT metabolically gated (the metabolism mechanic is not fully wired — relying on
    it now would be improper; it returns in a future redesign), NOT a load/chi gate
    (the skill-score drain learned that when its cpu_load>0.75 gate STARVED skill
    formation), and the IQL policy gets NO vote on whether to revisit (it only
    RECEIVES the reward). The per-tick BOUND (one problem) is the work discipline.
    Also gated on the config kill-switch (+ oml_autonomous_experience_enabled, since
    the corrector IS the P8 autonomous machinery — so a revisit never strands an
    in_progress row when the corrector is off). Save/resume keeps every row durable.
    """
    stop_event.wait(15.0)   # let the box settle past cold-boot flap
    _impulse_seq = 0
    while not stop_event.is_set():
        try:
            sl = get_params("synthesis").get("self_learning", {}) or {}
            interval = float(sl.get("failure_replay_interval_s", 180.0))
            enabled = (bool(sl.get("failure_replay_enabled", True))
                       and bool(sl.get("oml_autonomous_experience_enabled", True)))
            if not enabled:
                stop_event.wait(interval)
                continue
            # PAUSE while live chat is serving users (resource contention) — resume
            # when quiet. `chat_activity["ts"]` is stamped by the chat post-turn
            # handler (TURN_REASONING_RECORD). The poll-back is short so we resume
            # promptly once the box goes quiet (the work, not the cadence, waits).
            quiet_s = float(sl.get("failure_replay_chat_quiet_s", 45.0))
            if chat_activity is not None:
                _since = time.time() - float(chat_activity.get("ts", 0.0) or 0.0)
                if _since < quiet_s:
                    stop_event.wait(min(quiet_s, 15.0))
                    continue
            claimed = failed_store.next_unresolved(limit=1)   # ONE-at-a-time bound
            for fa in claimed:
                seed = dict(fa.get("intent_seed") or {})
                _impulse_seq += 1
                payload = {
                    **seed,
                    "posture": seed.get("posture", "meditate"),
                    "impulse_id": _impulse_seq,
                    "urgency": 0.5,
                    "_revisit": {
                        "problem_id": fa["problem_id"],
                        "known_target": fa.get("known_target"),
                        "goal_class": fa["goal_class"],
                        "helper": fa.get("helper") or "",
                    },
                }
                # dst="all" (broadcast) — the plugin's `_agency_loop` consumes
                # IMPULSE broadcasts (exactly like ns_module's ImpulseEngine);
                # dst="agency" would route to the reply_only agency_worker, which
                # DROPS non-QUERY messages → the corrector would never run (soak
                # finding 2026-06-19: the revisit stuck in_progress).
                _send(send_queue, bus.IMPULSE, name, "all", payload)
                logger.info(
                    "[synthesis_worker][fail-replay] dispatched revisit problem=%s "
                    "helper=%s goal_class=%s (revisit #%d)",
                    fa["problem_id"], fa.get("helper") or "?", fa["goal_class"],
                    int(fa.get("revisit_count", 0)) + 1)
            stop_event.wait(interval)
        except Exception as e:  # noqa: BLE001 — a driver hiccup never kills synthesis
            logger.debug("[synthesis_worker][fail-replay] driver tick skipped: %s", e)
            stop_event.wait(60.0)


def _skill_score_drain_loop(skill_store: Any, stop_event: threading.Event,
                            interval_s: float, name: str,
                            send_queue: Any = None, shm_bank: Any = None,
                            affective_cfg: Any = None,
                            affective_state_path: Optional[str] = None,
                            affective_runtime: Any = None,
                            solana_oracle_holder: Optional[dict] = None,
                            maker_pubkey: str = "",
                            data_dir: str = "") -> None:
    """Daemon thread — drain the `skill_score_events` queue into `skill_cells`
    off the hot path (EEL Pillar B1). Its OWN cadence (like `_tx_index_loop`) so
    a drain never delays the recompute watermark publish. All writes route through
    the SynthesisWriter (Option C / INV-Syn-19).

    Affective Grounding Loop §7.A (2026-06-13): when `affective_cfg.enabled`, the
    same drain that forms skills ALSO derives a competence-delta affective nudge
    from this pass's success/failure tally → emits NEUROMOD_EXTERNAL_NUDGE so good
    /bad real outcomes gently move emot-cgn. Off-hot-path (this daemon, post-drain),
    flag-gated OFF by default. `send_queue`/`shm_bank`/`affective_*` are None when
    the loop runs without the affective tap (e.g. unit scenarios) → spine unchanged.

    Affective Grounding Loop §7.C (2026-06-16): this same tick ALSO runs the four
    broadened EVENT taps on EVERY iteration — NOT gated on a skill-score drain,
    since these signals flow independently of the dream-gated skill-score source:
    sol_receipt + maker_bond (balance-SHM delta + feePayer lookup), x_engagement
    (read-only poll of `data_dir`'s events_teacher.db), and chain_reuse (drains the
    runtime's outer-competence-reuse counter, fed by the TURN_REASONING_RECORD
    handler on each agno `skill_delegate` turn — chat-active). `solana_oracle`
    (reused SolanaRpcOracle) + `maker_pubkey` are the maker_bond feePayer
    attribution; all optional/soft (never affect the spine).

    NO cpu_load backoff (removed 2026-06-10): the drain is LIGHTWEIGHT — bounded to
    DEFAULT_DRAIN_LIMIT upserts/tick, on this dedicated daemon thread, off the
    heartbeat path. It is NOT the bulk consolidation/dream compute the cpu_load
    gate was meant for. Gating it at cpu_load>0.75 STARVED skill formation on any
    steadily-busy box (load>3 on 4 cores → cpu_load≈1.0 → never drained → 0 skills,
    the soak finding). INV-EEL-1 "off-hot-path" is preserved; the per-tick BOUND is
    the resource discipline. cpu_load is read for the log line only (observability),
    never to gate."""
    stop_event.wait(min(interval_s, 15.0))
    try:
        from titan_hcl.utils.system_sensor import get_cpu_load
    except Exception:
        get_cpu_load = None

    def _emit_affective_nudge(signal_type: str, nudge: Any, modulator: str) -> None:
        """Drain-tick wrapper → the shared module-level publisher (§7.A/§7.C)."""
        _publish_affective_nudge(send_queue, name, shm_bank, affective_runtime,
                                 signal_type, nudge, modulator)

    # §7.2 (Phase 2) — the DURABLE twin of the affective nudge. One event, two
    # products: the transient nudge (above) AND, when the signal's already-computed
    # surprise clears the episodic gate, a durable life-episode. Significance = the
    # Nudge.surprise (same currency as Phase 1, the 0.3 gate); felt_impact = the
    # affective net's learned magnitude (how much it moved Titan). Reuses the BUILT
    # recorder via bus.emit_episode_record (TARGETED cognitive_worker, 2s coalesced,
    # drop-safe). Off-hot-path, soft — a failure NEVER affects skill formation/nudge.
    from titan_hcl.logic.episodic_memory import (
        SIGNIFICANCE_THRESHOLD as _EP_SIG_MIN)
    _ep_age_box: dict = {}

    def _episode_epoch() -> int:
        r = _ep_age_box.get("r")
        if r is None and "tried" not in _ep_age_box:
            _ep_age_box["tried"] = True
            try:
                from titan_hcl.logic.consciousness_age_reader import (
                    ConsciousnessAgeReader)
                r = ConsciousnessAgeReader()
                _ep_age_box["r"] = r
            except Exception:
                r = None
        try:
            return int(r.get_age_epochs()) if r is not None else 0
        except Exception:
            return 0

    def _emit_affective_episode(signal_type: str, nudge: Any) -> None:
        """Record the affective signal as an episode when its surprise clears the
        episodic gate. significance = Nudge.surprise; felt_impact = Nudge.magnitude.
        Soft — never raises into the drain (an episode is recoverable, not critical)."""
        if nudge is None or send_queue is None:
            return
        try:
            _surprise = float(getattr(nudge, "surprise", 0.0) or 0.0)
            if _surprise < _EP_SIG_MIN:
                return  # not memorable enough — habituation + the 0.3 gate
            from titan_hcl import bus as _bus_ep
            _bus_ep.emit_episode_record(
                send_queue, "synthesis", signal_type,
                significance=_surprise,
                felt_impact=float(getattr(nudge, "magnitude", 0.0) or 0.0),
                epoch_id=_episode_epoch())
        except Exception as _ep_err:
            logger.debug("[synthesis_worker] affective episode emit failed: %s",
                         _ep_err)

    _last_balance: Optional[float] = None       # §7.C sol_receipt: last balance_sol
    _SOL_DELTA_EPS = 1e-7                        # skip sub-100-lamport float noise
    _last_engagement_ts: Optional[float] = None  # §7.C x_engagement: snapshot cursor
    while not stop_event.is_set():
        try:
            summary = skill_store.drain_score_events()
            if summary.get("drained"):
                load = float(get_cpu_load()) if get_cpu_load is not None else -1.0
                logger.info(
                    "[synthesis_worker] skill-score drain — events=%d cells=%d "
                    "promoted=%d (cpu_load=%.2f)",
                    summary.get("drained", 0), summary.get("cells_touched", 0),
                    summary.get("promoted", 0), load)
                # Affective Grounding Loop §7.A/§7.B — competence-delta nudge from
                # the same drained pass (flag-gated OFF by default; never raises
                # into the drain — a nudge failure must not affect skill formation).
                # Phase B: the AffectiveNudgeRuntime scores the magnitude via the
                # learned net (cold-start → Phase-A formula) AND records the pre-
                # nudge emot snapshot for dream-boundary attribution.
                if (affective_runtime is not None
                        and getattr(affective_runtime.cfg, "enabled", False)
                        and send_queue is not None):
                    try:
                        from titan_hcl.logic.affective_nudge import (
                            SKILL_SCORE_MODULATOR)
                        _n_skill = affective_runtime.observe_drain(
                            int(summary.get("successes", 0)),
                            int(summary.get("failures", 0)),
                            time.time())
                        _emit_affective_nudge(
                            "skill_score", _n_skill, SKILL_SCORE_MODULATOR)
                        _emit_affective_episode("skill_score", _n_skill)
                    except Exception as e:
                        logger.debug(
                            "[synthesis_worker] affective nudge tick failed: %s", e)

            # Affective Grounding Loop §7.C — four broadened EVENT taps
            # (sol_receipt + maker_bond + x_engagement + chain_reuse), run EVERY
            # tick (NOT gated on a skill-score drain — these signals flow
            # independently of the dream-gated skill-score source, which is why the
            # channel was organically inert fleet-wide). Off-hot-path, flag-gated,
            # soft-fail (never affects skill formation).
            if (affective_runtime is not None
                    and getattr(affective_runtime.cfg, "enabled", False)
                    and send_queue is not None and shm_bank is not None):
                try:
                    from titan_hcl.logic.affective_nudge import (
                        SIGNAL_MODULATOR, read_engagement_delta)
                    _ns = shm_bank.read_network_state()
                    _bal = (float(_ns["balance_sol"])
                            if isinstance(_ns, dict)
                            and _ns.get("balance_sol") is not None else None)
                    if _bal is not None:
                        if _last_balance is not None:
                            _delta = _bal - _last_balance
                            if abs(_delta) > _SOL_DELTA_EPS:
                                _now = time.time()
                                # sol_receipt — symmetric (receipt + / spend −).
                                _n_sol = affective_runtime.observe_signal(
                                    "sol_receipt", _delta, _now)
                                _emit_affective_nudge(
                                    "sol_receipt", _n_sol,
                                    SIGNAL_MODULATOR["sol_receipt"])
                                _emit_affective_episode("sol_receipt", _n_sol)
                                # maker_bond — a +receipt whose funding feePayer is
                                # the Maker (ONE metered RPC pair, only on +delta).
                                # §7.D (D.2/D.3): the on-chain receipt is now ONE of
                                # the four verified Maker-presence channels → it
                                # routes through observe_maker_bond (recency-based
                                # existential delta, the SAME coherent maker_bond
                                # scale as the chat/app/TCC taps). The SOL amount
                                # stays sol_receipt's concern; the bond's meaning is
                                # the Maker being PRESENT, not the lamport count.
                                # Live holder ref (heals if phase6 re-wired later).
                                _sol_oracle = (solana_oracle_holder or {}).get("ref")
                                if (_delta > 0.0 and _sol_oracle is not None
                                        and maker_pubkey):
                                    _wallet = str((_ns or {}).get("pubkey") or "")
                                    _fp = (_sol_oracle.latest_funding_feepayer(
                                        _wallet) if _wallet else None)
                                    if _fp and _fp == maker_pubkey:
                                        _n_bond = (affective_runtime
                                                   .observe_maker_bond(_now))
                                        _emit_affective_nudge(
                                            "maker_bond", _n_bond,
                                            SIGNAL_MODULATOR["maker_bond"])
                                        _emit_affective_episode(
                                            "maker_bond", _n_bond)
                        _last_balance = _bal

                    # x_engagement — aggregate engagement delta since last tick
                    # (events_teacher.db, read-only; cursor established on the first
                    # tick so no historical flood). Social attention↑ = + event.
                    if data_dir:
                        _eng_delta, _last_engagement_ts = read_engagement_delta(
                            os.path.join(data_dir, "events_teacher.db"),
                            _last_engagement_ts)
                        if _eng_delta > 0:
                            _n_eng = affective_runtime.observe_signal(
                                "x_engagement", _eng_delta, time.time(),
                                intrinsic_positive=True)
                            _emit_affective_nudge(
                                "x_engagement", _n_eng,
                                SIGNAL_MODULATOR["x_engagement"])
                            _emit_affective_episode("x_engagement", _n_eng)

                    # chain_reuse — OUTER competence-reuse: each agno `skill_delegate`
                    # decision (a learned skill matched → reuse, no re-run) is noted
                    # by the TURN_REASONING_RECORD handler into the runtime; drained
                    # here. This is CHAT-ACTIVE (fires whenever Titan reuses a learned
                    # skill on a turn) — repointed 2026-06-16 from the inner
                    # meta_wisdom.times_reused, which only moves on autonomous
                    # MetaReasoningEngine ticks (~hourly) → too sparse to be a felt
                    # signal. Intrinsically-positive competence-confirmation event.
                    _reuse_n = affective_runtime.drain_chat_reuse()
                    if _reuse_n > 0:
                        _n_reuse = affective_runtime.observe_signal(
                            "chain_reuse", _reuse_n, time.time(),
                            intrinsic_positive=True)
                        _emit_affective_nudge(
                            "chain_reuse", _n_reuse,
                            SIGNAL_MODULATOR["chain_reuse"])
                        _emit_affective_episode("chain_reuse", _n_reuse)
                except Exception as e:
                    logger.debug(
                        "[synthesis_worker] affective event-tap tick failed: %s", e)
        except Exception as e:
            logger.debug("[synthesis_worker] skill-score drain tick failed: %s", e)
        stop_event.wait(interval_s)


def _read_mastery_level_norm(titan_id: str, n_grades: int):
    """P5 — read the emergent `level` from the `mastery_level_state` SHM slot
    (self_learning sole writer; the `dashboard.py:6204` reader pattern) and
    normalize to [0,1]. Returns None if the slot is unpublished (no idle IQL pass
    yet) → the caller falls back to the legacy (level-unaware) judge path."""
    try:
        from titan_hcl.core.state_registry import StateRegistryReader, ensure_shm_root
        from titan_hcl.synthesis.mastery_level import (
            MASTERY_LEVEL_STATE_SPEC, mastery_flat_to_readout,
        )
        reader = StateRegistryReader(MASTERY_LEVEL_STATE_SPEC, ensure_shm_root(titan_id))
        flat = reader.read()
        if flat is None:
            return None
        level = float(mastery_flat_to_readout(flat).get("level", 0.0))
        return max(0.0, min(1.0, level / float(max(1, n_grades))))
    except Exception:  # noqa: BLE001
        return None


def _turn_judge_loop(turn_queue, judge, send_queue, name: str,
                     stop_event: threading.Event, interval_s: float,
                     per_pass_cap: int = 20, *, titan_id: str = "",
                     coadaptive: bool = False, n_grades: int = 10) -> None:
    """§7.B (B.2) — the metered turn-judge daemon. Drains the bounded queue of
    recent NON-verifiable turns (FRESH prompt/response held there by the
    TURN_REASONING_RECORD handler), scores each via the LLM `TurnJudge` (capped per
    pass = the 'metered' trustButVerify tier), and emits
    `SELF_LEARN_REWARD{source:llm_judge}` → the self_learning worker joins it to the
    stashed decision + trains. OFF the recv loop (LLM is network I/O on its own
    thread → no GIL/heartbeat starvation; INV-OML-12 continuous, NOT dream-gated).
    Late user/Maker feedback supersedes via the self_learning corrective-delta. Soft."""
    from titan_hcl.bus import (SELF_LEARN_REWARD, MODEL_QUALITY_FEEDBACK,
                               emit_episode_record)
    # §7.2 (Phase 2) — the `conversation` episode rides the judge: a turn's
    # memorability = its judged reward (NULL at turn-completion → scored here). Lazy
    # epoch reader (cheap SHM), soft.
    _cv_age_box: dict = {}

    def _conv_epoch() -> int:
        r = _cv_age_box.get("r")
        if r is None and "tried" not in _cv_age_box:
            _cv_age_box["tried"] = True
            try:
                from titan_hcl.logic.consciousness_age_reader import (
                    ConsciousnessAgeReader)
                r = ConsciousnessAgeReader()
                _cv_age_box["r"] = r
            except Exception:
                r = None
        try:
            return int(r.get_age_epochs()) if r is not None else 0
        except Exception:
            return 0
    stop_event.wait(min(interval_s, 25.0))   # settle; offset from the recompute pass
    while not stop_event.is_set():
        scored = 0
        # P5 — refresh the emergent level once per pass (cheap SHM read); None when
        # co-adaptive is off OR the slot is unpublished → legacy level-unaware path.
        level_norm = (_read_mastery_level_norm(titan_id, n_grades)
                      if coadaptive else None)
        try:
            # No cpu_load gate (the B1 lesson — gating at load>X STARVED the skill
            # drain on the steadily-busy 2-Titan box). The judge call is NETWORK-
            # bound (Ollama Cloud), releases the GIL, and is bounded to per_pass_cap
            # LLM calls per interval — that cap + the interval ARE the resource
            # discipline (the metered tier), so it never starves on a busy box.
            for _ in range(int(per_pass_cap)):
                if stop_event.is_set():
                    break
                try:
                    item = turn_queue.popleft()
                except IndexError:
                    break
                try:
                    out = judge.score(
                        prompt=item.get("prompt", ""),
                        action=item.get("action", "direct"),
                        response=item.get("response", ""),
                        level_norm=level_norm)
                except Exception:  # noqa: BLE001
                    out = None
                if out is None:
                    continue  # LLM miss → the turn simply stays untrained
                _send(send_queue, SELF_LEARN_REWARD, name, "self_learning", {
                    "parent_tool_call_tx": item.get("reasoning_id", ""),
                    "reward": float(out["reward"]),
                    "goal_class": item.get("goal_class", ""),
                    "source": "llm_judge",
                })
                # B.2 (RFP_load_adaptive_inference_routing §7.B.2) — attribute this
                # quality reward to the CONCRETE model the router served → agno_worker
                # folds it into the router's per-model quality EMA. Targeted, soft.
                _served_model = str(item.get("served_model", "") or "")
                if _served_model:
                    _send(send_queue, MODEL_QUALITY_FEEDBACK, name, "agno_worker", {
                        "served_model": _served_model,
                        "reward": float(out["reward"]),
                    })
                # §7.2 — the `conversation` episode. metric = the judged reward →
                # surprise on cognitive_worker's _SignalBaseline("conversation") (no
                # net — not an affective signal). person_id links it to the
                # PresenceCapture identity; coalesced per-interlocutor. The MAKER is
                # SKIPPED (his felt-recognition = maker_bond + MAKER_PRESENCE_VERIFIED,
                # mirroring PresenceCapture's own Maker-skip). Soft — never stalls the
                # judge; the episode is recoverable, not critical state.
                _cv_uid = str(item.get("user_id", "") or "").strip()
                if _cv_uid and _cv_uid != "anonymous" and not item.get("is_maker"):
                    try:
                        emit_episode_record(
                            send_queue, "synthesis", "conversation",
                            description=f"Conversation with {_cv_uid}",
                            metric=float(out["reward"]),
                            epoch_id=_conv_epoch(),
                            person_id=_cv_uid,
                            coalesce_key=f"conversation:{_cv_uid}")
                    except Exception as _cv_err:  # noqa: BLE001
                        logger.debug("[synthesis_worker] conversation episode "
                                     "emit failed: %s", _cv_err)
                scored += 1
            if scored:
                logger.info("[synthesis_worker] §7.B turn-judge scored %d "
                            "(queue=%d)", scored, len(turn_queue))
        except Exception as e:  # noqa: BLE001
            logger.debug("[synthesis_worker] turn-judge pass failed: %s", e)
        stop_event.wait(interval_s)


def _research_wiki_loop(wiki_queue, engram_store, cgn_bridge, name_fn,
                        stop_event: threading.Event, interval_s: float,
                        reasoning_store=None, life_reader=None,
                        per_pass_cap: int = 8, judge_fn=None, attribution=None,
                        lifetime_epochs: float = 417.0, recall_floor: float = 0.65,
                        mature_at: int = 2, macro_compose_min: int = 2,
                        lint_caps: dict | None = None,
                        dk2_every: int = 20, lint_every: int = 30,
                        procedural_skill_store=None) -> None:
    """DK.1/DK.3/DK.5 (§7.D-knowledge) — the sovereign LLM-Wiki + research-skill +
    librarian-lint daemon. Drains the bounded queue of confirmed research findings
    (held by the RESEARCH_CONCEPT_SEED handler) and per item:
      • **DK.1** (durable only — `tx_hash` present, not volatile): seed/refine a
        declarative `Engram` concept via `seed_research_concept` (stamping the M0
        emergent `created_epoch` so DK.3 can age it).
      • **DK.5** (BOTH classes — the research SKILL survives the data decay):
        reinforce the `(goal_class, source)` recipe; a matured recipe crystallizes
        the `research::{gc}` macro (a→b); further growth RE-VERSIONS it (M5) and
        the macro carries its matured `source` (M6).
    and periodically (queue-idle, throttled):
      • **DK.2** concept-of-concepts survey.
      • **DK.3** wiki-lint (M2 TTL / M3 contradiction / M4 orphan) — the librarian
        rhythm (FC-6 metabolic-gated: throttled + capped + queue-idle).
    OFF the recv loop AND off the writer thread (the LLM name/judge calls are
    network I/O; EngramStore/ReasoningStore writes auto-route to the writer
    @on_writer) — so a slow provider never starves the heartbeat (the synthesis
    crash-loop guard). Continuous, NOT dream-gated (INV-OML-12). Soft — a failure
    never stalls the queue."""
    from titan_hcl.synthesis.research_wiki import (
        seed_research_concept, compose_concept_summaries)
    from titan_hcl.synthesis.wiki_lint import run_wiki_lint
    from titan_hcl.synthesis.goal_class import goal_class as _goal_class_fn
    stop_event.wait(min(interval_s, 20.0))   # settle; offset from other passes

    # M0 — the EMERGENT-epoch reader (consciousness_age.bin::age_epochs, the FAST
    # cognitive tick ~417/hr — NOT life_reader.get_epoch_count() which is the SLOW
    # GreatEpoch, the wrong scale for a 1hr TTL). Process-local, lazy, cold-boot
    # tolerant (0 → grandfather, gates inert). `life_reader` is accepted for
    # back-compat but the epoch source is now the canonical SHM slot.
    _epoch_reader_box: dict = {}

    def _now_epoch() -> int:
        r = _epoch_reader_box.get("r")
        if r is None and "tried" not in _epoch_reader_box:
            _epoch_reader_box["tried"] = True
            try:
                from titan_hcl.logic.consciousness_age_reader import (
                    ConsciousnessAgeReader)
                r = ConsciousnessAgeReader()
                _epoch_reader_box["r"] = r
            except Exception as _ee:  # noqa: BLE001
                logger.debug("[synthesis_worker] epoch reader init failed "
                             "(DK.3 TTL inert): %s", _ee)
                r = None
        if r is None:
            return 0
        try:
            return int(r.get_age_epochs())
        except Exception:  # noqa: BLE001
            return 0
    # DK.2/DK.3 ride a throttle (population surveys, not every tick): run once per
    # _DK2_EVERY / _LINT_EVERY drained passes (× interval_s ≈ 60s), and only when
    # the seed queue is idle so curation never delays primary fact capture. Config-
    # tunable (`[synthesis.research].lint_every` / `dk2_every`) — conservative on
    # mainnet, dialable down on devnet for a faster soak.
    _DK2_EVERY = max(1, int(dk2_every))
    _LINT_EVERY = max(1, int(lint_every))
    _caps = dict(lint_caps or {})
    _pass = 0
    while not stop_event.is_set():
        seeded = 0
        _wiki_drain_t0 = time.monotonic()   # RFP_worker_telemetry §7.B
        _wiki_drained = 0
        try:
            for _ in range(int(per_pass_cap)):
                if stop_event.is_set():
                    break
                try:
                    item = wiki_queue.popleft()
                except IndexError:
                    break
                _wiki_drained += 1
                _content = str(item.get("content", "") or "")
                # DK.1 — durable findings only (volatile items carry no tx_hash →
                # seed_research_concept refuses; explicit guard for clarity).
                try:
                    if str(item.get("tx_hash", "") or "") and not item.get("volatile"):
                        # RFP_titan_research_agent §7.P3 (3c) — for an autonomous-
                        # curiosity item, OVERRIDE name_fn to force the seed onto the
                        # target concept Z, so DK.1 BUMPS Z (refinement) instead of the
                        # LLM librarian minting a SIBLING (which would leave Δ(Z)=0).
                        # research_wiki dedups by the name_fn concept_id
                        # (research_wiki.py:152,163). None on the chat path → normal.
                        _rt = item.get("_research_target") or None
                        _nf = ((lambda c, _t=_rt: (
                                    _t["concept_id"],
                                    _t.get("name") or _t["concept_id"],
                                    _t.get("domain_hint", "") or ""))
                               if _rt else name_fn)
                        cv = seed_research_concept(
                            engram_store=engram_store, cgn_bridge=cgn_bridge,
                            tx_hash=str(item.get("tx_hash", "") or ""),
                            content=_content, name_fn=_nf,
                            domain_hint=str(item.get("domain_hint", "") or ""),
                            felt_coverage=float(item.get("felt_coverage", 0.0) or 0.0),
                            created_epoch=float(_now_epoch()))  # M0 emergent stamp
                        if cv is not None:
                            seeded += 1
                        # Tier-1 skill credit (§1.4 step 6): a durable anchored
                        # refinement of Z (cv not None) IS the success oracle — the
                        # groundedness scalar is dream-lagged, so we credit on the
                        # deterministic seed, not a Δ on the stale scalar. The
                        # ground-concept cell becomes delegatable (closes the dead
                        # autonomous-skill loop). enqueue_score_event is @on_writer →
                        # auto-routes to the writer thread (safe from this daemon).
                        if (cv is not None and _rt is not None
                                and procedural_skill_store is not None
                                and _rt.get("concept_id")):
                            try:
                                _dom = _rt.get("domain_hint", "") or "general"
                                procedural_skill_store.enqueue_score_event(
                                    oracle_id="web_api_oracle",
                                    goal_class=f"ground-concept:{_dom}",
                                    task_shape=str(_rt["concept_id"]),
                                    success=True)
                                logger.info(
                                    "[synthesis_worker] DK.1 curiosity: refined Z=%s "
                                    "→ ground-concept:%s skill credited",
                                    _rt["concept_id"], _dom)
                            except Exception:  # noqa: BLE001
                                logger.warning(
                                    "[synthesis_worker] DK.1 curiosity skill-credit "
                                    "failed (continuing)", exc_info=True)
                except Exception:  # noqa: BLE001
                    # never stall the queue, but DO surface the error (no silent
                    # except — Maker directive 2026-06-15).
                    logger.warning("[synthesis_worker] DK.1 concept seed failed "
                                   "(one bad seed, continuing)", exc_info=True)
                # DK.5 — BOTH classes: reinforce the research SKILL (which source
                # answered this goal-class). Survives the volatile data's decay.
                try:
                    _src = str(item.get("source", "") or "")
                    if reasoning_store is not None and _src and _content:
                        _gc = _goal_class_fn(_content)
                        _cnt, _signal = reasoning_store.record_research_recipe(
                            goal_class=_gc, source=_src, epoch=float(_now_epoch()),
                            mature_at=int(mature_at),
                            macro_compose_min=int(macro_compose_min))
                        if _signal == "initial":
                            # (a)→(b): crystallize the base research::{gc} macro —
                            # an anchored procedural Idea carrying its matured source
                            # (M6), recall-able by goal_class.
                            reasoning_store.write_macro(
                                reasoning_id=f"research::{_gc}", goal_class=_gc,
                                action="research", signature=[], b_i=float(_cnt),
                                c=1.0, time_cost=1.0, use_count=int(_cnt),
                                source=_src)
                            logger.info("[synthesis_worker] DK.5 research-skill "
                                        "matured → crystallized macro research::%s "
                                        "(source=%s, n=%d)", _gc, _src[:40], _cnt)
                        elif _signal == "reversion":
                            # (M5) further recipe growth → mint the SUCCESSOR macro
                            # research::{gc}::v{n+1} (composed_from the prior label,
                            # D.4c mutate-not-update lineage) carrying the matured
                            # source (M6).
                            _prior, _nextv = reasoning_store.research_macro_lineage(_gc)
                            _succ = f"research::{_gc}::v{int(_nextv)}"
                            reasoning_store.write_macro(
                                reasoning_id=_succ, goal_class=_gc,
                                action="research", signature=[], b_i=float(_cnt),
                                c=1.0, time_cost=1.0, use_count=int(_cnt),
                                composed_from=([_prior] if _prior else None),
                                source=_src)
                            logger.info("[synthesis_worker] DK.5 (M5) research-skill "
                                        "re-versioned → %s (from %s, source=%s, n=%d)",
                                        _succ, _prior or "-", _src[:40], _cnt)
                except Exception:  # noqa: BLE001
                    # never stall the queue, but DO surface the error (no silent
                    # except — Maker directive 2026-06-15; this except was hiding
                    # why DK.5 recipes weren't maturing on the chat-confirm feed).
                    logger.warning("[synthesis_worker] DK.5 research-recipe record "
                                   "failed (continuing)", exc_info=True)
            # RFP_worker_telemetry §7.B — attribute the DK research-wiki drain
            # to feature='research' on synthesis (the synthesis-side cost of a
            # chat research turn). Only when the pass actually drained items, so
            # idle 60s passes don't flood op_events.
            if _wiki_drained:
                try:
                    _t = _synth_tel()
                    if _t is not None:
                        _t.record_stage(
                            "dk_wiki_drain",
                            (time.monotonic() - _wiki_drain_t0) * 1000.0,
                            feature="research", drained=int(_wiki_drained),
                            seeded=int(seeded), queue=len(wiki_queue))
                except Exception:  # noqa: BLE001
                    pass
            if seeded:
                logger.info("[synthesis_worker] DK.1 research-wiki seeded %d "
                            "declarative concept(s) (queue=%d)",
                            seeded, len(wiki_queue))
            # DK.2 — concept-of-concepts survey (throttled, queue-idle only).
            _pass += 1
            if _pass % _DK2_EVERY == 0 and not wiki_queue:
                try:
                    n = compose_concept_summaries(
                        engram_store=engram_store, cgn_bridge=cgn_bridge,
                        name_fn=name_fn)
                    if n:
                        logger.info("[synthesis_worker] DK.2 concept-of-concepts "
                                    "composed %d summary concept(s)", n)
                except Exception as _dk2e:  # noqa: BLE001
                    logger.debug("[synthesis_worker] DK.2 survey soft-fail: %s",
                                 _dk2e)
            # DK.3 — wiki-lint (M2 TTL / M3 contradiction / M4 orphan). Throttled +
            # queue-idle (FC-6 metabolic-gate: the population survey rides the idle
            # rhythm, never the primary capture path). Capped per pass. Inert until
            # the emergent-epoch slot is live (now_epochs==0 → M0 grandfather).
            if _pass % _LINT_EVERY == 0 and not wiki_queue:
                try:
                    _ne = _now_epoch()
                    _rc = None
                    if attribution is not None:
                        try:
                            _rc = attribution.recall_counts_map()
                        except Exception:  # noqa: BLE001
                            _rc = None
                    _ls = run_wiki_lint(
                        engram_store=engram_store, now_epochs=int(_ne),
                        lifetime_epochs=float(lifetime_epochs),
                        recall_floor=float(recall_floor),
                        judge_fn=judge_fn, recall_counts=_rc,
                        contradiction_overlap=float(
                            _caps.get("contradiction_overlap", 0.5)),
                        decay_factor=float(_caps.get("decay_factor", 0.5)),
                        max_concepts=int(_caps.get("max_concepts", 200)),
                        max_contradiction_pairs=int(
                            _caps.get("max_contradiction_pairs", 8)),
                        max_orphans=int(_caps.get("max_orphans", 16)))
                    # Always log the pass at INFO (once per cadence ≈30min in prod —
                    # not spammy; the librarian-rhythm heartbeat + GD8 observable).
                    logger.info(
                        "[synthesis_worker] DK.3 wiki-lint pass: scanned=%d stale=%d "
                        "contradiction=%d/%d orphan=%d (now_epochs=%d)",
                        _ls.get("scanned", 0), _ls.get("stale", 0),
                        _ls.get("contradiction", 0),
                        _ls.get("contradiction_pairs_judged", 0),
                        _ls.get("orphan", 0), int(_ne))
                except Exception as _dk3e:  # noqa: BLE001
                    logger.debug("[synthesis_worker] DK.3 wiki-lint soft-fail: %s",
                                 _dk3e)
        except Exception as e:  # noqa: BLE001
            logger.debug("[synthesis_worker] research-wiki pass failed: %s", e)
        stop_event.wait(interval_s)


def _skill_abstraction_loop(skill_store: Any, llm_propose, stop_event: threading.Event,
                            interval_s: float, name: str) -> None:
    """Daemon thread — drain the durable `skill_abstraction_queue` OFF the dream/
    writer thread (dream-hardening 2026-06-10). The dream's miner only ENQUEUES
    recurrent failure clusters; this loop makes the LLM abstraction call HERE
    (off-writer — network I/O, GIL-released, never blocks the heartbeat or the
    dream) then RECORDS the result through the writer (persist + 'done', or
    attempts++/retry/'failed'). Save/resume: the queue is durable + this loop
    resumes from status='pending' on every boot, so a slow/timed-out LLM never
    blocks dreaming and a pending abstraction survives a restart/crash."""
    stop_event.wait(min(interval_s, 20.0))
    while not stop_event.is_set():
        try:
            pending = skill_store.fetch_pending_abstractions()
            for entry in pending:
                if stop_event.is_set():
                    break
                p = entry.get("payload") or {}
                cluster_meta = {
                    "sequence": p.get("sequence"),
                    "occurrence_count": p.get("occurrence_count"),
                    "kind": p.get("kind"),
                    "members_summary": p.get("members_summary"),
                }
                proposal = None
                try:
                    # The LLM call — OFF the writer/dream thread (its whole point).
                    proposal = llm_propose(cluster_meta, p.get("kind"))
                except Exception as e:
                    logger.warning(
                        "[synthesis_worker] abstraction LLM call raised: %s", e)
                skill_id = skill_store.record_abstraction_result(
                    entry["cluster_id"], proposal)
                if skill_id:
                    logger.info(
                        "[synthesis_worker] negative skill abstracted off-hot-path "
                        "→ %s (cluster=%s)", skill_id, entry["cluster_id"])
        except Exception as e:
            logger.debug("[synthesis_worker] abstraction drain tick failed: %s", e)
        stop_event.wait(interval_s)


def _recompute_loop(store: "ActivationStore",
                    bundle_store: "StandingBundleStore",
                    status_writer: "SynthStatusWriter",
                    snapshot_path: str,
                    bundle_snapshot_path: str,
                    spine_exporter_holder: dict,
                    fork_exporter_holder: dict,
                    fork_activation_updater_holder: dict,
                    oracle_exporter_holder: dict,
                    metrics_exporter_holder: dict,
                    tx_index_holder: dict,
                    kuzu_checkpoint_holder: dict,
                    send_queue, name: str,
                    interval_s: float,
                    stop_event: threading.Event,
                    cache_lock: threading.Lock) -> None:
    """Daemon thread — 60s recompute of B_i across activation_state + SHM
    watermark publish + standing-bundle snapshot export (arch §5.2 +
    Phase 2 D-P2-4). Separate from the recv loop so a slow DuckDB COMMIT
    never delays inbound MEMORY_RETRIEVAL_USED / MAINTAIN_BUNDLE handling.

    Per feedback_recv_queue_except_empty_periodic_trap.md: periodic work
    MUST run in its own thread, never inside `except Empty:`.
    """
    # Initial settle so DuckDB and SHM are warm before the first pass.
    stop_event.wait(min(interval_s, 10.0))
    pass_count = 0
    error_count = 0
    while not stop_event.is_set():
        t0 = time.monotonic()
        n_touched = 0
        bundles_exported = 0
        try:
            now = time.time()
            with cache_lock:
                n_touched = store.recompute_and_persist(now)
                items = store.items_tracked()
            # ── BREAK-THE-MONOLITH (2026-06-10) ──────────────────────────────
            # The cross-process snapshot EXPORTS (activation/bundle/spine/fork/
            # oracle/metrics) + the Kuzu WAL checkpoint USED to run inline here —
            # ~34s of GIL-held work per pass that starved the 30s heartbeat thread
            # (Python yields the GIL every ~5ms, but a long GIL-holding C call in
            # an export blocks it) → guardian heartbeat_timeout crash-loop. They
            # are now OFF this hot path, in `_export_loop` (its own daemon thread +
            # cadence, per-step timed). This thread does ONLY the vectorized B_i
            # recompute (above) + the watermark publish (below) — the fast critical
            # path cross-process BridgeRecall freshness gates on. `bundles_exported`
            # stays 0 here; the exporter logs the real count.
            # G13 (AUDIT §5.3): the tx-index FAISS build (embed + add, bounded)
            # runs on its OWN `synthesis-tx-index` daemon thread now — NOT
            # inline here — so a slow embed (the embedder lazy-load is seconds)
            # never delays this watermark publish, which cross-process
            # BridgeRecall consumers gate freshness on.
            status_writer.publish(
                last_consistent_event_ts=now,
                last_recompute_ts=now,
                items_tracked=items,
                recompute_count_increment=1,
            )
            duration_ms = int((time.monotonic() - t0) * 1000)
            _send(send_queue, SYNTHESIS_RECOMPUTE_DONE, name, "all", {
                "items_recomputed": n_touched,
                "items_tracked": items,
                "bundles_exported": bundles_exported,
                "duration_ms": duration_ms,
            })
            pass_count += 1
            if pass_count % 60 == 1:    # ~hourly summary
                logger.info(
                    "[synthesis_worker] recompute pass #%d — items=%d "
                    "touched=%d bundles=%d duration=%dms errors=%d",
                    pass_count, items, n_touched, bundles_exported,
                    duration_ms, error_count)
            # Heartbeat-freeze hunt (2026-06-05): a single slow recompute pass on
            # this thread is a prime suspect for starving the 30s heartbeat. Warn
            # on ANY pass over the threshold (independent of the hourly summary) so
            # a creeping recompute names itself well before it hits 60s.
            if duration_ms > RECOMPUTE_SLOW_WARN_MS:
                logger.warning(
                    "[synthesis_worker] recompute pass #%d SLOW — duration=%dms "
                    "(items=%d touched=%d) — a pass approaching 60s will starve "
                    "the heartbeat → guardian heartbeat_timeout",
                    pass_count, duration_ms, items, n_touched)
        except Exception as exc:
            error_count += 1
            logger.warning(
                "[synthesis_worker] recompute pass error (#%d): %s",
                error_count, exc, exc_info=(error_count % 50 == 1))
        # Sleep for the remaining slice of the interval (compensates for
        # the work just done).
        slept = time.monotonic() - t0
        remaining = max(interval_s - slept, 0.1)
        stop_event.wait(remaining)


class DeferredWiringRegistry:
    """Self-healing bookkeeping for sub-store boot wirings that time out under a
    contended boot (a `submit_sync` DDL on a saturated SynthesisWriter). Each
    wiring is a re-callable closure returning tri-state: True=wired,
    False=transient TimeoutError (retry later), None=permanent failure (drop, no
    retry). A wiring that returns False is retried by `run_deferred()` (driven
    from the export daemon each pass) until it wires — the subsystem comes ONLINE
    mid-session with NO restart — or the bounded attempt cap is hit. `enabled_fn`
    / `max_attempts_fn` are read live each pass (config hot-reload + kill-switch).
    Pure + side-effect-testable (no module state); see
    tests/test_synthesis_boot_deferred_rewire.py.
    """

    def __init__(self, *, enabled_fn, max_attempts_fn, log=None):
        self._pending: dict = {}      # name -> wire_fn (transient, retry)
        self._attempts: dict = {}     # name -> attempts so far
        self._gaveup: set = set()     # names past the attempt cap
        self._finalize: dict = {}     # name -> one-shot finalize hook
        self._enabled_fn = enabled_fn
        self._max_attempts_fn = max_attempts_fn
        self._log = log if log is not None else logger

    def register_finalize(self, name: str, fn) -> None:
        """A one-shot hook re-run after a DEFERRED wire of `name` succeeds
        (idempotent on its own; the boot path calls it inline separately)."""
        self._finalize[name] = fn

    @property
    def pending_names(self) -> set:
        return set(self._pending.keys())

    def attempt(self, name: str, wire_fn, *, deferred: bool) -> bool:
        """Run one wiring closure once; returns True iff it wired."""
        try:
            outcome = wire_fn()
        except TimeoutError:
            outcome = False
        if outcome is True:
            self._pending.pop(name, None)
            if deferred:
                _fin = self._finalize.get(name)
                if _fin is not None:
                    try:
                        _fin()
                    except Exception:  # noqa: BLE001
                        self._log.warning(
                            "[synthesis_worker] deferred finalize for %s failed",
                            name, exc_info=True)
            return True
        if outcome is False:
            self._pending[name] = wire_fn
            return False
        self._pending.pop(name, None)   # None → permanent, no retry
        return False

    def run_deferred(self) -> None:
        """Export-daemon step — retry pending (timed-out) wirings, bounded."""
        if not self._pending:
            return
        if not self._enabled_fn():
            return
        max_att = self._max_attempts_fn()
        for name in list(self._pending.keys()):
            self._attempts[name] = self._attempts.get(name, 0) + 1
            if self._attempts[name] > max_att:
                if name not in self._gaveup:
                    self._gaveup.add(name)
                    self._log.warning(
                        "[synthesis_worker] deferred re-wire GAVE UP on %s after "
                        "%d attempts — subsystem stays degraded until restart",
                        name, max_att)
                self._pending.pop(name, None)
                continue
            if self.attempt(name, self._pending[name], deferred=True):
                self._log.info(
                    "[synthesis_worker] deferred re-wire SUCCEEDED for %s on "
                    "attempt %d — subsystem now ONLINE (no restart)",
                    name, self._attempts[name])


def _writer_diag(store: Any) -> str:
    """The writer's LABELLED op stats, rendered for the export-pass line.

    🚨 **Why this exists.** `SynthesisWriter` has labelled every op since 2026-08-23
    (`_op_stats: label -> [count, total_s, max_s]`), built because *"`max_op` alone told us an op
    took 366 s and could not say WHICH"*. But `[V]` 2026-08-26 **nothing outside `writer.py` ever
    called `stats()`** — its only readers were the queue-FULL and deadline-MISS paths. So the
    instrument that names the culprit could only be read *after* an op had already blown a
    deadline, and `BUG-WRITER-OPS-AVERAGE-10-SECONDS-20260823`'s open question — *"we know one op
    takes 13 s and still cannot name it"* — had no way to be answered on a box that was merely slow.

    ⚠️ **This is a different axis from `breakdown=`, and conflating them wastes a session.**
    `breakdown` times the STEPS OF THE EXPORT PASS (`spine`, `fork`, `oracle`…). This names the
    `@on_writer` METHOD that consumed the single writer thread. A pass can be slow because of either,
    and only having both distinguishes them.

    Soft-fails to `""`: the export pass is load-bearing and this diagnostic is not. An instrument
    that can take down the thing it measures is worse than no instrument.
    """
    try:
        st = store._writer.stats()
        # `rejected` / `abandoned_ran` / `abandoned_skipped` / `timeouts` were computed by
        # stats() and rendered NOWHERE — so "is the bound biting?" and "are ops being
        # abandoned and redone?" had no answer on a merely-slow box, only on one that had
        # already blown a deadline. They are the three numbers that decide
        # BUG-SYNTHESIS-WRITER-QUEUE-STARVATION and BUG-SPINE-EXPORT, whose closing
        # conditions are both live-only reads of this very line. Printing a number that is
        # already being computed is the cheapest observability there is.
        # Rendered only when non-zero: a line of permanent `rej0 ab0 to0` trains the reader
        # to skip it, and then it is decoration.
        _pressure = ""
        for _k, _tag in (("rejected", "rej"), ("abandoned_ran", "ab_ran"),
                         ("abandoned_skipped", "ab_skip"), ("timeouts", "to")):
            _v = st.get(_k, 0) or 0
            if _v:
                _pressure += " %s=%s" % (_tag, _v)
        _lanes = ""
        if st.get("depth_bulk") or st.get("depth_interactive"):
            _lanes = " lanes=i%s/b%s" % (st.get("depth_interactive", "?"),
                                         st.get("depth_bulk", "?"))
        return (" writer=depth%s/peak%s mean_op=%.0fms max_op=%.1fs"
                "%s%s top_total=[%s] top_max=[%s]" % (
                    st.get("depth", "?"), st.get("peak_depth", "?"),
                    float(st.get("service_mean_ms", 0.0) or 0.0),
                    float(st.get("service_max_s", 0.0) or 0.0),
                    _lanes, _pressure,
                    st.get("top_by_total", "-"), st.get("top_by_max", "-")))
    except Exception:  # noqa: BLE001 — never let the diagnostic break the pass
        return ""


def _export_loop(store: "ActivationStore",
                 bundle_store: "StandingBundleStore",
                 snapshot_path: str,
                 bundle_snapshot_path: str,
                 spine_exporter_holder: dict,
                 fork_exporter_holder: dict,
                 fork_activation_updater_holder: dict,
                 oracle_exporter_holder: dict,
                 metrics_exporter_holder: dict,
                 kuzu_checkpoint_holder: dict,
                 deferred_wire_holder: dict,
                 send_queue, name: str,
                 interval_s: float,
                 stop_event: threading.Event,
                 cache_lock) -> None:
    """Daemon thread — cross-process snapshot exports + Kuzu checkpoint, run OFF
    the recompute/heartbeat-critical path (break-the-monolith, 2026-06-10).

    These USED to run inline in `_recompute_loop`, making one pass ~34s of GIL-held
    work that starved the 30s heartbeat thread → guardian heartbeat_timeout
    crash-loop under load. Moving them here keeps the recompute thread (watermark
    publish) fast. Each step is INDIVIDUALLY timed + soft-failing; the breakdown is
    logged (always on a slow pass, else hourly) so a single long GIL-holding export
    NAMES ITSELF — the instrumentation that tells us if any one step must be further
    chunked. Own cadence so a slow export never delays the recompute watermark.
    Only the activation snapshot needs `cache_lock` (it reads the activation cache);
    the rest have their own internal locks / are independent."""
    stop_event.wait(min(interval_s, 12.0))   # settle + offset from the recompute pass
    pass_count = 0
    # RFP_synthesis_agno_hot_path_optimization P2a — throttle the spine export.
    # Its full-history json.dump is CPU-bound (~9s, telemetry T3 2026-06-16) and
    # HOLDS THE GIL → starves the recompute/heartbeat thread even from this
    # separate export thread (the historical ~34s/pass flap mode). The spine
    # snapshot is an eventually-consistent cross-process READ cache, so a longer
    # cadence is safe. Export at most every `synthesis.spine_export.min_interval_s`
    # (config-homed, default = max(interval_s*4, 240s)); the other exports keep
    # the ~interval_s cadence. INV-OPT-4 kill-switch: `synthesis.spine_export
    # .throttle_enabled=false` exports every pass (pre-P2a cadence). Both keys are ALSO the A/B
    # lever for the P2b GIL-coupling load test (set the interval high to suppress
    # the spine export and watch whether the enrichment cold-read stall follows).
    # P2b (follow-on, CONTINGENT on that test) will dirty-gate + incrementalize.
    _spine_default_interval_s = max(interval_s * 4.0, 240.0)
    _spine_last_export = 0.0   # monotonic ts of the last spine export (0 = force first)

    def _spine_throttle_cfg() -> tuple[bool, float]:
        """Per-pass config read (hot-reload + A/B lever). Soft-fails to the
        default cadence so a config glitch never freezes the export thread."""
        try:
            _se = (get_params("synthesis") or {}).get("spine_export", {}) or {}
            _en = bool(_se.get("throttle_enabled", True))
            _iv = float(_se.get("min_interval_s", _spine_default_interval_s))
            return _en, max(_iv, 0.0)
        except Exception:  # noqa: BLE001
            return True, _spine_default_interval_s
    while not stop_event.is_set():
        t0 = time.monotonic()
        timings: dict[str, int] = {}
        bundles = 0

        def _timed(label, fn):
            _s = time.monotonic()
            try:
                # INV-Syn-32 — every export step is BULK. Not a property of the
                # store methods it calls (the same method is interactive when
                # chat calls it), but of THIS caller: the export pass is
                # periodic and self-correcting, so shedding one cycle is safe
                # and is exactly what keeps it from starving boot wiring and
                # the nightly fork GC (D-SPEC-172).
                with bulk_lane():
                    return fn()
            except WriterQueueFull as _e:
                # Deferred, not failed — and said out loud. A silently skipped
                # maintenance pass is the invisible-stall class this whole arc
                # exists to close; DEBUG would hide it exactly as before.
                logger.info(
                    "[synthesis_worker] export step %s DEFERRED to the next "
                    "cycle — writer above the BULK watermark: %s", label, _e)
            except Exception as _e:   # per-step soft-fail (matches the old inline guards)
                logger.debug("[synthesis_worker] export step %s failed: %s", label, _e)
            finally:
                _dur = (time.monotonic() - _s) * 1000.0
                timings[label] = int(_dur)
                # RFP_worker_telemetry §7.B — persist each export step (spine
                # export was the GIL-yield flap culprit) under feature='export'.
                try:
                    _t = _synth_tel()
                    if _t is not None:
                        _t.record_stage("export:" + label, _dur, feature="export")
                except Exception:  # noqa: BLE001
                    pass

        # Activation snapshot — the only step that reads the activation cache.
        with cache_lock:
            _timed("activation", lambda: store.export_snapshot(snapshot_path))

        def _bundle():
            nonlocal bundles
            bundles = bundle_store.export_snapshot(bundle_snapshot_path) or 0
        _timed("bundle", _bundle)                                  # own internal lock
        # P2a throttle — spine export only every spine_export_min_interval_s (the
        # 9s GIL-held json.dump is the heartbeat-starvation risk; skip it on the
        # other passes). First pass (_spine_last_export==0) always exports.
        # Throttle disabled (kill-switch) → export every pass.
        _throttle_on, _spine_min_interval_s = _spine_throttle_cfg()
        _now_spine = time.monotonic()
        if (not _throttle_on) or (_now_spine - _spine_last_export >= _spine_min_interval_s):
            _timed("spine", lambda: spine_exporter_holder["fn"]())  # Engram spine → JSON
            _spine_last_export = _now_spine
        _timed("fork_activation", lambda: fork_activation_updater_holder["fn"]())
        _timed("fork", lambda: fork_exporter_holder["fn"]())
        _timed("oracle", lambda: oracle_exporter_holder["fn"]())
        _timed("metrics", lambda: metrics_exporter_holder["fn"]())
        _timed("kuzu_checkpoint", lambda: kuzu_checkpoint_holder["fn"]())
        # Self-healing: retry any boot wirings that timed out (bounded; no-op
        # once none pending). Off the recompute/heartbeat path like the exports.
        _timed("deferred_wire", lambda: deferred_wire_holder["fn"]())

        total_ms = int((time.monotonic() - t0) * 1000)
        pass_count += 1
        # Per-step breakdown names the dominant GIL-holder (the diagnostic we need).
        if total_ms > RECOMPUTE_SLOW_WARN_MS or pass_count % 60 == 1:
            lvl = logger.warning if total_ms > RECOMPUTE_SLOW_WARN_MS else logger.info
            lvl("[synthesis_worker] export pass #%d total=%dms bundles=%d breakdown=%s"
                "%s (OFF hot path)", pass_count, total_ms, bundles, timings,
                _writer_diag(store))
        slept = time.monotonic() - t0
        stop_event.wait(max(interval_s - slept, 0.1))


@with_error_envelope(module_name="synthesis", subsystem="entry", severity=_phase11_sev.FATAL)
def synthesis_worker_main(recv_queue, send_queue, name: str,
                          config: dict) -> None:
    """L2 module entry — Guardian supervised.

    Boot sequence:
      1. Resolve titan_id; construct ActivationStore (DuckDB
         activation_state) + SynthStatusWriter (synth_status.bin SHM) +
         PlugRegistry (empty in Phase 1).
      2. Start heartbeat thread (30s) + recompute thread (60s).
      3. Phase 11 §11.I.2 — transition SHM slot starting→booted (no MODULE_READY emit).
      4. Main loop: drain recv_queue, route MEMORY_RETRIEVAL_USED to
         store.record_access (INV-Syn-5), handle MODULE_SHUTDOWN.
    """
    # Phase 11 §11.I.5 (Chunk 11N) — readiness flag reset per entry.
    global _WORKER_READY
    _WORKER_READY = False

    # RFP_worker_telemetry §7.C/C3 — record this boot FIRST (before the flusher's
    # first 30s memory-sample) so prev-run uptime + downtime are derived from the
    # PRIOR run's marks, not this one. Correlates a stall→DISABLE→restart.
    try:
        _boot_tel = _synth_tel()
        if _boot_tel is not None:
            _boot_tel.record_boot("synthesis_boot")
    except Exception:  # noqa: BLE001
        pass

    from titan_hcl.core.state_registry import resolve_titan_id

    titan_id = resolve_titan_id(
        (config or {}).get("titan_id") if config else None)

    # ── G10 / INV-Syn-13 — live SOL balance reader for the metabolic gate ──
    # ShmReaderBank reads network_state.bin (kernel monitor_tick = G21 single
    # writer) via SeqLock/PROT_READ — a pure SHM read, NOT a DuckDB/Kuzu/FAISS
    # handle op, so it deliberately does NOT route through db_writer (Option C
    # serializes only the non-thread-safe native handles; the SHM reader is
    # safe from any thread). NOT hand-rolled offsets (feedback_never_hand_roll_
    # shm_reads_use_shmreaderbank) and NOT bus/RPC (G18/G19). __init__ does lazy
    # mmap attach (no SHM touched at construction), so this is cheap + cold-slot
    # safe. None bank → the gate uses balance_sol_baseline.
    _shm_bank = None
    try:
        from titan_hcl.api.shm_reader_bank import ShmReaderBank
        _shm_bank = ShmReaderBank(titan_id)
    except Exception as _bank_err:  # noqa: BLE001
        logger.warning(
            "[synthesis_worker] ShmReaderBank init failed — INV-Syn-13 gate "
            "uses balance_sol_baseline (no live balance): %s", _bank_err)

    # ── Phase 11 §11.I.5 / Chunk 11N — SHM state-slot writer (G21 per worker) ──
    # Constructed BEFORE the slow DuckDB + Kuzu + EngineRecall init so the
    # slot publishes state="starting" immediately. The heartbeat thread
    # (started below) calls state_writer.heartbeat() every 30s so
    # guardian_hcl's SHM-staleness detector doesn't kill the worker mid-boot.
    _state_writer = None
    try:
        from titan_hcl.core.module_state import (
            BootPriority,
            ModuleStateWriter,
        )
        _state_writer = ModuleStateWriter(
            module_name="synthesis",
            layer="L2",
            boot_priority=BootPriority.OPTIONAL_POST_BOOT,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[synthesis_worker] Phase 11 ModuleStateWriter init failed "
            "(continuing on legacy path): %s", _sw_err)

    # ── Liveness BEFORE the heavy init (root-cause fix 2026-06-04) ──────────
    # Start the heartbeat thread NOW — before the boot-critical duckdb.connect +
    # schema/load below — and let it emit the SHM heartbeat DURING boot (bounded
    # by BOOT_HEARTBEAT_GRACE_S). Previously the hb thread started AFTER the
    # connect, and the SHM heartbeat was suppressed until _WORKER_READY (end of
    # boot), so a slow boot under a respawn cascade (box CPU/I/O starved) emitted
    # no SHM heartbeat → guardian false-detected the alive-but-still-booting
    # worker as CRASHED (shm_pid_dead) and killed it mid-init. State stays
    # starting/booted (heartbeat() preserves state); readiness is still
    # probe-gated (state→running only via the recv-loop probe, post-_WORKER_READY),
    # so nothing routes work early. SPEC-aligned: §11.I.2 (state machine
    # unchanged) + §11.I.7 (staleness-supervision is a RUNNING-state concern).
    stop_event = threading.Event()
    _boot_hb_deadline = time.monotonic() + BOOT_HEARTBEAT_GRACE_S
    hb_thread = threading.Thread(
        target=_heartbeat_loop,
        args=(send_queue, name, stop_event, _state_writer, _boot_hb_deadline),
        daemon=True, name=f"synthesis-hb-{name}")
    hb_thread.start()

    # DuckDB path — synthesis_worker owns its OWN file (not titan_memory.duckdb)
    # per G21 / INV-Syn-3 to avoid the cross-worker R/W lock conflict
    # (DuckDB v0.8+ rejects two R/W connections to one file across
    # processes). `memory_db_path` config key is honored if explicitly
    # set (for tests / migrations), else defaults to data/synthesis.duckdb.
    db_path = (config or {}).get("memory_db_path") or os.path.join(
        "data", "synthesis.duckdb")

    interval_s = float((config or {}).get("recompute_interval_s",
                                          RECOMPUTE_INTERVAL_S))

    logger.info(
        "[synthesis_worker] booting — titan_id=%s name=%s db=%s "
        "recompute_interval=%.1fs (D-SPEC-123 / SPEC §25)",
        titan_id, name, db_path, interval_s)

    # ── The single persistence-writer thread (Option C; AUDIT 2026-06-02).
    # Born BEFORE ActivationStore (which submits its boot DDL/load through it)
    # and BEFORE rc_thread/recv/dream threads start, so every native-handle op
    # in the worker — DuckDB, Kuzu spine, FAISS — is serialized on this one
    # thread. Realizes the sole-writer invariant at the THREAD level (G21);
    # concurrent .execute() is impossible by construction → no SIGSEGV, and no
    # locks → no lock-ordering deadlock. NOT the OuterMemoryWriter (`writer`
    # below, bus-only) — this is the DB/Kuzu/FAISS invoker.
    db_writer = SynthesisWriter(name=name).start()

    # Construct sole-writer surfaces (G21 / INV-Syn-3).
    store = ActivationStore(db_path, writer=db_writer)
    status_writer = SynthStatusWriter(titan_id)
    registry = PlugRegistry()

    # §7.E.0 — per-Engram citation attribution: the membership reverse-index +
    # the live `fluent` axis feed + §7.E's `(axes_at_recall, cited?)` reward log.
    # Shares ActivationStore's ONE guarded conn (store._conn) + the sole writer
    # (G21 / INV-Syn-28). Soft: a schema-DDL failure disables attribution for the
    # session; synthesis is otherwise unaffected. In scope from here for the
    # ConsolidationPass injection AND the KNOWLEDGE_MOMENT handler below.
    from titan_hcl.synthesis.recall_attribution import RecallAttribution
    recall_attribution: Optional[RecallAttribution] = RecallAttribution(
        store._conn, db_writer)
    if not recall_attribution.ensure_schema():
        recall_attribution = None

    # Inner↔Outer Felt-Teaching Bridge (RFP_inner_outer_felt_teaching_bridge) —
    # shares ActivationStore's ONE guarded conn (store._conn) + the sole writer
    # (db_writer), like recall_attribution. Owns the §7.1 decompose cache
    # (engram_objects) + the §7.2 event-sourced CGN grounded-set
    # (cgn_grounded_objects). In scope from here for the ConsolidationPass injection
    # AND the CGN_CONCEPT_GROUNDED handler below. Soft → None (synthesis unaffected).
    from titan_hcl.synthesis.felt_bridge import FeltBridge
    felt_bridge: Optional[FeltBridge] = FeltBridge(store._conn, db_writer)
    if not felt_bridge.ensure_schema():
        felt_bridge = None

    # RFP_verifiable_autobiographical_presence_memory §7.A — PresenceCapture: the
    # sole-writer recorder of autobiographical presence atoms (episodic TX +
    # person_interactions row). Shares ActivationStore's ONE guarded conn +
    # db_writer (G21 / INV-Syn-3, like recall_attribution/felt_bridge). Its own
    # OuterMemoryWriter (cheap; send_queue+src) anchors the episodic TX; a
    # ConsciousnessAgeReader supplies the Titan-time key. Fed by the
    # MAKER_PRESENCE_VERIFIED + PERSON_TURN_PRESENCE handlers below. Soft → None.
    presence_capture = None
    try:
        from titan_hcl.synthesis.presence_capture import PresenceCapture
        from titan_hcl.synthesis.outer_memory_writer import OuterMemoryWriter as _OMW
        from titan_hcl.logic.consciousness_age_reader import ConsciousnessAgeReader
        _pc = PresenceCapture(
            store._conn, db_writer,
            omw_writer=_OMW(send_queue=send_queue, src="presence_capture"),
            age_reader=ConsciousnessAgeReader())
        presence_capture = _pc if _pc.ensure_schema() else None
    except Exception as _pc_e:  # noqa: BLE001 — capture disabled, synthesis unaffected
        logger.warning("[synthesis_worker] PresenceCapture init failed (%s) — "
                       "presence capture disabled this session", _pc_e)

    # RFP_verifiable_autobiographical_presence_memory §7.B — PresenceRollup: at each
    # dream-boundary consolidation, fold the current cycle's person_interactions atoms
    # into presence_cycle_rollup (derived index; raw atoms retained). Shares store._conn
    # + db_writer (G21). Hooked into the dream sequence after consolidation_pass.run().
    presence_rollup = None
    try:
        from titan_hcl.synthesis.presence_rollup import PresenceRollup
        _pr = PresenceRollup(store._conn, db_writer)
        presence_rollup = _pr if _pr.ensure_schema() else None
    except Exception as _pr_e:  # noqa: BLE001 — rollup disabled, synthesis unaffected
        logger.warning("[synthesis_worker] PresenceRollup init failed (%s) — "
                       "presence rollup disabled this session", _pr_e)

    # RFP_verifiable_autobiographical_presence_memory §7.C — AutobiographySeal: on
    # CYCLE_CLOSED (soul_diary's trough latch), final-fold + Merkle-root the closed
    # cycle + emit a presence_seal fork-main TX (idempotent, local block). Its own
    # OuterMemoryWriter (cheap; send_queue+src) like presence_capture; shares
    # store._conn + db_writer (G21) and the presence_rollup for the end-bounded fold.
    # CHAINED-tracking flips on TIMECHAIN_SEALED{fork=main}. Soft → None.
    autobiography_seal = None
    if presence_rollup is not None:
        try:
            from titan_hcl.synthesis.autobiography_seal import AutobiographySeal
            from titan_hcl.synthesis.outer_memory_writer import OuterMemoryWriter as _OMW_SEAL
            autobiography_seal = AutobiographySeal(
                store._conn, db_writer, presence_rollup,
                _OMW_SEAL(send_queue=send_queue, src="autobiography_seal"))
        except Exception as _as_e:  # noqa: BLE001 — seal disabled, synthesis unaffected
            logger.warning("[synthesis_worker] AutobiographySeal init failed (%s) — "
                           "presence seal disabled this session", _as_e)

    # Phase 2 D-P2-4 standing-bundle store — sole writer of
    # data/synthesis.duckdb / association_bundles. CONN-2 FOLD (AUDIT §5.2):
    # shares ActivationStore's ONE guarded connection (store._conn) rather than
    # opening its own duckdb.connect to the same file — two Connection objects
    # mutating one file's WAL/buffer-manager from two threads was a confirmed
    # corruption path. All writes route through db_writer.
    standing_cfg = (config or {}).get("standing") or {}
    ring_size = int(standing_cfg.get(
        "user_bundle_max_txs", DEFAULT_RING_SIZE))
    max_entities = int(standing_cfg.get(
        "user_bundle_max_users", DEFAULT_MAX_ENTITIES))
    bundle_store = StandingBundleStore(
        db_path, ring_size=ring_size, max_entities=max_entities,
        conn=store._conn, writer=db_writer)

    # Cross-process activation snapshot file — sits next to synthesis.duckdb
    # in the same data_dir. Readers consume via plain JSON read.
    snapshot_path = os.path.join(
        os.path.dirname(db_path) or ".", ACTIVATION_SNAPSHOT_NAME)
    bundle_snapshot_path = os.path.join(
        os.path.dirname(db_path) or ".", BUNDLE_SNAPSHOT_NAME)
    # Phase 4 FU-1 — Kuzu Concept-spine cross-process read surface.
    spine_snapshot_path = os.path.join(
        os.path.dirname(db_path) or ".", SPINE_SNAPSHOT_NAME)
    # Phase 5 §P5.I — hypothesis-forks cross-process read surface.
    forks_snapshot_path = os.path.join(
        os.path.dirname(db_path) or ".", FORKS_SNAPSHOT_NAME)

    # Lock around the in-mem activation cache for the recv-loop ↔
    # recompute-loop interleave. record_access is cheap; the lock holds
    # only for the mutation itself, never around bus I/O. The
    # StandingBundleStore has its own internal lock so its hot path
    # doesn't contend with activation recompute.
    cache_lock = threading.Lock()

    # (stop_event + the heartbeat thread are now started EARLIER — before the
    # heavy duckdb init above — so liveness covers the boot-critical connect.
    # See the "Liveness BEFORE the heavy init" block near the top of boot.)

    # Phase 4 FU-1 — spine exporter holder (late-bound). Default is a
    # no-op so the recompute loop fires safely before the EngramStore is
    # ready. The consolidation wiring below sets the real exporter.
    spine_exporter_holder: dict = {"fn": lambda: None}
    # Phase 5 §P5.I — forks exporter + activation updater holders
    # (same late-bound pattern; HypothesisForkStore wires real callables
    # once it has been constructed; both default to no-op).
    fork_exporter_holder: dict = {"fn": lambda: None}
    fork_activation_updater_holder: dict = {"fn": lambda: None}
    # Phase 6 §P6.K — oracle snapshot exporter holder (same late-bound
    # pattern; Phase 6 wiring sets the real exporter callable once
    # OracleRouter/SpendStore/GateConfig are ready).
    oracle_exporter_holder: dict = {"fn": lambda: None}
    # Phase 10 §P10.B — metrics snapshot exporter holder (late-bound; set to
    # MetricsAggregator.export once the meter + aggregator are constructed).
    metrics_exporter_holder: dict = {"fn": lambda: None}
    # Operator-closure Phase A2 — tx_hash-index incremental builder holder
    # (late-bound; set once the SynthesisVectorStore + TxIndexBuilder are wired
    # below). Default no-op so the recompute loop fires safely before wiring.
    tx_index_holder: dict = {"fn": lambda: None}
    # WAL-hygiene (bugfix 2026-06-05) — periodic Kuzu spine checkpoint holder
    # (late-bound; set after the spine graph opens). Bounds the synthesis_spine
    # WAL so its replay-on-open can never grow into the OOM-loop danger zone.
    kuzu_checkpoint_holder: dict = {"fn": lambda: None}

    # ── Boot-wiring self-healing (deferred re-wire) ─────────────────────
    # A sub-store whose boot wiring times out (a `submit_sync` DDL under a
    # saturated writer during a contended boot — the OracleSpendStore /
    # HypothesisForkStore / ActrBufferStore constructors) USED to disable
    # its subsystem for the whole session with no retry. Now the wiring is a
    # re-callable closure that, on a `TimeoutError`, registers here; the
    # export daemon retries it (bounded) each pass until the writer drains and
    # it wires — the subsystem comes ONLINE mid-session with NO restart. A
    # genuine (non-timeout) wiring bug still fails fast to the degrade path.
    # deferred_wire_holder is driven from the existing _export_loop holder
    # pattern (no new thread). Kill-switch + attempt cap are config-homed
    # (`synthesis.boot_wiring.deferred_rewire_enabled` / `.max_deferred_attempts`).
    deferred_wire_holder: dict = {"fn": lambda: None}
    # solana_oracle is captured by the skill-score drain loop at boot; route it
    # via a holder so a deferred phase6 re-wire heals the drain loop's feePayer
    # lookup too (INV-Syn-13 / §7.C maker_bond) without a restart.
    solana_oracle_holder: dict = {"ref": None}

    def _boot_wiring_cfg() -> tuple:
        """Per-call config read (hot-reload). Soft-fails to (enabled, 15)."""
        try:
            _bw = (get_params("synthesis") or {}).get("boot_wiring", {}) or {}
            return (bool(_bw.get("deferred_rewire_enabled", True)),
                    int(_bw.get("max_deferred_attempts", 15)))
        except Exception:  # noqa: BLE001
            return (True, 15)

    _deferred = DeferredWiringRegistry(
        enabled_fn=lambda: _boot_wiring_cfg()[0],
        max_attempts_fn=lambda: _boot_wiring_cfg()[1])
    deferred_wire_holder["fn"] = _deferred.run_deferred

    # Operator-closure Phase A — ONE shared embedder for the whole worker (the
    # tx_hash FAISS store, EngineRecall's query embed, the consolidation cosine
    # path, AND skill_store). Routed to the fleet-standard llama.cpp embedder
    # singleton (Phase 13 §3J.1) so only a single ~197 MB model is resident — this
    # is the RSS fix: fastembed/onnxruntime's CPU arena never returned memory to
    # the OS and drove the bulk backfill to ~5 GB (feedback_eager_init_needs_rss_
    # root_cause_first). llama.cpp is flat. Lazy-loads on first embed, never at boot.
    _data_dir_sw = os.path.dirname(db_path) or "."

    def _ensure_embed_model():
        from titan_hcl.utils.text_embedder import get_text_embedder
        return get_text_embedder()

    def _shared_embedder(text: str):
        try:
            import numpy as np
            # Singleton returns an L2-normalized 1-D vector already.
            return np.asarray(_ensure_embed_model().encode(text), dtype=np.float32)
        except Exception as e:
            logger.debug("[synthesis_worker] shared_embedder failed: %s", e)
            return None

    def _shared_batch_embedder(texts: list):
        # ONE embed call for the whole list — far faster + lighter than N single
        # calls (the per-tick tx-index path embeds in bulk). Singleton normalizes.
        try:
            import numpy as np
            vecs = np.asarray(_ensure_embed_model().encode(list(texts)),
                              dtype=np.float32)
            return [vecs[i] for i in range(vecs.shape[0])]
        except Exception as e:
            logger.debug("[synthesis_worker] batch_embedder failed: %s", e)
            return None

    # Operator-closure Phase A2 — the tx_hash-native FAISS store (sole writer,
    # G21). Binds outer-memory vectors to the chain by the canonical block_hash
    # (arch §3.6 / INV-15). Serves as the in-process faiss_reader for this
    # worker's EngineRecall (so SEARCH finally returns hits) + the by-tx_hash
    # vector source for ConsolidationPass clustering (W4).
    synth_vector_store = None
    try:
        from titan_hcl.synthesis.synthesis_vector_index import SynthesisVectorStore
        synth_vector_store = SynthesisVectorStore(
            data_dir=_data_dir_sw, embedder=_shared_embedder,
            batch_embedder=_shared_batch_embedder, writer=db_writer)
        logger.info(
            "[synthesis_worker] tx_hash FAISS store ready (forks=%s) — "
            "binding outer memory to the chain spine (INV-15)",
            list(synth_vector_store.stats().keys()))
    except Exception as exc:
        logger.warning(
            "[synthesis_worker] tx_hash FAISS store wiring failed: %s — "
            "SEARCH stays cold (recall falls back to FORK_READ/CROSS_REF)", exc)
        synth_vector_store = None

    rc_thread = threading.Thread(
        target=_recompute_loop,
        args=(store, bundle_store, status_writer, snapshot_path,
              bundle_snapshot_path, spine_exporter_holder,
              fork_exporter_holder, fork_activation_updater_holder,
              oracle_exporter_holder, metrics_exporter_holder,
              tx_index_holder, kuzu_checkpoint_holder,
              send_queue, name,
              interval_s, stop_event, cache_lock),
        daemon=True, name=f"synthesis-recompute-{name}")
    rc_thread.start()

    # BREAK-THE-MONOLITH (2026-06-10): the cross-process snapshot exports + Kuzu
    # WAL checkpoint run on their OWN daemon thread, OFF the recompute/heartbeat-
    # critical path (they were ~34s of inline GIL-held work that starved the
    # heartbeat → crash-loop). Per-step timed so the dominant GIL-holder names itself.
    export_thread = threading.Thread(
        target=_export_loop,
        args=(store, bundle_store, snapshot_path, bundle_snapshot_path,
              spine_exporter_holder, fork_exporter_holder,
              fork_activation_updater_holder, oracle_exporter_holder,
              metrics_exporter_holder, kuzu_checkpoint_holder,
              deferred_wire_holder,
              send_queue, name, interval_s, stop_event, cache_lock),
        daemon=True, name=f"synthesis-export-{name}")
    export_thread.start()

    # G13 — tx-index FAISS build runs on its OWN daemon thread (off the
    # recompute/watermark thread). No-op until the builder wires the holder
    # below; FAISS writes route through the SynthesisWriter (Option C).
    tx_index_thread = threading.Thread(
        target=_tx_index_loop,
        args=(tx_index_holder, stop_event, interval_s, name),
        daemon=True, name=f"synthesis-tx-index-{name}")
    tx_index_thread.start()

    # Phase 4 §P4.A/§P4.H — synthesis spine Kuzu graph (G21 sole writer
    # per INV-Syn-7). Uses its OWN Kuzu file `data/synthesis_spine.kuzu`
    # — distinct from `data/knowledge_graph.kuzu` which memory_worker
    # owns in RW for Person/Topic/Trinity entities. Sharing one Kuzu
    # file across two RW processes triggers Kuzu's exclusive-write-lock
    # rejection (same class of cross-process conflict the Phase 1 lesson
    # 1 solved for DuckDB by giving synthesis_worker its own .duckdb).
    # Cross-process readers open this file with read_only=True (api
    # process for /v6/synthesis/engrams/* — Kuzu 0.11 supports
    # concurrent read-only opens against an active writer).
    kuzu_graph_obj: Optional[Any] = None
    try:
        from titan_hcl.core.direct_memory import TitanKnowledgeGraph
        kuzu_graph_obj = TitanKnowledgeGraph(
            os.path.join(os.path.dirname(db_path) or ".", "synthesis_spine.kuzu"),
        )
        # WAL hygiene (bugfix 2026-06-05) — a Guardian-supervised module is
        # KILLED, never cleanly closed, so the Kuzu WAL only ever GROWS across
        # boots and is replayed in full on every open. Once that replay cost
        # crosses synthesis's RSS cap the module OOM-loops *before* it can ever
        # checkpoint → dirty WAL forever (T2 2026-06-05: 632 KB WAL → +420 MB
        # per boot → DISABLED). Checkpoint once at boot to clear the prior
        # session's + the schema-DDL WAL immediately, then bound it periodically
        # in the recompute loop (see kuzu_checkpoint_holder below).
        _boot_wal = kuzu_graph_obj.wal_size_mb()
        if kuzu_graph_obj.checkpoint():
            logger.info(
                "[synthesis_worker] Kuzu spine boot checkpoint — WAL %.1fMB → cleared",
                _boot_wal)
        # §7.P3a — the SELF hub lives on the synthesis spine ONLY (G21/INV-Syn-7:
        # Kuzu spine writes are synthesis-owned). Ensure the singleton + backfill
        # links to existing domain="self" engrams/skills HERE — single-threaded
        # boot, before the SynthesisWriter thread starts — NOT in the generic
        # TitanKnowledgeGraph.__init__ (which also runs in the memory worker; spine
        # DATA writes must not happen there). Idempotent; soft within this try.
        kuzu_graph_obj.spine_ensure_self_node()
        _self_links = kuzu_graph_obj.spine_backfill_self_links()
        logger.info("[synthesis_worker] SELF hub ready — %d engram(s) + %d skill(s) "
                    "linked (§7.P3a)", _self_links.get("engrams", 0),
                    _self_links.get("skills", 0))
    except Exception as exc:
        logger.warning(
            "[synthesis_worker] Kuzu spine graph open failed: %s — spine "
            "recall + consolidation will degrade to no-op",
            exc,
        )

    # Bound the spine WAL during a long-running session: each recompute tick,
    # checkpoint when the WAL crosses a low threshold OR every ~30 passes, so it
    # can never accumulate back to the OOM-loop danger zone. Default no-op until
    # wired here (kuzu_graph_obj may be None on open failure). G21 sole-writer
    # (INV-Syn-7) — safe to checkpoint from the recompute thread.
    if kuzu_graph_obj is not None:
        _kuzu_ckpt_state = {"pass": 0}

        def _kuzu_checkpoint_tick() -> None:
            try:
                _kuzu_ckpt_state["pass"] += 1
                wal_mb = kuzu_graph_obj.wal_size_mb()
                if wal_mb >= _KUZU_WAL_CHECKPOINT_MB or _kuzu_ckpt_state["pass"] % 30 == 0:
                    if kuzu_graph_obj.checkpoint() and wal_mb >= 1.0:
                        logger.info(
                            "[synthesis_worker] Kuzu spine checkpoint — WAL "
                            "%.1fMB → cleared (pass=%d)",
                            wal_mb, _kuzu_ckpt_state["pass"])
            except Exception as _ck_err:
                logger.debug(
                    "[synthesis_worker] Kuzu checkpoint tick failed: %s", _ck_err)

        kuzu_checkpoint_holder["fn"] = _kuzu_checkpoint_tick

        # RFP_supervision_lifecycle §7.D / Phase D.1 — bus-INDEPENDENT
        # UNCONDITIONAL Kuzu spine checkpoint on any shutdown (SIGTERM/
        # control-group/PDEATHSIG). synthesis is full-restart-only, so without
        # this a control-group SIGTERM left a dirty WAL that replayed +420 MB on
        # next open (the OOM-loop). checkpoint() is idempotent + G21 sole-writer.
        from titan_hcl.core.worker_shutdown import register_shutdown_save
        register_shutdown_save(
            name,
            lambda: kuzu_graph_obj.checkpoint() if kuzu_graph_obj is not None else None,
        )

    # Phase 2 D-P2-1 EngineRecall — contract-driven recall coordinator.
    # Lazy-open a read-only sqlite handle on data/timechain/index.db so
    # the RuleEvaluator's FORK_READ + CROSS_REF ops have a substrate.
    # The FAISS reader is NOT wired in Phase 2D scope — production
    # consumers inject a concrete adapter (P2D scope = structure + accessor
    # + contract-driven recall via direct call with mock-friendly handles).
    # If index.db is missing (fresh boot, no chain yet), engine_recall
    # falls back to no-op (returns None on recall) — matches PLAN policy.
    engine_recall: Optional[EngineRecall] = None
    try:
        import sqlite3 as _sqlite3
        index_db_path = os.path.join(
            os.path.dirname(db_path) or ".", "timechain", "index.db")
        index_db_conn = None
        if os.path.exists(index_db_path):
            # Read-only URI open — never writes. THREAD-LOCAL (one conn per thread):
            # the synthesis worker's daemon threads can run recall concurrently on this
            # shared index.db — a single sqlite connection is NOT safe for concurrent
            # execute() (→ sqlite3.InterfaceError). mode=ro → contention-free concurrent
            # readers. See titan_hcl/synthesis/ro_sqlite.py.
            # row_factory=sqlite3.Row (set per-connection in the wrapper): consumers
            # (TxIndexBuilder, RuleEvaluator, EngineRecall) use string-key access. Row is
            # tuple-compatible (positional still works). WITHOUT it, TxIndexBuilder
            # ._resolve_fork_ids did `r["fork_name"]` on a plain tuple → "tuple indices
            # must be integers" → the incremental tx-index builder failed every boot. (2026-06-01)
            from titan_hcl.synthesis.ro_sqlite import ThreadLocalRoSqlite
            index_db_conn = ThreadLocalRoSqlite(
                f"file:{index_db_path}?mode=ro", timeout=1.0,
                row_factory=_sqlite3.Row)
        from titan_hcl.logic.timechain_v2 import RuleEvaluator
        evaluator = RuleEvaluator(
            orchestrator=None,
            # Operator-closure Phase A: the tx_hash-native FAISS store IS the
            # faiss_reader the SEARCH op always needed (arch §12.1 / INV-15).
            # No longer deferred — SEARCH returns real hits in-process.
            faiss_reader=synth_vector_store,
            index_db=index_db_conn,
        )
        engine_recall = EngineRecall(
            rule_evaluator=evaluator,
            activation_lookup=store.bulk_base_level,
            embedder=_shared_embedder,   # operator-closure: was deferred (B1)
            # Phase 4 §P4.H — kuzu_reader for concept-granularity recall.
            kuzu_reader=kuzu_graph_obj,
        )
        _set_engine_recall(engine_recall)
        logger.info(
            "[synthesis_worker] EngineRecall constructed — index_db=%s "
            "faiss=%s embedder=wired kuzu_reader=%s",
            "attached" if index_db_conn else "missing",
            "tx_hash_store" if synth_vector_store is not None else "none",
            "attached" if kuzu_graph_obj is not None else "missing")

        # Operator-closure Phase A2 — wire the incremental tx-index builder onto
        # the recompute-loop holder. Each 60s tick indexes new conversation/
        # declarative/procedural blocks since the watermark (bounded), keeping
        # the tx_hash spine current with live chain growth. Read-only on the
        # chain; the store's atomic save makes the new vectors visible to
        # cross-process FaissReaders (agno/cognitive).
        if synth_vector_store is not None and index_db_conn is not None:
            try:
                from titan_hcl.synthesis.tx_index_builder import TxIndexBuilder
                _tx_index_builder = TxIndexBuilder(
                    store=synth_vector_store,
                    data_dir=_data_dir_sw,
                    index_db=index_db_conn,
                )

                def _tx_index_tick() -> None:
                    # 2026-06-01: bound per-tick scope so the COLD-START backfill
                    # on a big chain (T1 mainnet) builds the spine GRADUALLY over
                    # many 60s ticks instead of a single 2000-block scan+embed
                    # spike (which drove synthesis RSS to ~3.5GB → guardian
                    # restart loop). Each tick stays small + bounded; the
                    # watermark persists progress, so the full index still builds
                    # — just over minutes, not in one memory spike. Steady-state
                    # (caught up) ticks index only the few new blocks per minute.
                    summary = _tx_index_builder.run(max_blocks=300)
                    if summary.get("indexed"):
                        logger.info(
                            "[synthesis_worker] tx-index tick: +%d vectors "
                            "(scanned=%d) shards=%s",
                            summary["indexed"], summary["scanned"],
                            synth_vector_store.stats())
                    # Phase C (RFP spine): index PROMOTED thoughts from the
                    # content sidecar (real thought text keyed by per-TX hash) so
                    # SEARCH returns promoted-thought tx_hashes the deref resolves
                    # to real content — not the chain envelope.
                    sc_summary = _tx_index_builder.run_sidecar(max_items=500)
                    if sc_summary.get("indexed"):
                        logger.info(
                            "[synthesis_worker] tx-index sidecar tick: +%d real "
                            "thoughts (scanned=%d) by_fork=%s",
                            sc_summary["indexed"], sc_summary["scanned"],
                            sc_summary.get("by_fork"))

                tx_index_holder["fn"] = _tx_index_tick
                logger.info("[synthesis_worker] tx-index incremental builder wired")
            except Exception as _tix_err:
                logger.warning(
                    "[synthesis_worker] tx-index builder wiring failed: %s — "
                    "index stays at backfill state (no incremental growth)",
                    _tix_err)
    except Exception as exc:
        logger.warning(
            "[synthesis_worker] EngineRecall construction failed: %s — "
            "recall surface will return None (caller falls back)",
            exc, exc_info=True)

    # Phase 11 §11.I.2 — slot transition: starting → booted (D-SPEC-141 / v1.65.0).
    # MODULE_READY bus emit DELETED per locked D2 (no shim, no dual-publish).
    # SHM slot is the contract; titan_hcl's 1Hz poll detects "booted" and
    # dispatches MODULE_PROBE_REQUEST → handler below transitions slot to "running".
    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
            logger.info(
                "[synthesis_worker] Phase 11 §11.I.2 — SHM slot state=booted "
                "(awaiting MODULE_PROBE_REQUEST from titan_hcl) — "
                "items_at_boot=%d bundles_at_boot=%d plug_counts=%s",
                store.items_tracked(), bundle_store.entities_tracked(),
                registry.counts())
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[synthesis_worker] Phase 11 write_state(booted) failed: %s",
                _swb_err)

    events_recorded = 0      # used_by_llm=True → record_access (INV-Syn-23)
    events_surfaced = 0      # used_by_llm=False → surfaced-not-cited telemetry
    bundles_maintained = 0

    # ── Phase 4 §P4.G — dream-boundary consolidation pass wiring ──────
    # Subscribes to DREAM_STATE_CHANGED; on `dreaming=True` transition,
    # runs a ConsolidationPass in a worker thread (does NOT block the bus
    # loop). Rate-limited: at most 1 pass per dream window. LLM provider
    # is best-effort — if inference module is unavailable or unconfigured,
    # the proposer returns all-reject (pass still mines + anchors summary
    # TXs for audit; spine writes simply don't happen until provider lands).
    consolidation_pass: Optional[Any] = None
    # Phase 4 FU-1 — the EngramStore instance is hoisted into the outer
    # scope so the recompute loop can call engram_store.export_snapshot()
    # each 60s tick regardless of whether ConsolidationPass construction
    # succeeded. Stays None if kuzu_graph_obj is unavailable.
    engram_store: Optional[Any] = None
    last_dream_pass_started_ts: float = 0.0
    consolidation_thread_lock = threading.Lock()
    try:
        from titan_hcl.synthesis.cgn_bridge import CGNRegistrationBridge
        from titan_hcl.synthesis.engram_store import EngramStore
        from titan_hcl.synthesis.consolidation import (
            ConsolidationPass, LLMProposal,
        )
        from titan_hcl.synthesis.consolidation_defaults import (
            default_mine_recent_thoughts, make_default_llm_propose,
            make_default_decompose, derive_domain_hint,
        )
        # Reuse the kuzu_graph_obj constructed above for EngineRecall.
        # Soft-fail if it's missing: the worker keeps running with
        # consolidation disabled (logged WARN; pass-summary TXs cannot
        # be anchored, but every other synthesis surface still works).
        if kuzu_graph_obj is None:
            raise RuntimeError(
                "kuzu_graph_obj unavailable (synthesis_spine.kuzu open "
                "failed earlier) — consolidation pass disabled this session"
            )
        kuzu_graph = kuzu_graph_obj

        # OuterMemoryWriter wired to the worker's send_queue (every
        # concept-version TX + consolidation_pass TX flows through here).
        from titan_hcl.synthesis.outer_memory_writer import OuterMemoryWriter
        writer = OuterMemoryWriter(
            send_queue=send_queue, src="synthesis_worker",
        )
        cgn_bridge = CGNRegistrationBridge(
            registry_path=os.path.join("data", "synthesis_spine_concepts.json"),
        )
        engram_store = EngramStore(kuzu_graph, writer, db_writer=db_writer)

        # Phase 4 FU-1 — wire the spine_exporter so the recompute loop's
        # next 60s tick starts writing data/spine_snapshot.json. The api
        # process reads this JSON (NOT Kuzu directly — Kuzu 0.11 holds
        # the exclusive lock even for read_only=True opens).
        spine_exporter_holder["fn"] = (
            lambda: engram_store.export_snapshot(spine_snapshot_path)
        )
        # Phase D (§7.D) — one-time boot recompute of the population grounding
        # scalar. This MIGRATES the existing population onto the percentile-blend
        # (backfilling axis_used from the stored provisional for pre-D Engrams) so
        # groundedness discriminates immediately on deploy — independent of whether
        # a dream creates new concepts. Idempotent + cheap (bounded Engram count);
        # ongoing re-ranking happens at each dream boundary (ConsolidationPass.run).
        try:
            # §7.E.0 — restore the live `fluent` axis from persisted citation
            # counters on boot (counts survive restarts in synthesis.duckdb), so
            # fluent discriminates day-1 just like axis_used does.
            _boot_fluent_lookup = None
            _boot_axes_sink = None
            if recall_attribution is not None:
                try:
                    _bfm = recall_attribution.fluent_map()
                    _boot_fluent_lookup = (
                        lambda cid, ver, _m=_bfm: _m.get((str(cid), int(ver))))
                    _boot_axes_sink = recall_attribution.update_axes_cache
                except Exception:
                    pass
            migrated = engram_store.recompute_population_groundedness(
                fluent_lookup=_boot_fluent_lookup, axes_sink=_boot_axes_sink)
            logger.info(
                "[synthesis_worker] boot population groundedness recompute: "
                "%d Engrams percentile-blended (§7.D)", migrated)
        except Exception as _pop_err:
            logger.warning(
                "[synthesis_worker] boot population recompute failed: %s", _pop_err)

        # §7.F — one-time content backfill of the advisory `domain_hint` for
        # pre-Phase-F Engrams (BUG-ENGRAM-DOMAIN-HINT-NOT-BACKFILLED). Phase F
        # set it only at consolidation; existing Engrams predate it. Cheap
        # deterministic name-classifier (fix-plan-sanctioned), idempotent (only
        # touches blanks), owns the Kuzu RW handle here in the SynthesisWriter.
        # Precedent = the §7.D axis_used boot backfill above.
        try:
            migrated_dh = engram_store.backfill_domain_hints(derive_domain_hint)
            if migrated_dh:
                logger.info(
                    "[synthesis_worker] boot domain_hint backfill: %d Engrams "
                    "labeled (§7.F)", migrated_dh)
        except Exception as _dh_err:
            logger.warning(
                "[synthesis_worker] boot domain_hint backfill failed: %s",
                _dh_err)

        # §7.E — offline train-step of the learned grounding combiner on boot
        # (idle: pre-tick). Self-gating — activates only if it beats the §7.D
        # blend on held-out citation AUC, else the store keeps using the blend.
        # With the current near-degenerate data the guard short-circuits before
        # any sklearn import (no negative class yet). Safe to ship (falls back).
        if recall_attribution is not None:
            try:
                _gc_metrics = engram_store.train_grounding_combiner(
                    recall_attribution.read_training_events())
                logger.info(
                    "[synthesis_worker] boot grounding-combiner train (§7.E): %s",
                    _gc_metrics)
            except Exception as _gc_err:
                logger.warning(
                    "[synthesis_worker] boot grounding-combiner train failed: %s",
                    _gc_err)

        # Initial export so the snapshot is non-empty + present before
        # the first 60s tick (api process gets data immediately on first
        # poll after worker boot).
        try:
            initial_n = engram_store.export_snapshot(spine_snapshot_path)
            logger.info(
                "[synthesis_worker] initial spine snapshot exported "
                "(%d concept rows) → %s",
                initial_n, spine_snapshot_path,
            )
        except Exception as _initial_exp_err:
            logger.warning(
                "[synthesis_worker] initial spine snapshot failed: %s",
                _initial_exp_err,
            )

        # Phase 4 FU-2 — Ollama Cloud LLM proposer for ConsolidationPass.
        # The synthesis worker's ModuleSpec config carries the [inference]
        # block; we construct an OllamaCloudProvider via the existing
        # factory + wrap it with make_default_llm_propose. Best-effort —
        # missing API key or import failure degrades to the all-reject
        # proposer so the pass still runs (mines TXs + anchors summary
        # for audit), just produces no spine writes.
        propose_fn = None
        decompose_fn = None  # Bridge §7.1 — Engram→Object decompose (same provider)
        inference_cfg = get_params("inference") or {}
        try:
            from titan_hcl.inference import (
                get_provider as _get_provider, resolve_internal_provider_name)
            api_key = inference_cfg.get("ollama_cloud_api_key", "") or ""
            if api_key:
                provider = _get_provider(
                    resolve_internal_provider_name(inference_cfg), inference_cfg)
                propose_fn = make_default_llm_propose(provider)
                decompose_fn = make_default_decompose(provider)  # Bridge §7.1
                model = inference_cfg.get(
                    "ollama_cloud_model", "") or "default"
                logger.info(
                    "[synthesis_worker] Ollama Cloud LLM proposer wired "
                    "(model=%s) — ConsolidationPass will make real "
                    "NEW/VERSION_BUMP/REJECT verdicts",
                    model,
                )
            else:
                logger.info(
                    "[synthesis_worker] [inference] ollama_cloud_api_key "
                    "missing — ConsolidationPass falls back to all-reject "
                    "proposer (pass summary TXs still anchored)",
                )
        except Exception as e:
            logger.warning(
                "[synthesis_worker] Ollama Cloud provider construction "
                "failed (%s) — ConsolidationPass falls back to all-reject "
                "proposer until provider is fixed",
                e,
            )
        if propose_fn is None:
            def propose_fn(_cluster) -> "LLMProposal":  # type: ignore[no-redef]
                return LLMProposal(
                    action="reject", reason="llm_proposer_unconfigured",
                )

        # RFP_synthesis_spine_reads_real_data §7.D — consolidation reads REAL
        # promoted thoughts. default_mine_recent_thoughts returns embedding=None
        # (sidecar holds content, not vectors); fill each candidate's embedding
        # from the `conversation` FAISS shard (the shard run_sidecar indexes into
        # and recall SEARCHes) so ConsolidationPass clusters by COSINE over real
        # thought content — the precondition for real concept synthesis.
        import dataclasses as _dc

        def _mine_with_embeddings(since_ts, exclude_forks):
            # RFP_synthesis_spine_reads_real_data §7.D (D1/D2): mine the REAL
            # promoted thoughts from the sidecar (content keyed by per-TX hash),
            # then fill each candidate's embedding from the `conversation` FAISS
            # shard — the SAME shard the recall helper SEARCHes and run_sidecar
            # indexes into. (The old chain-block mine keyed candidates by block_hash
            # on the declarative/episodic shards → double-miss → 0 concepts.)
            import numpy as _np_emb
            cands = default_mine_recent_thoughts(
                since_ts=since_ts, exclude_forks=exclude_forks)
            if synth_vector_store is None:
                return cands
            # TxCandidate is a FROZEN dataclass — cannot assign c.embedding in
            # place ('cannot assign to field embedding'); rebuild via replace().
            # Keep the embedding as a numpy float32 ARRAY (not a Python tuple): the
            # consolidation cosine then runs via numpy (GIL-RELEASING C compute), so
            # clustering hundreds of vectors on the dream thread never starves the
            # 30s heartbeat (RFP §7.D flap fix — pure-Python tuple cosine held the
            # GIL across ~10^5 dot products → shm_pid_dead).
            out = []
            _recon_t0 = time.monotonic()   # RFP_worker_telemetry §7.B/GB1
            _recon_n = 0
            for c in cands:
                if c.embedding is None:
                    vec = synth_vector_store.get_vector("conversation", c.tx_hash)
                    if vec is not None:
                        _recon_n += 1
                        c = _dc.replace(
                            c, embedding=_np_emb.asarray(vec, dtype=_np_emb.float32))
                out.append(c)
            # RFP_worker_telemetry §7.B/GB1 — time the worker-side FAISS pass.
            # The synthesis worker's heavy FAISS op is reconstruct (get_vector per
            # candidate, O(candidates) on the loop thread), NOT knn — knn lives in
            # EngineRecall in OTHER processes, so timing it here would open a 2nd
            # writer to telemetry_synthesis.db (breaks INV-TEL-4 single-writer).
            try:
                _t = _synth_tel()
                if _t is not None:
                    _t.record_stage(
                        "faiss_reconstruct",
                        (time.monotonic() - _recon_t0) * 1000.0,
                        feature="recall", candidates=len(cands),
                        reconstructed=_recon_n)
            except Exception:  # noqa: BLE001
                pass
            return out

        # Tunables (RFP §7.D / D2-D3): cosine clustering over the sidecar source;
        # wide window so backfilled history participates; min_cluster default 2.
        consolidation_cfg = get_params("synthesis").get(
            "consolidation", {}) or {}
        _min_cluster = int(consolidation_cfg.get("min_cluster_size", 2))
        _window_hours = float(consolidation_cfg.get("window_hours", 720.0))

        import numpy as _np_cos
        def _np_cosine(a, b) -> float:
            # Vectorized cosine — numpy dot/norm RELEASE the GIL during the C-level
            # compute, so the dream-thread clustering NO LONGER starves the 30s
            # heartbeat thread. The default pure-Python `_default_cosine` held the
            # GIL across ~10^5 dot products over the embedded candidates → heartbeat
            # went stale → guardian shm_pid_dead flap (RFP §7.D: "no bulk ops on the
            # hot path" — the hot path here is the shared GIL).
            try:
                na = float(_np_cos.linalg.norm(a))
                nb = float(_np_cos.linalg.norm(b))
                if na <= 0.0 or nb <= 0.0:
                    return 0.0
                return float(_np_cos.dot(a, b) / (na * nb))
            except Exception:
                return 0.0

        consolidation_pass = ConsolidationPass(
            engram_store=engram_store,
            cgn_bridge=cgn_bridge,
            outer_memory_writer=writer,
            mine_recent_txs_fn=_mine_with_embeddings,
            llm_propose_fn=propose_fn,
            cosine_fn=_np_cosine,
            window_hours=_window_hours,
            min_cluster_size=_min_cluster,
            recall_attribution=recall_attribution,  # §7.E.0 membership + fluent feed
            decompose_fn=decompose_fn,              # Bridge §7.1 Engram→Object decompose
            felt_bridge=felt_bridge,                # Bridge §7.1/§7.2 tables
            emit_candidate_fn=(                     # Bridge §7.3 handoff → felt_teaching
                # dst MUST be the REGISTERED module name ("felt_teaching",
                # module_catalog.py:1443), not the module/file name. The broker
                # delivers a targeted dst only to a subscriber whose name or
                # alias matches (broker.rs:578); "felt_teaching_worker" matches
                # nothing and no alias bridges them, so every candidate event
                # would be silently unroutable. Latent until the bridge queues
                # its first candidate - found 2026-08-21 while auditing why
                # felt_teaching had logged nothing in 48h.
                lambda _p: _send(send_queue, ENGRAM_FELT_CANDIDATE, name,
                                 "felt_teaching", _p)),
        )
        logger.info(
            "[synthesis_worker] ConsolidationPass ready — DREAM_STATE_CHANGED "
            "subscription active; rate-limit = 1 pass / dream window; "
            "source=sidecar(promoted thoughts); embeddings=%s; "
            "min_cluster=%d window_h=%.0f",
            "conversation_shard" if synth_vector_store is not None else "tag-only",
            _min_cluster, _window_hours,
        )
    except Exception as exc:
        logger.warning(
            "[synthesis_worker] ConsolidationPass construction failed: %s — "
            "dream-boundary consolidation will be a no-op this session",
            exc, exc_info=True,
        )

    # ── Phase 5 §P5.A–P5.H — HypothesisForkStore + ForkGC wiring ────────
    # Constructed AFTER EngramStore / OuterMemoryWriter are wired so it
    # can reuse them for graduation paths (INV-10 / INV-Syn-11). Soft-fail
    # if any dependency is missing: forks become a no-op for the session,
    # synthesis_worker keeps running.
    hypothesis_fork_store: Optional[Any] = None
    fork_gc: Optional[Any] = None
    # Normalize deps assigned inside boot try-blocks above (writer @OuterMemoryWriter,
    # kuzu_graph_obj, engram_store) so they are ALWAYS bound — the wiring closures
    # below reference them via `is None` (a nested closure's `locals()` cannot see
    # enclosing-scope names, so the old `'writer' not in locals()` guard is invalid
    # inside a closure).
    writer = writer if 'writer' in locals() else None
    kuzu_graph_obj = kuzu_graph_obj if 'kuzu_graph_obj' in locals() else None
    engram_store = engram_store if 'engram_store' in locals() else None

    def _wire_forks():
        """Re-callable HypothesisForkStore + ForkGC wiring. Returns True=wired,
        False=transient TimeoutError (retry), None=permanent failure (degraded)."""
        nonlocal hypothesis_fork_store, fork_gc
        try:
            if (kuzu_graph_obj is None
                    or engram_store is None
                    or writer is None):
                raise RuntimeError(
                    "missing dependency: kuzu_graph / engram_store / writer "
                    "not wired — hypothesis-fork lifecycle disabled this session"
                )
            from titan_hcl.synthesis.hypothesis_fork_store import (
                HypothesisForkStore,
            )
            from titan_hcl.synthesis.fork_gc import ForkGC

            hypothesis_fork_store = HypothesisForkStore(
                writer=db_writer,           # single-writer-thread (Option C)
                duckdb_conn=store._conn,    # same DuckDB conn as ActivationStore
                kuzu_graph=kuzu_graph_obj,
                engram_store=engram_store,
                outer_memory_writer=writer,
                activation_store=store,      # ActivationStore from above
                # P8.X (D-SPEC-PHASE8 fold-in): write-through snapshot path so
                # every create/record/graduate/abandon synchronously refreshes
                # forks_snapshot.json. Closes the "new fork visible in snapshot
                # never appeared after 6s" P5 cascade flake. The 60s recompute-
                # loop snapshot stays as a heartbeat but is no longer load-
                # bearing for visibility.
                snapshot_path=forks_snapshot_path,
            )

            # Wire forks snapshot exporter into the recompute loop's late-bind
            # slot — the next 60s tick begins writing forks_snapshot.json.
            fork_exporter_holder["fn"] = (
                lambda: hypothesis_fork_store.export_snapshot(forks_snapshot_path)
            )
            # Initial export so the snapshot is non-empty/present immediately.
            try:
                initial_forks = hypothesis_fork_store.export_snapshot(
                    forks_snapshot_path,
                )
                logger.info(
                    "[synthesis_worker] initial forks snapshot exported "
                    "(%d fork rows) → %s",
                    initial_forks, forks_snapshot_path,
                )
            except Exception as _initial_fexp_err:
                logger.warning(
                    "[synthesis_worker] initial forks snapshot failed: %s",
                    _initial_fexp_err,
                )

            # Wire per-tick fork-activation pusher: for every open fork, look
            # up its current B_i in the ActivationStore cache and persist via
            # hypothesis_fork_store.update_activation. Cheap because the open-
            # fork count is bounded (active probationary set is small —
            # graduation/abandonment removes them).
            def _push_fork_activations() -> None:
                if hypothesis_fork_store is None:
                    return
                with cache_lock:
                    fork_ids = [
                        f.fork_id for f in hypothesis_fork_store.list_active()
                    ]
                    bi_map = store.bulk_base_level(
                        [f"fork:{fid}" for fid in fork_ids]
                    )
                for fid in fork_ids:
                    bi = bi_map.get(f"fork:{fid}")
                    if bi is None:
                        continue
                    hypothesis_fork_store.update_activation(fid, bi)
            fork_activation_updater_holder["fn"] = _push_fork_activations

            fork_gc = ForkGC(
                fork_store=hypothesis_fork_store,
                writer=db_writer,           # single-writer-thread (Option C)
                synthesis_duckdb_conn=store._conn,
                kuzu_graph=kuzu_graph_obj,
                activation_store=store,
                memory_db_conn=None,   # Phase 5 v1: synthesis.duckdb scope only
            )
            logger.info(
                "[synthesis_worker] HypothesisForkStore + ForkGC ready — "
                "DREAM_STATE_CHANGED subscription will trigger nightly sweep",
            )
            return True
        except TimeoutError:
            # Transient: writer saturated during a contended boot. Leave forks
            # degraded THIS pass; the deferred driver retries until it wires.
            logger.info(
                "[synthesis_worker] HypothesisForkStore wiring timed out "
                "(writer saturated) — deferred re-wire will retry")
            return False
        except Exception as exc:
            logger.warning(
                "[synthesis_worker] HypothesisForkStore wiring failed: %s — "
                "hypothesis-fork lifecycle disabled this session",
                exc, exc_info=True,
            )
            return None
    _deferred.attempt("forks", _wire_forks, deferred=False)

    # Sweep mode: per Maker decision 2026-05-27 + PLAN §P5.H, first 24h
    # of T3 soak runs in dry-run. Production behavior is set by the
    # `phase5.fork_gc_live` config flag (default False; flip after soak).
    fork_gc_live_mode: bool = bool(
        get_params("synthesis").get("fork_gc_live", False)
    )

    # ── Phase 9 P9.D — skill-outcome sink (late-bound) ──────────────────
    # The ToolPlugs (built in the Phase 6 block below) need a skill-outcome
    # callback, but skill_store + SkillFailureTracker are built later (Phase 8
    # block). Use a late-bound holder the sink closes over; fill it after the
    # Phase 8 block constructs the store + tracker. When unfilled (skill store
    # disabled), the sink is a no-op. Closes the P8 increment_* gap + drives
    # repair-fork-on-failure (§9.3 / INV-Syn-24 not — this is the failure loop).
    _skill_outcome_holder: dict = {"store": None, "tracker": None}

    def _skill_outcome_sink(skill_id: str, success: bool) -> None:
        # EEL B1 (D-SPEC-153): a delegated skill's cell scoring now happens via
        # the per-oracle-verified-use path (the tool call it runs goes through the
        # verdict→skill_score_events queue), so the old delegation-only utility
        # bump (increment_success/failure — removed from the store) is superseded:
        # it scored on ANY delegation outcome, oracle or not, which violates
        # INV-EEL-2 (oracle-verified only). The SkillFailureTracker (repair-fork-
        # on-failure, §9.3) is LIVE logic and STAYS.
        _tr = _skill_outcome_holder.get("tracker")
        if _tr is not None:
            try:
                _tr.record_outcome(skill_id, success=success)
            except Exception as _te:
                logger.debug("[synthesis_worker] failure tracker failed: %s", _te)
        # P3 (RFP_synthesis_decision_authority): a successful delegated skill's
        # sovereignty is captured in that turn's per-reply S (high E — the skill
        # supplied the substrate from Titan's own compiled procedure), so the
        # meter no longer records a separate skill-delegation satisfied mark.

    # ── Phase 6 §P6.A–K — Oracle middleware + proof middleware + CGN ─────
    # MeaningOraclePlug + 4 ToolPlugs + coverage analyzer + snapshot
    # exporter. Soft-fail: if any dependency is missing the worker keeps
    # running with Phase 6 disabled this session (matches the P5 pattern).
    oracle_router: Optional[Any] = None
    proof_registry: Optional[Any] = None
    cgn_meaning_oracle: Optional[Any] = None
    oracle_snapshot_exporter: Optional[Any] = None
    # Hoisted: the affective drain loop reuses the SolanaRpcOracle for the
    # maker_bond feePayer lookup (§7.C). It is assigned inside the oracle-init
    # try below, which may raise before binding it → keep it always-defined.
    solana_oracle: Optional[Any] = None
    def _wire_phase6():
        """Re-callable Phase 6 oracle/proof/CGN wiring. True=wired,
        False=transient TimeoutError (retry), None=permanent failure."""
        nonlocal oracle_router
        try:
            if writer is None:
                raise RuntimeError(
                    "missing dependency: OuterMemoryWriter not wired — "
                    "Phase 6 oracle/proof middleware disabled this session"
                )
            from titan_hcl.synthesis.oracle_gate import (
                OracleGate, build_gate_config, ensure_oracle_daily_spend_table,
                zk_privacy_domains,
            )
            from titan_hcl.synthesis.oracle_router import (
                OracleRouter, OracleSpendStore,
            )
            from titan_hcl.synthesis.oracle_coverage import CoverageAnalyzer
            from titan_hcl.synthesis.oracle_snapshot import OracleSnapshotExporter
            from titan_hcl.synthesis.proofs.merkle_proof import MerkleProofStrategy
            from titan_hcl.synthesis.proofs.zk_proof import ZKProofStrategy
            from titan_hcl.synthesis.proofs.registry import ProofStrategyRegistry
            from titan_hcl.synthesis.cgn_meaning_oracle import CGNMeaningOracle
            from titan_hcl.synthesis.oracles.coding_sandbox_oracle import (
                CodingSandboxOracle,
            )
            from titan_hcl.synthesis.oracles.solana_rpc_oracle import SolanaRpcOracle
            from titan_hcl.synthesis.oracles.web_api_oracle import WebApiOracle
            from titan_hcl.synthesis.oracles.x_oracle import XOracle
            from titan_hcl.synthesis.tools.coding_sandbox_tool import (
                CodingSandboxTool,
            )
            from titan_hcl.synthesis.tools.events_teacher_tool import (
                EventsTeacherTool,
            )
            from titan_hcl.synthesis.tools.knowledge_tool import KnowledgeTool
            from titan_hcl.synthesis.tools.x_research_tool import XResearchTool

            # Merged config (the worker received `config` from the kernel).
            gate_config = build_gate_config(config or {})
            gate = OracleGate(gate_config)

            # Spend store shares the synthesis_worker's existing DuckDB connection
            # (INV-Syn-3 sole writer). OracleSpendStore.__init__ ensures the table
            # exists ON the writer thread — no standalone DDL here (the guarded
            # conn rejects off-writer-thread .execute by design, Option C).
            spend_store = OracleSpendStore(store._conn, writer=db_writer)

            # ── Balance provider (INV-Syn-13) — LIVE SOL via G18 SHM read (G10) ──
            # Reads balance_sol from network_state.bin (kernel monitor_tick = G21
            # single writer) through ShmReaderBank — replaces the static 1.0 that
            # made admit_score == importance always (the gate never tightened on
            # low balance). Short monotonic TTL so a burst of metered claims in one
            # dream pass shares one SHM read. Pure SHM read → does NOT route through
            # db_writer. Soft-fail to gate_config.balance_sol_baseline (the neutral
            # "balance unknown, don't penalize" value, NOT a magic 1.0) on
            # cold-boot / torn-read / decode-fail.
            _balance_refresh_s = 2.0
            _balance_cache: dict = {"value": None, "mono": 0.0}

            def _balance_lookup() -> float:
                baseline = gate_config.balance_sol_baseline
                if _shm_bank is None:
                    return baseline
                now = time.monotonic()
                if (_balance_cache["value"] is not None
                        and (now - _balance_cache["mono"]) < _balance_refresh_s):
                    return _balance_cache["value"]
                bal = baseline
                try:
                    st = _shm_bank.read_network_state()
                    if isinstance(st, dict) and st.get("balance_sol") is not None:
                        bal = float(st["balance_sol"])
                except Exception:  # noqa: BLE001 — cold slot / torn read → baseline
                    bal = baseline
                _balance_cache["value"] = bal
                _balance_cache["mono"] = now
                return bal

            oracle_router = OracleRouter(
                gate=gate,
                spend_store=spend_store,
                outer_memory_writer=writer,
                balance_provider=_balance_lookup,
            )

            # Proof strategy registry — Merkle default; ZK injected via the
            # ZK Vault commit/verify functions. Phase 6 v1 leaves the ZK
            # callables as no-ops (they raise if invoked); ZK fires only
            # when INV-Syn-14 triggers AND the worker has wired the ZK
            # Vault submitter via a follow-up integration commit.
            proof_registry = ProofStrategyRegistry(
                merkle=MerkleProofStrategy(),
                zk=ZKProofStrategy(),
                privacy_domains=zk_privacy_domains(config or {}),
            )

            # CGN meaning oracle — concept_reader bound to EngramStore;
            # cgn_grounder reserved for the bus-RPC follow-up (returns None
            # for now → degraded grounding per the P6.H defensive contract).
            def _concept_reader(concept_id: str, version: int):
                # G3 (AUDIT §5.3): EngramStore.read_spine_strands now exists (the
                # getattr probe used to silently return None → meaning_of empty
                # fleet-wide). Call it directly; it runs on the writer thread
                # (@on_writer) and returns the four Timechain-anchor strands, or
                # None for a missing concept. Soft-fail so a Kuzu hiccup on this
                # dream-orchestrator path never crash-loops the worker.
                if engram_store is None:
                    return None
                try:
                    return engram_store.read_spine_strands(concept_id, version)
                except Exception:
                    logger.exception("[synthesis_worker] concept_reader failed")
                    return None

            cgn_meaning_oracle = CGNMeaningOracle(
                concept_reader=_concept_reader,
            )

            # Concrete truth oracles
            sandbox_oracle = CodingSandboxOracle()
            solana_oracle = SolanaRpcOracle(
                rpc_url=get_params("network").get("premium_rpc_url"),
                fallback_urls=list(get_params("network").get("public_rpc_urls", [])),
            )
            web_api_oracle = WebApiOracle()  # default search_fn + judge_fn
            # x_oracle / x_research need a real SocialXGateway instance — best-
            # effort wire from existing plugin path (if available via config).
            # Sandbox-as-tool and sandbox-as-oracle share the same helper.

            # Register truth oracles with the router.
            oracle_router.register(sandbox_oracle)
            oracle_router.register(solana_oracle)
            # Route solana_oracle to the drain loop via a live holder so a
            # deferred phase6 re-wire heals its feePayer lookup (INV-Syn-13).
            solana_oracle_holder["ref"] = solana_oracle
            oracle_router.register(web_api_oracle)
            oracle_router.register(cgn_meaning_oracle)  # MeaningOraclePlug — for /v6/synthesis/oracles/router visibility

            # Coverage analyzer — wired to the procedural-fork tool_call TXs on the
            # chain so /v6/synthesis/oracles/coverage reflects REAL invocations.
            # (2026-06-01) The analyzer was previously left on the no-op default
            # reader, so the Observatory coverage endpoint always read 0 even when
            # tool_call TXs were on chain — the deferred "follow-up" never landed.
            # Now exposed once the tool-backstop actually produces tool_call TXs.
            from titan_hcl.synthesis.procedural_tx_reader import (
                default_procedural_tool_call_reader as _cov_tc_reader,
            )
            _cov_data_dir = os.environ.get("TITAN_DATA_DIR", "data")
            _cov_timechain_dir = os.path.join(_cov_data_dir, "timechain")
            coverage_analyzer = CoverageAnalyzer(
                tool_call_reader=lambda since_ts, lim: _cov_tc_reader(
                    since_ts, lim,
                    index_db_path=os.path.join(_cov_timechain_dir, "index.db"),
                    chain_dir=_cov_timechain_dir,
                ),
            )

            # Snapshot exporter — wired to the 60s tick via a holder pattern
            # (mirrors forks_snapshot pattern). Buffers for recent verdicts
            # + proofs are constructed here so the router/proof paths can
            # push entries when they fire.
            recent_verdict_buffer: list = []
            recent_proof_buffer: list = []
            oracle_snapshot_path = os.path.join(
                os.environ.get("TITAN_DATA_DIR", "data"),
                "oracles_snapshot.json",
            )
            oracle_snapshot_exporter = OracleSnapshotExporter(
                router=oracle_router,
                spend_store=spend_store,
                gate_config=gate_config,
                coverage_analyzer=coverage_analyzer,
                snapshot_path=oracle_snapshot_path,
                recent_verdict_buffer=recent_verdict_buffer,
                recent_proof_buffer=recent_proof_buffer,
            )

            # Initial export so the file exists from boot — Observatory
            # routes get a real (possibly empty) payload immediately.
            try:
                oracle_snapshot_exporter.export()
                logger.info(
                    "[synthesis_worker] initial oracle snapshot exported → %s",
                    oracle_snapshot_path,
                )
            except Exception as _osx_err:
                logger.warning(
                    "[synthesis_worker] initial oracle snapshot failed: %s",
                    _osx_err,
                )

            # Wire the exporter into the 60s recompute tick.
            oracle_exporter_holder["fn"] = lambda: oracle_snapshot_exporter.export()

            # ToolPlugs — same OuterMemoryWriter (so procedural TXs anchor
            # via the single canonical write path per INV-4); router is
            # passed in so companion-verdict triggers fire.
            sandbox_tool = CodingSandboxTool(
                writer=writer, router=oracle_router, oracle=sandbox_oracle,
                skill_outcome_sink=_skill_outcome_sink,
            )
            events_teacher_tool = EventsTeacherTool(
                writer=writer, router=oracle_router,
                skill_outcome_sink=_skill_outcome_sink,
            )
            knowledge_tool = KnowledgeTool(
                writer=writer, router=oracle_router,
                skill_outcome_sink=_skill_outcome_sink,
            )
            # x_research_tool needs a gateway — leave unwired here; the
            # main plugin (TitanHCL) constructs it with the live
            # SocialXGateway. agno_tools fall-back gracefully when missing.
            synthesis_tool_plugs = {
                "coding_sandbox": sandbox_tool,
                "events_teacher": events_teacher_tool,
                "knowledge": knowledge_tool,
            }
            logger.info(
                "[synthesis_worker] Phase 6 oracle/proof middleware ready — "
                "router=%d plugs, proof_registry=Merkle+ZK, exporter=on",
                len(oracle_router.registered_oracles()),
            )
            return True
        except TimeoutError:
            # Transient: writer saturated during a contended boot.
            logger.info(
                "[synthesis_worker] Phase 6 wiring timed out "
                "(writer saturated) — deferred re-wire will retry")
            return False
        except Exception as exc:
            logger.warning(
                "[synthesis_worker] Phase 6 wiring failed: %s — "
                "oracle/proof middleware disabled this session",
                exc, exc_info=True,
            )
            return None
    _deferred.attempt("phase6", _wire_phase6, deferred=False)

    # ── Phase 7 §P7.A/H — ActrBufferStore wiring (D-SPEC-PHASE7) ─────────
    # Sole writer of `actr_buffers` (INV-Syn-16). Constructed AFTER
    # ActivationStore so it can share the existing synthesis.duckdb conn;
    # soft-fail mirrors P5/P6 — if construction raises, buffers are a
    # no-op for the session and synthesis_worker keeps running.
    actr_buffer_store: Optional[Any] = None
    buffers_snapshot_path = os.path.join(
        os.environ.get("TITAN_DATA_DIR", "data"),
        "buffers_snapshot.json",
    )
    def _wire_actr():
        """Re-callable Phase 7 ActrBufferStore wiring. True=wired,
        False=transient TimeoutError (retry), None=permanent failure."""
        nonlocal actr_buffer_store
        try:
            from titan_hcl.synthesis.buffer_store import ActrBufferStore

            def _actr_degraded(*, avg_ms, max_ms, samples):
                # D-SPEC-154 early-warning: actr_buffers persist latency is creeping —
                # the DuckDB ART-index-churn signature that precedes the FATAL
                # crash-loop by days. Surface on the SPEC error cascade (INV-SDA-12)
                # → MODULE_ERROR → kernel journal, so a recurrence is VISIBLE long
                # before the next Abort (the Abort itself is an uncatchable C++
                # terminate; this is the catchable precursor).
                logger.warning(
                    "[synthesis_worker] actr_buffers DEGRADED — persist avg=%.1fms "
                    "max=%.1fms over %d samples (DuckDB ART-index churn re-accruing? "
                    "— INV-Syn-30 / D-SPEC-154)", avg_ms, max_ms, samples)
                try:
                    publish_module_error(send_queue, ModuleError(
                        module_name=name, subsystem="actr_buffers",
                        error_code=ModuleErrorCode.STORAGE_DEGRADED,
                        severity=_phase11_sev.WARN,
                        message="actr_buffers persist latency degraded — possible DuckDB ART-index churn re-accruing",
                        detail=(f"rolling persist avg={avg_ms:.1f}ms max={max_ms:.1f}ms over {samples} samples "
                                f"(healthy is sub-ms). A full Titan restart self-heals any stray secondary "
                                f"index (INV-Syn-30); if it persists, inspect synthesis.duckdb::actr_buffers."),
                        suggested_remediation="full Titan restart (self-heals secondary ART indexes)"))
                except Exception:
                    pass

            actr_buffer_store = ActrBufferStore(
                duckdb_conn=store._conn,           # share synthesis.duckdb (INV-Syn-3)
                snapshot_path=buffers_snapshot_path,
                writer=db_writer,                  # single-writer-thread (Option C)
                on_degraded=_actr_degraded,        # D-SPEC-154 degradation → MODULE_ERROR cascade
            )
            # Initial export so the snapshot file exists from boot — agno's
            # BufferCache.hydrate + Observatory routes get a real (possibly
            # empty) payload immediately. The 60s recompute does NOT need
            # to re-export buffers (every set/clear already triggers an
            # atomic export inside ActrBufferStore.persist/clear).
            try:
                actr_buffer_store.snapshot_export()
                logger.info(
                    "[synthesis_worker] Phase 7 working-memory buffers ready — "
                    "store=ok, snapshot=%s",
                    buffers_snapshot_path,
                )
            except Exception as _bsx_err:
                logger.warning(
                    "[synthesis_worker] initial buffers snapshot failed: %s",
                    _bsx_err,
                )
            return True
        except TimeoutError:
            # Transient: writer saturated during a contended boot.
            logger.info(
                "[synthesis_worker] Phase 7 ActrBufferStore wiring timed "
                "out (writer saturated) — deferred re-wire will retry")
            return False
        except Exception as exc:
            logger.warning(
                "[synthesis_worker] Phase 7 ActrBufferStore wiring failed: %s — "
                "working-memory buffers disabled this session",
                exc, exc_info=True,
            )
            return None
    _deferred.attempt("actr", _wire_actr, deferred=False)

    # ── Phase 8 §P8.A-G — Procedural pipeline (D-SPEC-PHASE8) ──────────
    # Constructs: ProceduralSkillStore (INV-Syn-19) → SkillVerifier
    # (INV-Syn-20) → LLMJudge (INV-Syn-21) → ProceduralMiner. Each is
    # independent; partial wiring failures leave the rest functional.
    procedural_skill_store: Optional[Any] = None
    skill_verifier: Optional[Any] = None
    llm_judge: Optional[Any] = None
    procedural_miner: Optional[Any] = None

    skill_cfg = get_params("synthesis").get("skill", {}) or {}
    _data_dir = os.environ.get("TITAN_DATA_DIR", "data")
    skills_faiss_path = os.path.join(_data_dir, "skills_vectors.faiss")
    skills_snapshot_path = os.path.join(_data_dir, "skills_snapshot.json")
    chain_dir = os.path.join(_data_dir, "timechain")

    def _skill_soft_retire_emit(skill_id: str, utility: float) -> None:
        try:
            _send(send_queue, "META_SKILL_SOFT_RETIRED", name, "all", {
                "skill_id": skill_id, "utility_score": float(utility),
            })
        except Exception as e:
            logger.debug("[synthesis_worker] soft_retire emit failed: %s", e)

    # EEL B1 (D-SPEC-153 / INV-Syn-29) — construct the skill store with RETRY +
    # LOUD failure. The schema-init routes through the SynthesisWriter, which at
    # boot can be backed up with the recompute/dream sequence; a single timed-out
    # attempt MUST NOT silently disable B1 fleet-wide (2026-06-10 soak finding:
    # one TimeoutError → "wiring failed" WARNING → B1 dead, no skills ever).
    # The store's own SCHEMA_INIT_TIMEOUT_S (180s) covers the backlog; the retry
    # is defence for extreme load; ultimate failure escalates on the §11.I.4
    # cascade (visible on the kernel journal) — never swallowed.
    _SKILL_WIRE_ATTEMPTS = 3
    for _attempt in range(1, _SKILL_WIRE_ATTEMPTS + 1):
        try:
            from titan_hcl.synthesis.skill_store import ProceduralSkillStore

            # Operator-closure Phase A: reuse the ONE shared embedder (no second
            # llama.cpp embedder — RSS discipline). Same BAAI/bge-small-en-v1.5 path.
            procedural_skill_store = ProceduralSkillStore(
                duckdb_conn=store._conn,
                writer=db_writer,                  # single-writer-thread (Option C)
                faiss_path=skills_faiss_path,
                snapshot_path=skills_snapshot_path,
                embedder=_shared_embedder,
                # EEL B1 — time_cost ∈ [0,1] (high=proficient); floors live in that space.
                promote_floor=float(skill_cfg.get("promote_floor", 0.7)),
                soft_retire_floor=float(skill_cfg.get("soft_retire_floor", 0.1)),
                on_soft_retire=_skill_soft_retire_emit,
            )
            procedural_skill_store.snapshot_export()
            logger.info(
                "[synthesis_worker] Phase 8 ProceduralSkillStore ready (attempt %d) — "
                "faiss=%s snapshot=%s", _attempt, skills_faiss_path, skills_snapshot_path,
            )
            break
        except Exception as exc:
            procedural_skill_store = None
            if _attempt < _SKILL_WIRE_ATTEMPTS and not stop_event.is_set():
                logger.warning(
                    "[synthesis_worker] ProceduralSkillStore wiring attempt %d/%d "
                    "failed (%s) — retrying after writer backlog drains",
                    _attempt, _SKILL_WIRE_ATTEMPTS, exc)
                stop_event.wait(15.0)
                continue
            # Final attempt failed → B1 is OFF. Escalate LOUDLY (not a swallowed
            # WARNING) so a fleet-wide silent skill-learning outage is visible.
            logger.error(
                "[synthesis_worker] Phase 8 ProceduralSkillStore wiring FAILED after "
                "%d attempts — EEL B1 skill learning DISABLED this boot: %s",
                _SKILL_WIRE_ATTEMPTS, exc, exc_info=True)
            try:
                publish_module_error(send_queue, ModuleError(
                    module_name=name, subsystem="skill_store",
                    error_code="EEL_B1_WIRING_FAILED",
                    severity=_phase11_sev.ERROR,
                    message="ProceduralSkillStore wiring failed — EEL B1 skill learning disabled this boot",
                    detail=(f"{type(exc).__name__}: {exc} (after {_SKILL_WIRE_ATTEMPTS} attempts; "
                            f"schema-init routes through the SynthesisWriter, likely a boot-backlog "
                            f"timeout under load). No positive skills will form until the next clean boot."),
                    suggested_remediation="restart-module synthesis on a settled box (writer backlog clears)"))
            except Exception:
                pass

    # EEL B1 (D-SPEC-153 / INV-Syn-29) — start the off-hot-path skill-score drain
    # daemon. Its OWN thread (like tx-index) so a drain never delays the recompute
    # watermark; the per-tick DEFAULT_DRAIN_LIMIT bound is the resource discipline
    # (INV-EEL-1 off-hot-path) — no cpu_load backoff (that starved it on busy boxes).
    _affective_runtime = None   # hoisted: the dream sequence closure reads it (§7.B train)
    if procedural_skill_store is not None:
        # Affective Grounding Loop §7.A/§7.B — load the [affective] config once,
        # build the per-Titan EMA baseline + learned-net runtime; passed into the
        # drain loop so the same off-hot-path tick that forms skills can ALSO emit
        # a competence-delta nudge (flag-gated OFF by default → no behaviour change
        # until live-proven). The dream sequence trains the net on the cycle's
        # observed emot-delta (§7.B Hybrid attribution).
        try:
            from titan_hcl.logic.affective_nudge import (
                load_affective_config, AffectiveNudgeRuntime)
            from titan_hcl.logic.emot_shm_protocol import (
                ShmEmotReader, _default_state_path, _default_grounding_path)
            _affective_cfg = load_affective_config()
            _affective_dir = os.path.join(os.path.dirname(db_path), "affective")
            _affective_state_path = os.path.join(
                _affective_dir, "affective_nudge_state.json")
            _affective_net_path = os.path.join(
                _affective_dir, "affective_nudge_net.npz")
            # Phase B (RFP §7.B): the emergent net + wake-cycle pending buffer,
            # shared between THIS drain thread (forward + pre-snapshot) and the
            # single synthesis-dream thread (train). emot readers are SHM-direct
            # (G18) per-Titan; None-safe if emot_cgn_worker isn't up yet.
            _emot_reader = ShmEmotReader(
                state_path=_default_state_path(titan_id),
                grounding_path=_default_grounding_path(titan_id))
            _affective_runtime = AffectiveNudgeRuntime(
                _affective_cfg, _affective_state_path, _affective_net_path,
                emot_state_reader=_emot_reader.read_state,
                emot_grounding_reader=_emot_reader.read_grounding)
        except Exception as _aff_e:
            _affective_runtime = None
            logger.debug("[synthesis_worker] affective runtime init failed: %s", _aff_e)
        # §7.C maker_bond attribution: the Maker pubkey (config, set at birth) +
        # the reused SolanaRpcOracle (hoisted; None if oracle-init failed → the
        # tap soft-skips maker_bond while sol_receipt still fires).
        _maker_pubkey_str = str((config or {}).get("maker_pubkey", "") or "")
        # §7.C x_engagement polls the sibling events_teacher.db under the same
        # data dir as synthesis.duckdb (chain_reuse is event-driven, not polled).
        _affective_data_dir = os.path.dirname(db_path)
        _skill_drain_thread = threading.Thread(
            target=_skill_score_drain_loop,
            args=(procedural_skill_store, stop_event, interval_s, name),
            kwargs={"send_queue": send_queue, "shm_bank": _shm_bank,
                    "affective_runtime": _affective_runtime,
                    "solana_oracle_holder": solana_oracle_holder,
                    "maker_pubkey": _maker_pubkey_str,
                    "data_dir": _affective_data_dir},
            daemon=True, name=f"synthesis-skill-drain-{name}")
        _skill_drain_thread.start()
        _aff_on = (_affective_runtime is not None
                   and getattr(_affective_runtime.cfg, "enabled", False))
        logger.info(
            "[synthesis_worker] EEL B1 skill-score drain daemon started "
            "(affective_nudge=%s net_steps=%s)",
            "on" if _aff_on else "off",
            getattr(_affective_runtime.net, "trained_steps", 0)
            if _affective_runtime is not None else "-")

    # Unified failure-replay loop (EEL-B2 / mastery §7.P9) — the synthesis-owned
    # `failed_attempts` store + the idle revisit DRIVER. Sole-writer (INV-Syn-19,
    # shares store._conn + db_writer). Soft: a wiring failure disables failure-replay
    # only; the rest of synthesis is unaffected. The DRIVER's gate is non-metabolic
    # by design (see _failure_revisit_loop docstring).
    # Shared chat-activity clock: the message loop stamps `ts` on every chat
    # post-turn event (TURN_REASONING_RECORD); the driver reads it to PAUSE while
    # users are actively chatting (resource contention) and RESUME when quiet.
    # Defined unconditionally (the message-loop handler stamps it even if the driver
    # wiring below fails) so the chat-pause signal is always available.
    _chat_activity = {"ts": 0.0}
    failed_attempt_store: Optional[Any] = None
    try:
        from titan_hcl.synthesis.failed_attempt_store import FailedAttemptStore
        _sl_cfg = get_params("synthesis").get("self_learning", {}) or {}
        failed_attempt_store = FailedAttemptStore(
            duckdb_conn=store._conn,
            writer=db_writer,
            max_revisits=int(_sl_cfg.get("failure_replay_max_revisits", 3)),
        )
        _fr_thread = threading.Thread(
            target=_failure_revisit_loop,
            args=(failed_attempt_store, stop_event, name, send_queue),
            kwargs={"chat_activity": _chat_activity},
            daemon=True, name=f"synthesis-fail-replay-{name}")
        _fr_thread.start()
        logger.info(
            "[synthesis_worker] failure-replay store + driver ready "
            "(EEL-B2/P9; enabled=%s, NON-metabolic gate)",
            bool(_sl_cfg.get("failure_replay_enabled", True)))
    except Exception as _fr_err:  # noqa: BLE001
        failed_attempt_store = None
        logger.warning("[synthesis_worker] failure-replay wiring failed (loop off; "
                       "rest unaffected): %s", _fr_err)

    # RFP_synthesis_self_learning_meta_reasoning v1.1 (§1.2 C1 / INV-OML-11) — the
    # ReasoningStore: every per-use reasoning episode graphed under SELF → LEARNING
    # → REASONING (DuckDB scalars + FAISS signature + Kuzu node), written at
    # verdict-time through the single SynthesisWriter. Soft: a wiring failure
    # disables the graphed record only — the reward/training loop is unaffected.
    reasoning_store = None
    try:
        from titan_hcl.synthesis.reasoning_store import ReasoningStore
        reasoning_store = ReasoningStore(
            store._conn,
            faiss_path=os.path.join(_data_dir, "reasoning_vectors.faiss"),
            graph=kuzu_graph_obj,
            embedder=_shared_embedder,
            writer=db_writer,
        )
        logger.info("[synthesis_worker] v1.1 ReasoningStore ready (SELF→LEARNING→REASONING)")
    except Exception as _rs_err:  # noqa: BLE001
        reasoning_store = None
        logger.warning("[synthesis_worker] ReasoningStore wiring failed (graphed records "
                       "off; reward loop unaffected): %s", _rs_err)

    # MakerStore (RFP_missions_and_the_maker_model §7.1): Titan's persistent, sovereign
    # model of his Maker — provenance-tagged facts under the Maker hub (Self →
    # SELF_HAS_MAKER → Maker → MAKER_HAS_FACT → MakerFact), single-writer. Bootstrap
    # ensures the Maker hub node exists. Soft: a wiring failure disables the model only.
    maker_store = None
    try:
        from titan_hcl.synthesis.maker_store import MakerStore
        maker_store = MakerStore(store._conn, graph=kuzu_graph_obj, writer=db_writer)
        if kuzu_graph_obj is not None:
            try:
                db_writer.submit_sync(kuzu_graph_obj.spine_ensure_maker_node)
            except Exception as _mk_boot_err:  # noqa: BLE001
                logger.debug("[synthesis_worker] Maker hub bootstrap soft-fail: %s",
                             _mk_boot_err)
        # Seed birth-certificate facts (provenance="birth-cert") — the Maker's known
        # identity from config (X handle, Telegram id, pubkey). High confidence but
        # <1.0 (epistemic honesty). Idempotent: record_fact reinforces on re-boot.
        try:
            _mr = get_params("maker_relationship") or {}
            for _seed_cat, _seed_val in (
                ("x_handle", str(_mr.get("maker_x_handle", "") or "")),
                ("telegram_id", str(_mr.get("maker_telegram_id", "") or "")),
                ("identity_pubkey", str((config or {}).get("maker_pubkey", "") or "")),
            ):
                if _seed_val:
                    maker_store.record_fact(category=_seed_cat, value=_seed_val,
                                            provenance="birth-cert", confidence=0.95)
        except Exception as _seed_err:  # noqa: BLE001
            logger.debug("[synthesis_worker] Maker birth-cert seed soft-fail: %s",
                         _seed_err)
        logger.info("[synthesis_worker] §7.1 MakerStore ready (SELF→MAKER→MAKER_FACT)")
    except Exception as _ms_err:  # noqa: BLE001
        maker_store = None
        logger.warning("[synthesis_worker] MakerStore wiring failed (Maker model off; "
                       "chat unaffected): %s", _ms_err)

    # §7.E (E.2) — the self-verifying prompt→solution cache (sole-writer, synthesis-
    # side). Persists a verified (prompt → answer) so an identical durable re-ask is
    # served literally (zero LLM/oracle) by the agno PromptSignatureReader. Soft.
    prompt_signature_store = None
    try:
        from titan_hcl.synthesis.prompt_signature import PromptSignatureStore
        prompt_signature_store = PromptSignatureStore(
            store._conn,
            faiss_path=os.path.join(_data_dir, "prompt_signature_vectors.faiss"),
            snapshot_path=os.path.join(_data_dir, "prompt_signature_snapshot.json"),
            graph=kuzu_graph_obj, embedder=_shared_embedder, writer=db_writer)
        logger.info("[synthesis_worker] §7.E PromptSignatureStore ready (E.2 cache)")
    except Exception as _ps_err:  # noqa: BLE001
        prompt_signature_store = None
        logger.warning("[synthesis_worker] PromptSignatureStore wiring failed "
                       "(E.2 cache off; routing unaffected): %s", _ps_err)

    # ── §7.B (B.2) — the turn-judge daemon: reward NON-verifiable turns. The
    # TURN_REASONING_RECORD handler pushes FRESH (reasoning_id, prompt, response,
    # action, goal_class) into this bounded queue; the daemon scores them via the
    # LLM TurnJudge (capped per pass = metered) → SELF_LEARN_REWARD{source:llm_judge}.
    # No durable raw-text storage. Idle (zero LLM) where the self_learning flag is
    # off elsewhere — no turns are emitted there, so the queue stays empty.
    import collections as _collections
    turn_judge_queue = _collections.deque(maxlen=512)  # bounded — drops oldest if flooded
    _turn_judge = None
    try:
        _tj_provider = locals().get("provider")
        if _tj_provider is not None:
            import asyncio as _tj_asyncio

            from titan_hcl.synthesis.turn_judge import TurnJudge

            def _turn_judge_llm(prompt, timeout_s, _p=_tj_provider):
                return _tj_asyncio.run(_p.complete(
                    prompt=prompt,
                    system="You are a strict, fair judge. Output only JSON.",
                    temperature=0.2, max_tokens=200, timeout=float(timeout_s))) or ""

            _tj_model = (inference_cfg.get("ollama_cloud_model", "") or "ollama_cloud")
            # P5 co-adaptive teacher config (defaults mirror self_learning_worker
            # _DEFAULTS; the canonical owner is config[synthesis][self_learning]).
            _sl_cfg = get_params("synthesis").get("self_learning", {}) or {}
            _turn_judge = TurnJudge(
                llm_provider=_turn_judge_llm, model_id=str(_tj_model),
                relself_gain=float(_sl_cfg.get("teacher_relself_gain", 1.0)),
                ema_alpha=float(_sl_cfg.get("teacher_relself_ema_alpha", 0.1)))
    except Exception as _tj_err:  # noqa: BLE001
        _turn_judge = None
        logger.warning("[synthesis_worker] TurnJudge wiring failed (B.2 off): %s", _tj_err)
    if _turn_judge is not None:
        # P5 — the co-adaptive teacher reads the emergent level from the
        # `mastery_level_state` SHM slot (self_learning is the sole writer, a
        # DIFFERENT process). flag-off ⇒ level_norm=None ⇒ byte-identical (INV-MC-7).
        _sl_cfg = get_params("synthesis").get("self_learning", {}) or {}
        _tj_coadaptive = bool(_sl_cfg.get("teacher_coadaptive_enabled", True))
        _tj_n_grades = int(_sl_cfg.get("level_n_grades", 10))
        threading.Thread(
            target=_turn_judge_loop,
            args=(turn_judge_queue, _turn_judge, send_queue, name, stop_event,
                  interval_s),
            kwargs={"titan_id": titan_id, "coadaptive": _tj_coadaptive,
                    "n_grades": _tj_n_grades},
            daemon=True, name=f"synthesis-turn-judge-{name}").start()
        logger.info("[synthesis_worker] §7.B TurnJudge daemon started (B.2; "
                    "P5 co-adaptive=%s)", _tj_coadaptive)

    # §7.1 — the Maker-fact extractor daemon (sibling of the turn-judge): when the
    # Maker is speaking (is_maker), a gated post-turn extraction learns durable facts
    # about him → MakerStore. The TURN_REASONING_RECORD handler pushes is_maker turns
    # into maker_fact_queue; the loop pre-filters cheaply, then makes ONE LLM call per
    # survivor. OFF the recv loop (LLM is network I/O). Soft — never breaks chat.
    maker_fact_queue = None
    try:
        _mf_provider = locals().get("provider")
        if _mf_provider is not None and maker_store is not None:
            import asyncio as _mf_asyncio

            from titan_hcl.synthesis.maker_fact_extractor import (
                maker_fact_loop as _maker_fact_loop)

            def _maker_fact_llm(prompt, _p=_mf_provider):
                return _mf_asyncio.run(_p.complete(
                    prompt=prompt,
                    system="You extract durable personal facts a person states about "
                           "themselves. Output ONLY a JSON array.",
                    temperature=0.1, max_tokens=300, timeout=30.0)) or ""

            maker_fact_queue = _collections.deque(maxlen=256)
            threading.Thread(
                target=_maker_fact_loop,
                args=(maker_fact_queue, maker_store, _maker_fact_llm, stop_event,
                      interval_s),
                daemon=True, name=f"synthesis-maker-fact-{name}").start()
            logger.info("[synthesis_worker] §7.1 Maker-fact extractor daemon started")
    except Exception as _mf_err:  # noqa: BLE001
        maker_fact_queue = None
        logger.warning("[synthesis_worker] Maker-fact extractor wiring failed "
                       "(Maker-fact ingestion off; chat unaffected): %s", _mf_err)

    # DK.1 (§7.D-knowledge) — the sovereign LLM-Wiki research→declarative-concept
    # seed daemon. Drains RESEARCH_CONCEPT_SEED items (confirmed+anchored research
    # findings) → declarative `Engram` concept via the single writer path, LLM as
    # librarian-never-author. Bounded queue (drops oldest if flooded — research
    # confirms are rare). Off the recv-loop (the name-call is network I/O). The
    # name_fn reuses the consolidation proposer (propose_fn); deterministic
    # fallback when the proposer is unconfigured/declines.
    research_wiki_queue = _collections.deque(maxlen=256)
    # RFP_worker_telemetry §7.C/C4 — register a component-size provider so the
    # memory sampler records {faiss shard rows, wiki-queue depth} alongside the
    # RssAnon trend → the leak/size curve shows WHICH structure grows. Best-effort
    # (the sampler swallows a provider fault); read-only, off the hot path.
    try:
        _c4_tel = _synth_tel()
        if _c4_tel is not None:
            def _synth_size_provider():
                sizes = {"wiki_queue": len(research_wiki_queue)}
                if synth_vector_store is not None:
                    try:
                        sizes["faiss"] = synth_vector_store.stats()
                    except Exception:
                        pass
                return sizes
            _c4_tel.set_size_provider(_synth_size_provider)
    except Exception:  # noqa: BLE001
        pass
    if engram_store is not None and cgn_bridge is not None:
        from titan_hcl.synthesis.research_wiki import (
            make_research_name_fn, make_contradiction_judge)
        _wiki_name_fn = make_research_name_fn(propose_fn)
        # DK.3 (M3) — the LLM-librarian contradiction adjudicator (YES/NO over two
        # concept names; never authors a fact). Reuses the consolidation provider;
        # None (provider unconfigured) → M3 is skipped (M2/M4 still run).
        _wiki_provider = locals().get("provider")
        _wiki_judge = (make_contradiction_judge(_wiki_provider)
                       if _wiki_provider is not None else None)
        # DK.3/DK.5 tunables — §7.D-knowledge M1/M2/M5; emergent-epoch lifetime +
        # the recall floor DK.4 routes on. `[synthesis.research]` (titan_params).
        _rcfg = get_params("synthesis").get("research", {}) or {}
        _grcfg = get_params("gatekeeper").get(
            "grounded_router", {}) or {}
        _lint_caps = {
            "contradiction_overlap": float(
                _rcfg.get("contradiction_name_overlap", 0.5)),
            "decay_factor": float(_rcfg.get("lint_decay_factor", 0.5)),
            "max_concepts": int(_rcfg.get("lint_max_concepts", 200)),
            "max_contradiction_pairs": int(
                _rcfg.get("lint_max_contradiction_pairs", 8)),
            "max_orphans": int(_rcfg.get("lint_max_orphans", 16)),
        }
        threading.Thread(
            target=_research_wiki_loop,
            args=(research_wiki_queue, engram_store, cgn_bridge, _wiki_name_fn,
                  stop_event, interval_s),
            kwargs={
                "reasoning_store": reasoning_store,   # DK.5 recipe→macro
                "judge_fn": _wiki_judge,              # DK.3 M3 adjudicator
                "attribution": recall_attribution,    # DK.3 M4 orphan signal
                "lifetime_epochs": float(
                    _rcfg.get("volatile_lifetime_epochs", 417.0)),
                "recall_floor": float(
                    _grcfg.get("recall_known_floor", 0.65)),
                "mature_at": int(_rcfg.get("recipe_mature_at", 2)),
                "macro_compose_min": int(_rcfg.get("macro_compose_min", 2)),
                "lint_caps": _lint_caps,
                "dk2_every": int(_rcfg.get("dk2_every", 20)),
                "lint_every": int(_rcfg.get("lint_every", 30)),
                # RFP_titan_research_agent §7.P3 (3c) — the DK.1 loop credits a
                # ground-concept ProceduralSkill when it refines an autonomous-
                # curiosity target Z (sole-writer enqueue, @on_writer).
                "procedural_skill_store": procedural_skill_store,
            },
            daemon=True, name=f"synthesis-research-wiki-{name}").start()
        logger.info("[synthesis_worker] DK.1/DK.3/DK.5 research-wiki+lint+skill "
                    "daemon started (§7.D-knowledge; continuous, not dream-gated; "
                    "M3 judge=%s)", "on" if _wiki_judge else "off")

    # EEL B1 (D-SPEC-153 / INV-Syn-29) — wire the OracleRouter's skill-score
    # capture to the store. At each companion-batch flush, every canonical
    # verdict naming its (goal, tool) is forwarded here → derive (outcome,
    # task-shape) → enqueue an off-hot-path score event (synthesis sole-writer).
    # EEL B1 (D-SPEC-153 / INV-Syn-29) — extracted as a finalize hook so a
    # deferred phase6 re-wire re-runs it once oracle_router comes online
    # post-boot (idempotent via _ran). At boot it runs inline right here.
    _phase6_hooks_ran = {"v": False}
    def _finalize_phase6_hooks():
        if _phase6_hooks_ran["v"]:
            return
        if procedural_skill_store is None or oracle_router is None:
            return
        from titan_hcl.synthesis.goal_class import (
            goal_class as _derive_goal_class,
            task_shape_for_goal as _derive_task_shape,
        )
        # task_type per oracle (the oracle IS the verification domain — §1.0).
        _TASK_TYPE_BY_ORACLE = {
            "coding_sandbox": "computational", "solana_oracle": "procedural",
            "web_api_oracle": "informational", "cgn": "informational",
        }
        _POSITIVE_VERDICTS = frozenset((
            "true", "success", "pass", "passed", "confirmed", "supported",
            "verified", "ok", "correct"))
        _NEGATIVE_VERDICTS = frozenset((
            "false", "fail", "failed", "refuted", "rejected", "error", "incorrect"))

        def _skill_score_sink(*, oracle_id, verdict, parent_tool_call_tx,
                              parent_goal, tool_id):
            try:
                v = str(verdict or "").strip().lower()
                if v in _POSITIVE_VERDICTS:
                    success = True
                elif v in _NEGATIVE_VERDICTS:
                    success = False
                else:
                    # "unknown"/undecided — NOT an oracle-verified outcome; never
                    # score it (INV-EEL-2: oracle-verified, never an assumption).
                    return
                gc = _derive_goal_class(parent_goal)
                tt = _TASK_TYPE_BY_ORACLE.get(str(oracle_id), "procedural")
                ts_shape = _derive_task_shape(tt, tool_id or str(oracle_id), parent_goal)
                procedural_skill_store.enqueue_score_event(
                    oracle_id=str(oracle_id), goal_class=gc, task_shape=ts_shape,
                    success=success, parent_tool_call_tx=parent_tool_call_tx or "")
            except Exception as _sse:
                logger.debug("[synthesis_worker] skill score sink failed: %s", _sse)

        try:
            oracle_router.set_score_event_sink(_skill_score_sink)
            logger.info(
                "[synthesis_worker] EEL B1 skill-score capture wired "
                "(OracleRouter flush → skill_store.enqueue_score_event)")
        except Exception as _sw_err:
            logger.warning(
                "[synthesis_worker] skill-score sink wiring failed: %s", _sw_err)
        _phase6_hooks_ran["v"] = True
    _deferred.register_finalize("phase6", _finalize_phase6_hooks)
    _finalize_phase6_hooks()

    if procedural_skill_store is not None:
        try:
            from titan_hcl.synthesis.procedural_tx_reader import ChainContentHashReader
            from titan_hcl.synthesis.skill_verifier import SkillVerifier
            _chain_content_reader = ChainContentHashReader(chain_dir=chain_dir)

            def _skill_lifecycle_emit(ev: str, payload: dict) -> None:
                try:
                    _send(send_queue, ev, name, "all", payload)
                except Exception:
                    pass

            skill_verifier = SkillVerifier(
                skill_store=procedural_skill_store,
                chain_reader=_chain_content_reader,
                outer_memory_writer=writer,
                bus_emit=_skill_lifecycle_emit,
            )
            logger.info("[synthesis_worker] Phase 8 SkillVerifier ready (INV-Syn-20)")
        except Exception as exc:
            logger.warning(
                "[synthesis_worker] Phase 8 SkillVerifier wiring failed: %s",
                exc, exc_info=True,
            )

    if procedural_skill_store is not None:
        try:
            from titan_hcl.synthesis.llm_judge import LLMJudge
            from titan_hcl.synthesis.procedural_tx_reader import default_procedural_tool_call_reader

            def _llm_judge_call(prompt: str, timeout_s: float) -> str:
                try:
                    import asyncio as _aio
                    from titan_hcl.inference import (
                        get_provider as _get_provider,
                        resolve_internal_provider_name)
                    _inf_cfg = get_params("inference") or {}
                    provider = _get_provider(
                        resolve_internal_provider_name(_inf_cfg), _inf_cfg)
                    # provider.complete is ASYNC — bridge via asyncio.run (same
                    # class of bug as the miner proposer: calling it synchronously
                    # returned an un-awaited coroutine → judge scored 0 TXs →
                    # nothing got scored_by → the miner's Tier-1-verified filter
                    # starved → 0 skills. 2026-06-02.
                    out = _aio.run(provider.complete(
                        prompt=prompt, temperature=0.2, max_tokens=300,
                        timeout=float(timeout_s),
                    ))
                    return out if isinstance(out, str) else (str(out or ""))
                except Exception as e:
                    logger.debug("[synthesis_worker] llm_judge provider failed: %s", e)
                    return ""

            def _judge_bus_emit(ev: str, payload: dict) -> None:
                try:
                    _send(send_queue, ev, name, "all", payload)
                except Exception:
                    pass

            llm_judge = LLMJudge(
                tool_call_reader=lambda since_ts, lim: default_procedural_tool_call_reader(
                    since_ts, lim, chain_dir=chain_dir,
                ),
                llm_provider=_llm_judge_call,
                outer_memory_writer=writer,
                model_id=get_params("inference").get("ollama_cloud_model") or "ollama_cloud_deepseek",
                bus_emit=_judge_bus_emit,
                per_pass_cap=int(skill_cfg.get("llm_judge_per_pass_cap", 200)),
                timeout_s=float(skill_cfg.get("llm_judge_timeout_s", 30.0)),
            )
            logger.info("[synthesis_worker] Phase 8 LLMJudge ready (INV-Syn-21)")
        except Exception as exc:
            logger.warning(
                "[synthesis_worker] Phase 8 LLMJudge wiring failed: %s",
                exc, exc_info=True,
            )

    if procedural_skill_store is not None:
        try:
            from titan_hcl.synthesis.procedural_miner import ProceduralMiner
            from titan_hcl.synthesis.procedural_tx_reader import default_procedural_tool_call_reader

            def _miner_llm_propose(cluster_meta: dict, kind: str):
                try:
                    import asyncio as _aio
                    from titan_hcl.inference import (
                        get_provider as _get_provider,
                        resolve_internal_provider_name)
                    _inf_cfg = get_params("inference") or {}
                    provider = _get_provider(
                        resolve_internal_provider_name(_inf_cfg), _inf_cfg)
                    seq_str = " → ".join(
                        f"{tool}({args_shape})" for tool, args_shape in cluster_meta.get("sequence", [])
                    )
                    prompt = (
                        f"Abstract this recurrent tool-call sequence ({kind}) into a parametrized skill. "
                        f"Output STRICT JSON with keys nl_description (string), executable_spec (object), "
                        f"preconditions (list), postconditions (list). Sequence: {seq_str}. "
                        f"Occurrence count: {cluster_meta.get('occurrence_count')}. Kind: {kind}. "
                        f"If kind==negative, nl_description should start with "
                        f"'Approach X fails for task-shape Y'."
                    )
                    # provider.complete is an ASYNC coroutine — bridge via
                    # asyncio.run (mirrors consolidation_defaults.make_default_
                    # llm_propose). The prior code grabbed `complete` and called
                    # it SYNCHRONOUSLY → returned an un-awaited coroutine →
                    # 'coroutine never awaited' → EVERY skill abstraction failed
                    # (recurrent clusters found but 0 skills compiled). 2026-06-02.
                    text = _aio.run(provider.complete(
                        prompt=prompt,
                        system="You are a procedural-skill abstraction engine. "
                               "Output ONLY strict JSON, no prose.",
                        temperature=0.3, max_tokens=600, timeout=45.0,
                    ))
                    if not text:
                        return None
                    start = text.find("{")
                    end = text.rfind("}")
                    if start < 0 or end <= start:
                        return None
                    return json.loads(text[start:end + 1])
                except Exception as e:
                    # Error-visibility: a silent proposer failure = 0 skills with
                    # no journal trace. Surface it (the recurrent clusters are
                    # real; only the abstraction is failing).
                    logger.warning(
                        "[synthesis_worker] miner_llm_propose failed: %s", e,
                        exc_info=True)
                    return None

            def _miner_bus_emit(ev: str, payload: dict) -> None:
                try:
                    _send(send_queue, ev, name, "all", payload)
                except Exception:
                    pass

            procedural_miner = ProceduralMiner(
                skill_store=procedural_skill_store,
                tool_call_reader=lambda since, lim: default_procedural_tool_call_reader(
                    since, lim, chain_dir=chain_dir,
                ),
                llm_proposer=_miner_llm_propose,
                outer_memory_writer=writer,
                bus_emit=_miner_bus_emit,
                window_hours=int(skill_cfg.get("miner_window_hours", 168)),
                min_seq_len=int(skill_cfg.get("miner_min_seq_len", 2)),
                max_seq_len=int(skill_cfg.get("miner_max_seq_len", 8)),
                min_occurrences=int(skill_cfg.get("miner_min_occurrences", 3)),
                max_skills_per_pass=int(skill_cfg.get("miner_max_skills_per_pass", 10)),
            )
            logger.info("[synthesis_worker] Phase 8 ProceduralMiner ready")
            # Dream-hardening (2026-06-10): the negative-skill LLM abstraction runs
            # on its OWN daemon thread, OFF the dream/writer thread, draining the
            # durable skill_abstraction_queue the miner enqueues into. The LLM call
            # happens off-writer (GIL-released) with retry; results persist via the
            # writer; resumes pending entries on every boot (save/resume). So a slow
            # /timed-out LLM never blocks the dream and the work is never lost.
            _abstraction_thread = threading.Thread(
                target=_skill_abstraction_loop,
                args=(procedural_skill_store, _miner_llm_propose, stop_event,
                      interval_s, name),
                daemon=True, name=f"synthesis-abstraction-{name}")
            _abstraction_thread.start()
            logger.info(
                "[synthesis_worker] dream-hardening: skill-abstraction daemon "
                "started (off-hot-path LLM, durable queue, resumes on boot)")
        except Exception as exc:
            logger.warning(
                "[synthesis_worker] Phase 8 ProceduralMiner wiring failed: %s",
                exc, exc_info=True,
            )

    # ── Phase 9 P9.D/P9.E — repair-fork-on-failure + Tier-2 override ────
    # SkillFailureTracker (consumes the skill-outcome sink → spawns a repair
    # fork at N consecutive failures, §9.3) + UserFeedbackOverride (INV-Syn-24).
    # Soft-fail; filled into the late-bound _skill_outcome_holder so the
    # ToolPlugs' sink (built earlier) drives them.
    skill_failure_tracker: Optional[Any] = None
    user_feedback_override: Optional[Any] = None
    meta_cfg = dict(get_params("synthesis").get("meta", {}) or {})
    if procedural_skill_store is not None:
        try:
            from titan_hcl.synthesis.skill_failure_tracker import SkillFailureTracker
            from titan_hcl.synthesis.user_feedback import UserFeedbackOverride

            def _tracker_bus_emit(ev: str, payload: dict) -> None:
                try:
                    _send(send_queue, ev, name, "all", payload)
                except Exception:
                    pass

            # concept_resolver: map a compiled skill → its parent canonical
            # concept for a repair-fork root. P8 skills compile from tool-call
            # TXs (no direct skill→concept edge yet), so v1 returns None →
            # net-new exploration fork ("repair_skill:<id>") per §9.3 (∅ root).
            # Refinement: root at the spine concept once a skill→concept link
            # exists.
            def _skill_concept_resolver(skill_id: str):
                return None

            # The tracker needs hypothesis_fork_store. Extracted as a finalize
            # hook (idempotent via _ran) so a DEFERRED fork re-wire brings the
            # repair-fork tracker ONLINE mid-session — the tracker rides the
            # late-bound _skill_outcome_holder, so setting it here is live.
            _fork_hooks_ran = {"v": False}

            def _finalize_fork_hooks():
                nonlocal skill_failure_tracker
                if _fork_hooks_ran["v"]:
                    return
                if hypothesis_fork_store is None or procedural_skill_store is None:
                    return
                skill_failure_tracker = SkillFailureTracker(
                    fork_store=hypothesis_fork_store,
                    concept_resolver=_skill_concept_resolver,
                    bus_emit=_tracker_bus_emit,
                    failure_threshold=int(
                        meta_cfg.get("repair_fork_failure_threshold", 3)),
                )
                _skill_outcome_holder["tracker"] = skill_failure_tracker
                _fork_hooks_ran["v"] = True
                logger.info(
                    "[synthesis_worker] Phase 9 repair-fork tracker ONLINE "
                    "(fork_store wired; failure_threshold=%s)",
                    meta_cfg.get("repair_fork_failure_threshold", 3))
            _deferred.register_finalize("forks", _finalize_fork_hooks)
            _finalize_fork_hooks()   # boot inline: builds tracker iff fork_store present

            user_feedback_override = UserFeedbackOverride(
                outer_memory_writer=writer,
                skill_store=procedural_skill_store,
                user_feedback_delta=float(meta_cfg.get("user_feedback_delta", 0.15)),
            )
            # Fill the late-bound holder (store part is fork-independent; the
            # tracker part is set by _finalize_fork_hooks above).
            _skill_outcome_holder["store"] = procedural_skill_store
            logger.info(
                "[synthesis_worker] Phase 9 repair-fork + Tier-2 override ready "
                "(failure_threshold=%s, feedback_delta=%s, tracker=%s)",
                meta_cfg.get("repair_fork_failure_threshold", 3),
                meta_cfg.get("user_feedback_delta", 0.15),
                "on" if skill_failure_tracker is not None else "off(no fork store yet)",
            )
        except Exception as exc:
            logger.warning(
                "[synthesis_worker] Phase 9 P9.D/E wiring failed: %s — "
                "repair-fork + Tier-2 disabled this session", exc, exc_info=True,
            )

    # ── Phase 10 §P10.A/B — Observatory metrics (D-SPEC-PHASE10) ────────
    # SovereigntyRatioMeter (headline) + MetricsAggregator (full bundle →
    # synthesis_metrics_snapshot.json at the recompute tail). INV-Syn-25:
    # observation only. Soft-fail. The meter is recorded from the two
    # unambiguous signals synthesis_worker sees: a cited recall
    # (used_by_llm=True) and a delegated-skill success (skill_outcome_sink);
    # surfaced-not-cited marks a knowledge_moment only. (v1 is item-granular;
    # per-turn denominators are a refinement — the B.6 gate is the trend.)
    sovereignty_meter: Optional[Any] = None
    metrics_aggregator: Optional[Any] = None
    retrieval_latency_ring: Optional[Any] = None
    # Cross-process recall telemetry accumulator (2026-06-01) — fed by
    # RETRIEVAL_SAMPLE events from agno/cognitive recall; read by the chi
    # provider + the message-loop handler (both below). Declared here so it's
    # in scope regardless of the metrics-enabled branch.
    _xproc_chi = {"total_chi_spent": 0.0, "total_evaluations": 0,
                  "total_chi_exhausted": 0}
    metrics_cfg = dict(get_params("synthesis").get("metrics", {}) or {})
    if bool(metrics_cfg.get("metrics_snapshot_enabled", True)):
        try:
            from titan_hcl.synthesis.sovereignty_meter import (
                SovereigntyRatioMeter, boot_seed_from_marks,
            )
            from titan_hcl.synthesis.metrics_aggregator import (
                LatencyRing, MetricsAggregator,
            )

            # G9 (INV-Syn-25 / Phase F): the meter's rolling windows are durable
            # because every mark is persisted to synthesis.duckdb::sovereignty_marks
            # (sole writer = this worker's SynthesisWriter, INV-Syn-28) and replayed
            # on boot. Replaces the v0.22.0 conv-TX boot-seed: the conversation
            # fork's v2 batch envelopes drop per-TX content at seal, so reading
            # `sovereignty` back found 0 — the metric's durable home is synthesis's
            # OWN db (exactly where BRAIN reads the §18 gauge, RFP_brain §12), not
            # the chain envelope. The meter class stays pure; we inject an on_record
            # callback that INSERTs each mark and boot-seed replays in-window rows.
            _seed_window_s = float(metrics_cfg.get(
                "sovereignty_boot_seed_window_s", 7 * 24 * 3600))
            _prune_margin_s = 86400.0  # keep 1 day past the longest window
            _prune_every = int(metrics_cfg.get("sovereignty_marks_prune_every", 2000))
            _prune_state = {"n": 0}
            _persist_mark = None
            try:
                # Schema DDL — serialized on the writer thread (INV-Syn-28).
                # P3: each mark is now (ts, s, e, v) — one per-reply sovereignty
                # score S = 0.7E+0.3V AND its E/V components (so the soul-Chronicle
                # re-source renders the faithful 3-axis narrative without
                # recomputing). One-time migration: a table missing any of
                # `s`/`e`/`v` (the old count-ratio store, or the pre-E/V (ts,s)
                # store) is dropped + recreated. The marks are a rebuildable
                # metric (INV-Syn-25), never Titan data, so discarding old rows
                # is safe — the rolling window refills from new replies.
                def _ensure_marks_schema():
                    cols = {r[0] for r in store._conn.execute(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name = 'sovereignty_marks'").fetchall()}
                    if cols and not {"s", "e", "v"} <= cols:
                        store._conn.execute("DROP TABLE sovereignty_marks")
                    store._conn.execute(
                        "CREATE TABLE IF NOT EXISTS sovereignty_marks "
                        "(ts DOUBLE, s DOUBLE, e DOUBLE, v DOUBLE)")
                db_writer.submit_sync(_ensure_marks_schema)

                def _persist_mark(ts, s, e=0.0, v=0.0):
                    # Fired by the meter OUTSIDE its lock; the actual write is
                    # serialized on the SynthesisWriter. Soft-fail.
                    try:
                        db_writer.submit(lambda: store._conn.execute(
                            "INSERT INTO sovereignty_marks (ts, s, e, v) "
                            "VALUES (?, ?, ?, ?)",
                            [float(ts), float(s), float(e), float(v)]))
                        _prune_state["n"] += 1
                        if _prune_state["n"] % _prune_every == 0:
                            _cut = time.time() - _seed_window_s - _prune_margin_s
                            db_writer.submit(lambda: store._conn.execute(
                                "DELETE FROM sovereignty_marks WHERE ts < ?",
                                [_cut]))
                    except Exception:
                        pass
            except Exception as _ddl_err:
                logger.warning(
                    "[synthesis_worker] G9 sovereignty_marks DDL failed — durable "
                    "reseed disabled this session (live meter still works): %s",
                    _ddl_err)
                _persist_mark = None

            sovereignty_meter = SovereigntyRatioMeter(
                windows=list(metrics_cfg.get("sovereignty_windows", ["24h", "7d", "all"])),
                on_record=_persist_mark,
            )

            # Boot-seed: replay in-window durable marks (writer-serialized read,
            # `_persist=False` so the replay never re-writes). Bounded + soft-fail.
            if _persist_mark is not None:
                def _marks_query_fn(since_ts, limit):
                    try:
                        return db_writer.submit_sync(lambda: store._conn.execute(
                            "SELECT ts, s, e, v FROM sovereignty_marks "
                            "WHERE ts > ? ORDER BY ts ASC LIMIT ?",
                            [float(since_ts), int(limit)]).fetchall())
                    except Exception:
                        return []
                try:
                    _seed = boot_seed_from_marks(
                        sovereignty_meter, _marks_query_fn,
                        since_ts=time.time() - _seed_window_s,
                        cap=int(metrics_cfg.get("sovereignty_boot_seed_cap", 50000)))
                    logger.info(
                        "[synthesis_worker] G9 sovereignty boot-seed (durable marks): "
                        "scanned=%d replies=%d capped=%s",
                        _seed.get("scanned", 0), _seed.get("replies", 0),
                        _seed.get("capped", False))
                    # One-shot boot prune so a long-idle table is trimmed even if
                    # live inserts are sparse.
                    _cut0 = time.time() - _seed_window_s - _prune_margin_s
                    db_writer.submit(lambda: store._conn.execute(
                        "DELETE FROM sovereignty_marks WHERE ts < ?", [_cut0]))
                except Exception as _seed_err:
                    logger.warning(
                        "[synthesis_worker] G9 sovereignty boot-seed skipped "
                        "(non-blocking): %s", _seed_err)

            retrieval_latency_ring = LatencyRing(
                maxlen=int(metrics_cfg.get("retrieval_latency_ring_size", 1000)))

            # Operator-closure telemetry (2026-06-01): the §3 operator RECALL runs
            # in agno_worker (chat) + cognitive_worker (per-epoch), NOT here, so the
            # local `engine_recall._evaluator` is idle (chi=0) and the latency ring
            # was never fed. Cross-process RETRIEVAL_SAMPLE events aggregate the real
            # work into `_xproc_chi` (declared above) + the ring so
            # /v6/synthesis/metrics is honest.
            def _chi_stats_provider() -> dict:
                # chi-budget readout = cross-process recall chi (the real work) +
                # this worker's own evaluator (usually idle). Both summed so the
                # metric reflects ALL evaluator activity fleet-locally (B.5).
                local = {}
                try:
                    ev = getattr(engine_recall, "_evaluator", None)
                    if ev is not None and hasattr(ev, "get_stats"):
                        local = dict(ev.get_stats() or {})
                except Exception:
                    local = {}
                out = dict(local)
                out["available"] = True
                out["total_chi_spent"] = round(
                    float(local.get("total_chi_spent", 0.0))
                    + _xproc_chi["total_chi_spent"], 6)
                out["total_evaluations"] = (
                    int(local.get("total_evaluations", 0))
                    + _xproc_chi["total_evaluations"])
                out["total_chi_exhausted"] = (
                    int(local.get("total_chi_exhausted", 0))
                    + _xproc_chi["total_chi_exhausted"])
                return out

            metrics_snapshot_path = os.path.join(
                os.environ.get("TITAN_DATA_DIR", "data"),
                "synthesis_metrics_snapshot.json")
            metrics_aggregator = MetricsAggregator(
                sovereignty_meter=sovereignty_meter,
                snapshot_path=metrics_snapshot_path,
                data_dir=os.environ.get("TITAN_DATA_DIR", "data"),
                latency_ring=retrieval_latency_ring,
                chi_stats_provider=_chi_stats_provider,
                groundedness_top_n=int(metrics_cfg.get("groundedness_heatmap_top_n", 50)),
            )
            metrics_aggregator.export()  # initial snapshot from boot
            metrics_exporter_holder["fn"] = lambda: metrics_aggregator.export()
            logger.info(
                "[synthesis_worker] Phase 10 metrics ready — sovereignty meter "
                "+ aggregator, snapshot=%s", metrics_snapshot_path)
        except Exception as exc:
            logger.warning(
                "[synthesis_worker] Phase 10 metrics wiring failed: %s — "
                "observability disabled this session", exc, exc_info=True)

    # ── Dream-boundary orchestrator (Option C) ────────────────────────────
    # Replaces the 4 fire-and-forget dispatchers. ONE ordered thread runs the
    # dream passes SEQUENTIALLY so (a) the LLM judge's scored_by writes are
    # durably visible before the miner reads the window (INV-Syn-21 happens-
    # before, enforced by db_writer.flush()), and (b) newly-compiled skills are
    # verified right after mining (INV-Syn-20). Compute/LLM runs on THIS thread;
    # every store handle-op it triggers routes to the single SynthesisWriter
    # thread (the consolidation LLM await holds NO handle), so nothing races.
    # Rate-limited to <=1 orchestration per dream window.
    last_dream_orchestration_ts: float = 0.0
    dream_orchestration_lock = threading.Lock()

    def _maybe_run_dream_passes_async(dream_start_ts: float) -> None:
        nonlocal last_dream_orchestration_ts
        with dream_orchestration_lock:
            if dream_start_ts <= last_dream_orchestration_ts:
                logger.debug(
                    "[synthesis_worker] dream passes already ran for window "
                    "%.3f — skipping", dream_start_ts)
                return
            last_dream_orchestration_ts = dream_start_ts
        window_hours = int(skill_cfg.get("miner_window_hours", 168))
        since_ts = dream_start_ts - window_hours * 3600.0

        def _run_dream_sequence() -> None:
            _dseq_t0 = time.monotonic()
            # Yields the GIL between coarse phases so the heartbeat thread
            # gets a window, and records per-phase timings so the next
            # session knows WHICH step to chunk internally.
            _dseq_y = _PhaseYielder()
            logger.info(
                "[synthesis_worker] DREAM SEQUENCE START (window_since=%.0f) — "
                "compute runs on the synthesis-dream thread", since_ts)
            # 1) Oracle companion-verdict flush FIRST so the just-anchored
            #    verdict refs are in the window the judge + miner read (W6).
            if oracle_router is not None:
                try:
                    flushed = oracle_router.flush_companion_batches()
                    if flushed:
                        logger.info(
                            "[synthesis_worker] oracle companion batches flushed "
                            "at dream boundary: %s", flushed)
                except Exception as e:
                    logger.warning(
                        "[synthesis_worker] companion flush failed: %s", e,
                        exc_info=True)
            # 1b) Affective Grounding Loop §7.B — train the AffectiveNudgeNet on
            #     this wake-cycle's observed emot-delta (Hybrid attribution: each
            #     pending nudge's pre-snapshot vs the post-cycle 8-D grounding V).
            #     Runs INLINE in the single ordered synthesis-dream thread
            #     (INV-Syn-28) — pure numpy (no torch), persists the .npz. Soft:
            #     a failure never affects the rest of the dream sequence.
            if (_affective_runtime is not None
                    and getattr(_affective_runtime.cfg, "enabled", False)
                    and getattr(_affective_runtime.cfg, "net_enabled", False)):
                try:
                    _aff_train = _affective_runtime.train_on_dream()
                    if _aff_train.get("trained"):
                        logger.info(
                            "[synthesis_worker] affective net trained — "
                            "samples=%d skipped=%d loss=%.5f steps=%d "
                            "target_abs_mean=%.4f",
                            _aff_train.get("trained", 0),
                            _aff_train.get("skipped", 0),
                            _aff_train.get("loss", 0.0),
                            _aff_train.get("trained_steps", 0),
                            _aff_train.get("target_abs_mean", 0.0))
                except Exception as e:
                    logger.debug(
                        "[synthesis_worker] affective net train failed: %s", e)
            # 2) LLM judge — scores the tool-call window (INV-Syn-21: BEFORE miner).
            if llm_judge is not None:
                try:
                    summary = llm_judge.score_window(since_ts=since_ts)
                    logger.info(
                        "[synthesis_worker] llm_judge done — tool_calls=%d "
                        "unscored=%d scored=%d llm_calls=%d failures=%d",
                        summary.get("tool_calls_in_window", 0),
                        summary.get("unscored_in_window", 0),
                        summary.get("scored_now", 0),
                        summary.get("llm_calls", 0),
                        summary.get("llm_failures", 0))
                except Exception as e:
                    logger.warning(
                        "[synthesis_worker] llm_judge crashed: %s", e,
                        exc_info=True)
                # Barrier: the judge's scored_by-patch writes must be durably
                # flushed before the miner reads the window (INV-Syn-21).
                try:
                    db_writer.flush()
                except Exception:
                    pass
            _dseq_y.phase("procedural_miner")
            # 3) Procedural miner — now sees a fully-scored window.
            if procedural_miner is not None:
                try:
                    summary = procedural_miner.mine_pass(
                        dream_pass_id=f"dream_{int(dream_start_ts)}")
                    logger.info(
                        "[synthesis_worker] procedural_miner done — txs=%d "
                        "recurrent=%d positive=%d negative=%d llm_calls=%d "
                        "failures=%d",
                        summary.get("txs_scanned", 0),
                        summary.get("clusters_recurrent", 0),
                        summary.get("positive_skills_compiled", 0),
                        summary.get("negative_skills_compiled", 0),
                        summary.get("llm_calls", 0),
                        summary.get("llm_failures", 0))
                except Exception as e:
                    logger.warning(
                        "[synthesis_worker] procedural_miner crashed: %s", e,
                        exc_info=True)
            _dseq_y.phase("skill_verify")
            # 4) Verify newly-compiled skills (INV-Syn-20). Without this pass
            #    verified_at stays NULL forever -> read_for_match(verified_only)
            #    is always empty -> no skill ever delegatable (skills=0 cause b).
            if skill_verifier is not None and procedural_skill_store is not None:
                try:
                    unverified = procedural_skill_store.list_unverified()
                    verified_n = 0
                    for sid in unverified:
                        try:
                            if skill_verifier.verify_skill(sid):
                                verified_n += 1
                        except Exception as e:
                            logger.warning(
                                "[synthesis_worker] verify_skill(%s) failed: %s",
                                sid, e, exc_info=True)
                    if unverified:
                        logger.info(
                            "[synthesis_worker] skill verification — "
                            "candidates=%d verified=%d",
                            len(unverified), verified_n)
                except Exception as e:
                    logger.warning(
                        "[synthesis_worker] skill verification pass failed: %s",
                        e, exc_info=True)
            _dseq_y.phase("consolidation")
            # 5) ConsolidationPass — concept synthesis (independent of skills).
            if consolidation_pass is not None:
                try:
                    result = consolidation_pass.run()
                    logger.info(
                        "[synthesis_worker] consolidation_pass %s done — "
                        "created=%d bumped=%d rejected=%d llm_calls=%d "
                        "txs_mined=%d duration_ms=%.1f",
                        result.pass_id, len(result.concepts_created),
                        len(result.concepts_bumped), result.rejected_clusters,
                        result.llm_calls, result.txs_mined, result.duration_ms)
                    # RFP_worker_telemetry §7.B — consolidation was a prime flap
                    # suspect (DREAM_STATE_CHANGED-gated, O(clusters) on the loop
                    # thread). Record the pass's OWN measured duration (no double
                    # timing) + size-context so the analysis can attribute a stall.
                    try:
                        _t = _synth_tel()
                        if _t is not None:
                            _t.record_stage(
                                "consolidation", float(result.duration_ms),
                                feature="consolidation",
                                created=len(result.concepts_created),
                                bumped=len(result.concepts_bumped),
                                rejected=int(result.rejected_clusters),
                                llm_calls=int(result.llm_calls))
                    except Exception:  # noqa: BLE001
                        pass
                except Exception as e:
                    logger.warning(
                        "[synthesis_worker] consolidation_pass crashed: %s", e,
                        exc_info=True)
            _dseq_y.phase("presence_rollup")
            # 5.5) PresenceRollup fold (RFP_verifiable_autobiographical_presence_memory
            #      §7.B) — fold the current cycle's person_interactions atoms into the
            #      presence_cycle_rollup index (idempotent; raw atoms retained). Soft.
            if presence_rollup is not None:
                try:
                    # BULK: periodic dream-cycle work must not compete head-on with
                    # chat on the single writer. Safe here on this phase's OWN stated
                    # terms — "idempotent; raw atoms retained" — and a refused BULK op
                    # RAISES WriterQueueFull rather than dropping silently
                    # (writer.py:_admit), so a deferral is visible, not lost.
                    with bulk_lane():
                        presence_rollup.fold()
                    # §7.D — refresh the lock-free recall surface the agno PreHook
                    # reads (per-person last-seen + chain_status). Soft.
                        if autobiography_seal is not None:
                            autobiography_seal.export_recall_snapshot()
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "[synthesis_worker] presence_rollup fold failed: %s", e)
            _dseq_y.phase("fork_gc")
            # 6) ForkGC sweep — after consolidation (which may mark new
            #    graduated/abandoned forks the sweep then handles).
            if fork_gc is not None:
                try:
                    # BULK: a GC sweep is re-runnable by definition — dropping one
                    # cycle costs a later sweep, whereas queueing it ahead of chat
                    # costs a user. Deliberately NOT applied to the admin-triggered
                    # sweep (:5391): an operator is blocked on that response, so
                    # deferring it would be a regression, not a courtesy.
                    with bulk_lane():
                        report = fork_gc.sweep(dry_run=not fork_gc_live_mode)
                    logger.info(
                        "[synthesis_worker] fork_gc sweep done — visited=%d "
                        "pruned=%d skipped=%d dropped=%d dry_run=%s",
                        report.forks_visited, report.forks_pruned,
                        report.forks_skipped, report.total_nodes_dropped,
                        report.dry_run)
                except Exception as e:
                    logger.warning(
                        "[synthesis_worker] fork_gc sweep crashed: %s", e,
                        exc_info=True)
            # Per-phase timings, not just a total: the total says "something
            # took 178s", which is useless for deciding WHAT to chunk next.
            logger.info(
                "[synthesis_worker] DREAM SEQUENCE END — %s", _dseq_y.summary())

        threading.Thread(
            target=_run_dream_sequence, name="synthesis-dream",
            daemon=True).start()

    try:
        while True:
            try:
                msg = recv_queue.get(timeout=1.0)
            except Empty:
                # IMPORTANT: do NOT do periodic work here. Periodic work
                # runs in the recompute_loop daemon thread per
                # feedback_recv_queue_except_empty_periodic_trap.md.
                continue

            if msg is None:
                continue

            msg_type = msg.get("type") if isinstance(msg, dict) else None
            payload = msg.get("payload", {}) if isinstance(msg, dict) else {}
            if not isinstance(payload, dict):
                payload = {}

            # ── Phase 11 §11.I.3 — MODULE_PROBE_REQUEST handler ─────────
            if msg_type == MODULE_PROBE_REQUEST and _state_writer is not None:
                try:
                    from titan_hcl.core.probe_dispatcher import (
                        handle_module_probe_request,
                    )
                    handle_module_probe_request(
                        msg,
                        probe_fn=None,
                        send_queue=send_queue,
                        module_name=name,
                        state_writer=_state_writer,
                    )
                except Exception as _probe_err:  # noqa: BLE001
                    logger.warning(
                        "[synthesis_worker] MODULE_PROBE_REQUEST handler "
                        "failed: %s", _probe_err)
                continue

            if msg_type == MODULE_SHUTDOWN:
                logger.info(
                    "[synthesis_worker] MODULE_SHUTDOWN received — exiting "
                    "(events_recorded=%d items_tracked=%d "
                    "bundles_maintained=%d bundles_tracked=%d)",
                    events_recorded, store.items_tracked(),
                    bundles_maintained, bundle_store.entities_tracked())
                break

            if msg_type == KNOWLEDGE_REUSE_HIT:
                # Affective Grounding Loop §7.C chain_reuse — agno reused cached
                # knowledge instead of re-researching (competence-reuse). Note it on
                # the runtime; the drain loop folds the accumulated count into a
                # chain_reuse nudge (chat-active; combines with skill_delegate turns).
                if _affective_runtime is not None:
                    try:
                        _affective_runtime.note_chat_reuse()
                    except Exception:
                        pass
                continue

            if msg_type == MEMORY_RETRIEVAL_USED:
                item_id = payload.get("item_id")
                ts = payload.get("ts")
                if not isinstance(item_id, str) or not isinstance(ts, (int, float)):
                    continue
                # INV-Syn-23 strict cited gate (Phase 9): reinforce ONLY items
                # the LLM actually cited (used_by_llm=True, set by the agno
                # CitedUseDetector). Surfaced-not-cited (False / legacy-missing)
                # is telemetry-only — no record_access, no rich-get-richer
                # runaway (rFP §240). The actr_working_memory_decay contract is
                # the SPEC-correct authority; this gate makes the producer honest.
                # Operator-closure C1: MEMORY_RETRIEVAL_USED is now the per-ITEM
                # REINFORCEMENT signal ONLY (record_access on the cited gate).
                # The knowledge_moment denominator moved to the per-TURN
                # KNOWLEDGE_MOMENT signal below (SPEC §25.9) — recording a moment
                # per surfaced item inflated the denominator N× and crushed the
                # sovereignty ratio. Surfaced-not-cited is telemetry only.
                if payload.get("used_by_llm") is True:
                    with cache_lock:
                        store.record_access(item_id, float(ts))
                    events_recorded += 1
                else:
                    events_surfaced += 1
                continue

            if msg_type == RETRIEVAL_SAMPLE:
                # Operator-closure telemetry (2026-06-01) — a recall ran in
                # agno/cognitive (their own evaluator/ring); fold its latency +
                # chi into THIS worker's §18 metrics so they reflect the real
                # loop. Metrics-only (INV-Syn-25). Soft-fail.
                try:
                    if retrieval_latency_ring is not None:
                        retrieval_latency_ring.record(
                            str(payload.get("fork", "conversation")),
                            str(payload.get("source", "recall")),
                            float(payload.get("latency_ms", 0.0)))
                    _xproc_chi["total_chi_spent"] += float(
                        payload.get("chi_spent", 0.0) or 0.0)
                    _xproc_chi["total_evaluations"] += int(
                        payload.get("evaluations", 0) or 0)
                except Exception:
                    pass
                continue

            if msg_type == MAKER_PRESENCE_VERIFIED:
                # RFP_affective_grounding_loop §7.D (D.2) — a cryptographically-
                # verified Maker interaction on an api-edge channel (web `/chat`
                # D.0 · paired app · TCC `verify_maker_auth`). Drains into the ONE
                # maker_bond signal via the recency-based existential delta (D.3),
                # the SAME path + coherent scale as the on-chain feePayer tap. Soft
                # + flag-gated; only the resolver's verified=True paths publish
                # this event (INV-AFF-HONEST upstream). The on-chain channel does
                # NOT route here — it fires inline in the drain tick.
                if (_affective_runtime is not None
                        and getattr(_affective_runtime.cfg, "enabled", False)
                        and send_queue is not None):
                    try:
                        from titan_hcl.logic.affective_nudge import (
                            SIGNAL_MODULATOR)
                        _ch = str(payload.get("channel", "") or "?")
                        _publish_affective_nudge(
                            send_queue, name, _shm_bank, _affective_runtime,
                            "maker_bond",
                            _affective_runtime.observe_maker_bond(time.time()),
                            SIGNAL_MODULATOR["maker_bond"])
                        logger.debug(
                            "[synthesis_worker] maker_bond tap — channel=%s", _ch)
                    except Exception as _mpv_e:
                        logger.debug(
                            "[synthesis_worker] MAKER_PRESENCE_VERIFIED handler "
                            "failed: %s", _mpv_e)
                # RFP_verifiable_autobiographical_presence_memory §7.A — capture the
                # verified Maker presence as an autobiographical atom (crypto_verified_
                # maker; person_ref = wallet if the api edge supplied it). Independent
                # of the affective tap above; soft.
                if presence_capture is not None:
                    try:
                        presence_capture.record(
                            person_id="maker",
                            evidence_strength="crypto_verified_maker",
                            channel=str(payload.get("channel", "") or ""),
                            person_ref=str(payload.get("person_ref", "") or ""),
                            ts=payload.get("ts"))
                        # §7.D — refresh the recall surface AT CAPTURE so the Maker is
                        # recognizable immediately (recognize-on-validity, no fold-lag).
                        if autobiography_seal is not None:
                            autobiography_seal.export_recall_snapshot()
                    except Exception as _pcm_e:  # noqa: BLE001
                        logger.debug("[synthesis_worker] presence capture (maker) "
                                     "failed: %s", _pcm_e)
                continue

            if msg_type == PERSON_TURN_PRESENCE:
                # RFP_verifiable_autobiographical_presence_memory §7.A — a non-Maker
                # person completed a chat turn (asserted/ device-verified). Capture
                # the autobiographical atom; the agno PostHook SKIPS the Maker (his
                # verified path is MAKER_PRESENCE_VERIFIED above), so no double row.
                if presence_capture is not None:
                    try:
                        _pid = str(payload.get("person_id", "") or "")
                        if _pid:
                            presence_capture.record(
                                person_id=_pid,
                                evidence_strength=str(
                                    payload.get("evidence_strength",
                                                "asserted_identity")
                                    or "asserted_identity"),
                                channel=str(payload.get("channel", "") or ""),
                                person_ref=str(payload.get("person_ref", "") or ""),
                                ts=payload.get("ts"),
                                # §7.F (F.2) — hashed identity helping-signals.
                                did_hash=str(payload.get("did_hash", "") or ""),
                                ip_hash=str(payload.get("ip_hash", "") or ""))
                            # §7.D — refresh the recall surface AT CAPTURE so this
                            # person is recognizable immediately (no fold-lag window).
                            if autobiography_seal is not None:
                                autobiography_seal.export_recall_snapshot()
                    except Exception as _ptp_e:  # noqa: BLE001
                        logger.debug("[synthesis_worker] presence capture (person) "
                                     "failed: %s", _ptp_e)
                continue

            if msg_type == CYCLE_CLOSED:
                # RFP_verifiable_autobiographical_presence_memory §7.C (SEAL) — a
                # circadian cycle CLOSED at the trough (soul_diary owns the latch).
                # Final-fold + Merkle-root the closed cycle's interaction set + emit
                # ONE presence_seal fork-main TX (Titan's own autobiographical act;
                # the timechain seals it on its own cadence — two separate TXs).
                # Idempotent (ledger last_sealed_cycle_id); empty cycle still seals
                # (INV-PAM-NO-GAPS). Soft.
                if autobiography_seal is not None:
                    try:
                        _cid = payload.get("cycle_id")
                        _start = payload.get("start_epoch")
                        _end = payload.get("end_epoch")
                        if _cid is not None and _start is not None and _end is not None:
                            _su = payload.get("start_ts")
                            _eu = payload.get("ts_utc")
                            _utc_range = ([float(_su), float(_eu)]
                                          if _su is not None and _eu is not None
                                          else None)
                            autobiography_seal.seal_closed_cycle(
                                int(_cid), int(_start), int(_end),
                                ts_utc_range=_utc_range)
                            # §7.D — refresh the recall surface (the just-closed
                            # cycle's seal updates chain_status / last-seen).
                            autobiography_seal.export_recall_snapshot()
                        else:
                            logger.warning("[synthesis_worker] CYCLE_CLOSED missing "
                                           "cycle_id/start/end — skipping seal: %s",
                                           payload)
                    except Exception as _cc_e:  # noqa: BLE001
                        logger.warning("[synthesis_worker] CYCLE_CLOSED seal failed: "
                                       "%s", _cc_e, exc_info=True)
                continue

            if msg_type == TIMECHAIN_SEALED:
                # RFP presence §7.C step 5 — a fork block sealed. If it is FORK_MAIN,
                # every WIRED presence seal emitted at/before its ts is now anchored
                # (seal_fork seals ALL pending fork-main TXs) → flip CHAINED + record
                # the block. Cheap no-op for non-main forks + when no WIRED entries.
                if (autobiography_seal is not None
                        and str(payload.get("fork", "")) == "main"):
                    try:
                        _upg = autobiography_seal.note_fork_main_sealed(
                            int(payload.get("block_height", 0)),
                            str(payload.get("block_hash", "")),
                            float(msg.get("ts", 0.0) or 0.0))
                        # §7.D — a WIRED→CHAINED flip changes the recall surface's
                        # chain_status/anchor; refresh it when something upgraded.
                        if _upg:
                            autobiography_seal.export_recall_snapshot()
                    except Exception as _ts_e:  # noqa: BLE001
                        logger.debug("[synthesis_worker] TIMECHAIN_SEALED CHAINED "
                                     "update failed: %s", _ts_e)
                continue

            if msg_type == KNOWLEDGE_MOMENT:
                # RFP_worker_telemetry §7.C/C1 — this is the direct, in-turn
                # agno→synthesis edge: agno_worker stamps the chat turn's
                # trigger_id on the KNOWLEDGE_MOMENT payload; recording it on this
                # handler's op_events lets `analyze --trace <id>` join one turn's
                # agno prehook ops to the synthesis op it caused (cross-worker).
                _km_trigger_id = payload.get("trigger_id")
                _km_op_t0 = time.monotonic()
                # P3 (RFP_synthesis_decision_authority) — the per-TURN post-LLM
                # event (the RFP's CHAT_TURN_COMPLETE, realized on this existing
                # non-blocking topic) now carries `s_reply` = the ONE sovereignty
                # score 0.7E+0.3V, computed agno-side at the OVG boundary. The
                # meter records it as one per-reply mark (rolling-mean S). The
                # recall-attribution leg below is unchanged.
                _km_ts = payload.get("ts")
                if not isinstance(_km_ts, (int, float)):
                    _km_ts = time.time()
                if sovereignty_meter is not None:
                    _s_reply = payload.get("s_reply")
                    if isinstance(_s_reply, (int, float)):
                        # E/V components ride the same event (chronicle re-source
                        # 3-axis). Absent/old emitters → 0.0, only zeroing the
                        # rolling-E/V projection, never the headline S.
                        _e_reply = payload.get("e_reply")
                        _v_reply = payload.get("v_reply")
                        _e_reply = float(_e_reply) if isinstance(
                            _e_reply, (int, float)) else 0.0
                        _v_reply = float(_v_reply) if isinstance(
                            _v_reply, (int, float)) else 0.0
                        try:
                            sovereignty_meter.record_reply(
                                float(_s_reply), float(_km_ts),
                                e=_e_reply, v=_v_reply)
                        except Exception:
                            pass
                # §7.E.0 — per-Engram citation attribution (OFF the chat hot path):
                # resolve the surfaced + cited tx_hash sets → their latest Engram(s)
                # and record recall-citation (feeds the live `fluent` axis + §7.E's
                # `(axes_at_recall, cited?)` reward). Independent of the meter; soft.
                if recall_attribution is not None:
                    try:
                        recall_attribution.record_recall(
                            payload.get("surfaced_tx") or [],
                            payload.get("cited_tx") or [],
                            float(_km_ts))
                    except Exception:
                        pass
                # §7.C/C1 — record the op stamped with the turn's trigger_id.
                try:
                    _t = _synth_tel()
                    if _t is not None:
                        _t.record_stage(
                            "knowledge_moment",
                            (time.monotonic() - _km_op_t0) * 1000.0,
                            feature="recall", trigger_id=_km_trigger_id)
                except Exception:  # noqa: BLE001
                    pass
                continue

            if msg_type == CGN_CONCEPT_GROUNDED:
                # Inner↔Outer Felt-Teaching Bridge §7.2 — event-sourced CGN
                # grounded-set. cgn_worker emits this when a concept matures across
                # ≥2 consumers (cgn_worker.py:877; payload {concept_id, consumers,
                # first_consumer, felt_centroid}). We absorb the concept_id (the Object
                # label) into FeltBridge's durable grounded-set so the next dream no
                # longer flags it as a felt-gap. CGN-felt RFP Phase B — also absorb the
                # felt_centroid (G18 read-down) so the producer can do a true
                # felt-vector frame_dependent comparison. G18: fire-and-forget event
                # consumption — NEVER a sync RPC into cgn_worker. Soft.
                if felt_bridge is not None:
                    try:
                        felt_bridge.record_grounded(
                            payload.get("concept_id"),
                            felt_centroid=payload.get("felt_centroid"))
                    except Exception:
                        pass
                continue

            if msg_type == TOOL_CALL_VERDICT_RECORD:
                # ── pattern_logic feed (RFP_pattern_logic §7.1) — ADDITIVE, try-
                # wrapped, dst="all". Broadcast the verified-transition so the
                # pattern_logic_worker (separate process) can observe the outer
                # substrate. Fires before any branch below so it is independent of
                # this handler's own control flow; cannot affect it. Only true/false
                # verdicts (not "unknown") are real transitions.
                try:
                    _pl_v = str(payload.get("verdict", ""))
                    if _pl_v in ("true", "false"):
                        _pl_ctx = (str(payload.get("parent_goal", "") or "")
                                   or str(payload.get("tool_id", "") or "")
                                   or str(payload.get("oracle_id", "") or ""))
                        if _pl_ctx:
                            send_queue.put_nowait({
                                "type": bus.VERIFIED_TRANSITION, "src": name,
                                "dst": "pattern_logic", "ts": time.time(),
                                "payload": {
                                    "context": _pl_ctx,
                                    "frame": str(payload.get("parent_goal", "") or "")
                                    or "general",
                                    "oracle_id": str(payload.get("oracle_id", "") or ""),
                                    "tool_id": str(payload.get("tool_id", "") or ""),
                                    "verdict": _pl_v == "true",
                                    "substrate": "outer",
                                    "source": "tool_verdict",
                                },
                            })
                            logger.info("[synthesis_worker] pattern_logic feed → "
                                        "VERIFIED_TRANSITION emit ctx=%r verdict=%s",
                                        _pl_ctx[:40], _pl_v)
                except Exception:
                    pass
                # Operator-closure C2 (W7) — a chat-time self-oracle tool
                # (coding_sandbox in agno) shipped its pre-computed verdict.
                # Buffer it into the OracleRouter companion buffer for the
                # dream-boundary OracleVerdictBatch flush (→ §A.6 coverage).
                # No plug re-run; the tool already verified by executing.
                if oracle_router is None:
                    continue
                _ptx = payload.get("parent_tool_call_tx")
                if not isinstance(_ptx, str) or not _ptx:
                    continue
                _tcv_oracle = str(payload.get("oracle_id", "coding_sandbox"))
                _tcv_tool = str(payload.get("tool_id", "") or "")
                # EEL B1 (2026-06-16): chat-driven tool verdicts arrive with an EMPTY
                # parent_goal, so the companion-flush dropped them
                # (oracle_router.py: `if not e.parent_goal: continue`) → skill_score's
                # source was dry, the affective skill_score signal NEVER fired. Give
                # the verdict a non-empty goal so it forms an outcome key and scores:
                # the prompt-derived goal_class when present (parent_goal carries the
                # prompt on populated paths), else fall back to the tool/oracle used
                # ("competence at using <tool>"). The affective tally is rate-based,
                # so any stable key suffices; tool-use verdicts are occasional, so
                # skill_score stays an honest, sparse competence signal.
                _tcv_goal = str(payload.get("parent_goal", "") or "") \
                    or _tcv_tool or _tcv_oracle
                try:
                    oracle_router.record_companion_verdict(
                        parent_tool_call_tx=_ptx,
                        oracle_id=_tcv_oracle,
                        verdict=str(payload.get("verdict", "unknown")),
                        evidence_ref=str(payload.get("evidence_ref", "")),
                        latency_ms=int(payload.get("latency_ms", 0) or 0),
                        fork="procedural",
                        # EEL B1 — carry goal+tool so the flush can form the
                        # (outcome, task-shape) skill-score event (INV-Syn-29).
                        parent_goal=_tcv_goal,
                        tool_id=_tcv_tool,
                    )
                except Exception as _tcv_err:
                    logger.debug(
                        "[synthesis_worker] tool-call verdict record failed: %s",
                        _tcv_err)
                # ── §9.3 — if this tool call executed a DELEGATED skill (agno
                # stashed its skill_id → parent_skill_id rode the verdict here),
                # feed the SkillFailureTracker so 3 consecutive failures spawn a
                # repair fork → bump_version. The synthesis-side plug fires its own
                # in-process sink (tools/base.py:232); the agno plug has none, so we
                # close the loop here, on the verdict the agno self-oracle already
                # ships (BUG-SKILLFAILURETRACKER-PARENT-SKILL-ID-UNSET, 2026-06-22).
                _tcv_skill_id = str(payload.get("parent_skill_id", "") or "")
                if _tcv_skill_id:
                    _skill_outcome_sink(
                        _tcv_skill_id,
                        str(payload.get("verdict", "")) == "true")
                # ── §7.E (E.2) — cache the verified (prompt → answer) as a
                # PromptSignature so an identical DURABLE re-ask is served literally
                # (zero LLM/oracle) by the agno reader. Fires on ANY true tool
                # verdict carrying a result + the prompt; durable/volatile via the
                # DK.3-shared research_volatility seam (volatile values are stored but
                # the reader never serves them literally). Off the hot path; soft.
                if (prompt_signature_store is not None
                        and str(payload.get("verdict", "")) == "true"):
                    try:
                        from titan_hcl.synthesis.research_volatility import (
                            classify_volatility)
                        _e2_ans = str(payload.get("result_summary", "") or "")
                        _e2_prompt = str(payload.get("parent_goal", "") or "")
                        if _e2_ans and _e2_prompt:
                            # created_epoch=0.0 is the grandfather/evergreen marker —
                            # CORRECT for E.2: the reader never TTL-expires a DURABLE
                            # literal (only volatile decays, and volatile is never
                            # served literally → it re-fetches via E.3). The emergent-
                            # epoch helper (`_now_epoch`) is a nested closure NOT in
                            # this handler's scope (the live NameError that silently
                            # killed EVERY E.2 write, root-caused 2026-06-13).
                            prompt_signature_store.write_signature(
                                prompt=_e2_prompt, literal_answer=_e2_ans,
                                solved_by=str(_ptx),
                                durability=classify_volatility(_e2_prompt),
                                created_epoch=0.0)
                    except Exception:  # noqa: BLE001
                        # WARNING (not debug): this except guards a real write — a
                        # silent debug here hid a _now_epoch NameError that killed
                        # EVERY E.2 write (2026-06-13). A swallowed write-path error
                        # must be visible. `exc_info` carries the full traceback.
                        logger.warning(
                            "[synthesis_worker] E.2 prompt-signature write FAILED "
                            "(cache not populated this turn)", exc_info=True)
                # ── RFP_synthesis_self_learning_meta_reasoning v1.1 / C1 ──
                # If this verdict carries an OuterMetaPolicy decision (the
                # policy-driven ToolBackstop path), emit the reward to the
                # self_learning worker AT VERDICT-TIME (continuous, NOT
                # dream-gated — INV-OML-12). The verdict is already final here
                # (the tool executed); decision+outcome travel together so no
                # cross-process join is needed.
                _decision_feats = payload.get("features")
                if _decision_feats is not None:
                    try:
                        from titan_hcl.synthesis.goal_class import goal_class as _goal_class_fn
                        from titan_hcl.synthesis.outer_meta_policy import OUTER_ACTIONS
                        _gc = _goal_class_fn(str(payload.get("parent_goal", "") or ""))
                        _reward = 1.0 if str(payload.get("verdict", "")) == "true" else -1.0
                        # ON-POLICY credit (§24.7, 2026-06-12): credit `tool` ONLY
                        # when the POLICY actually chose tool. Previously off-policy —
                        # every coding_sandbox verdict (incl. an OVG VERIFICATION fired
                        # on a turn the policy routed to direct/research/IDK) trained
                        # `tool`, hijacking the policy's choice and relentlessly
                        # re-collapsing it to always-tool (live-verified 2026-06-12:
                        # only `tool`'s baseline ever moved). When the policy chose a
                        # non-tool action, the sandbox ran purely as correctness
                        # VERIFICATION → it does NOT train `tool`; the policy's actual
                        # action is credited via the turn path (TURN_REASONING_RECORD →
                        # turn-judge). The §24.7 structural-oracle idle exploration now
                        # provides the cold-start bootstrap the off-policy attribution
                        # used to.
                        _tool_action = OUTER_ACTIONS.index("tool")
                        _policy_action = payload.get("action")
                        _on_policy_tool = (_policy_action is not None
                                           and int(_policy_action) == _tool_action)
                        if _on_policy_tool:
                            _send(send_queue, SELF_LEARN_REWARD, name, "self_learning", {
                                "features": list(_decision_feats),
                                "action": _tool_action,
                                "reward": _reward,
                                "goal_class": _gc,
                                "oracle_id": str(payload.get("oracle_id", "") or ""),
                                "policy_action": _policy_action,  # telemetry
                                "parent_tool_call_tx": _ptx,
                            })
                            # C1 (INV-OML-11): graph the per-use Reasoning record under
                            # SELF → LEARNING → REASONING (DuckDB + FAISS + Kuzu), keyed
                            # by the tool_call_tx (the SC-search DEREF pointer). Soft.
                            if reasoning_store is not None:
                                reasoning_store.record_tool_use(
                                    reasoning_id=str(_ptx), goal_class=_gc, action="tool",
                                    oracle_id=str(payload.get("oracle_id", "") or ""),
                                    verdict=str(payload.get("verdict", "") or ""),
                                    reward=_reward, features=list(_decision_feats),
                                    signature_text=str(payload.get("parent_goal", "") or ""),
                                    recipe_json=str(payload.get("recipe_json", "") or ""))  # §7.E E1.1
                        elif (_policy_action is not None
                              and str(payload.get("verdict", "")) == "false"):
                            # ── Fix 1 (§24.10) — CORRECTNESS-aware credit ──────────
                            # The policy chose a NON-tool action AND the OVG POST-
                            # backstop had to SALVAGE its numeric claim: verdict=="false"
                            # ⇒ the chosen action's answer was WRONG and `coding_sandbox`
                            # computed the right value. So `tool` was the right action by
                            # OUTCOME (not the turn-judge's QUALITY score). Reward by the
                            # verification outcome, not plausibility: credit `tool` (+1,
                            # it worked) AND penalize the chosen action (−1, it failed).
                            # This kills the "wrong direct/research answer to a computable
                            # prompt earns +reward → collapse" the live T3 soak proved
                            # (2026-06-12). Scoped to wrong NUMERIC answers only — a
                            # conversational `direct` turn has no numeric claim, so the
                            # post-backstop never runs ⇒ verdict=="" ⇒ this never fires.
                            # (verdict=="true" → the chosen action's answer was fine →
                            # keep §24.8: the sandbox ran as pure VERIFICATION, train
                            # nothing here; the turn-judge credits the chosen action.)
                            for _m in _correctness_aware_reward_msgs(
                                    decision_feats=_decision_feats,
                                    policy_action=_policy_action,
                                    tool_action=_tool_action, goal_class=_gc,
                                    oracle_id=str(payload.get("oracle_id", "") or ""),
                                    parent_tool_call_tx=_ptx):
                                _send(send_queue, SELF_LEARN_REWARD, name,
                                      "self_learning", _m)
                            # C1: graph the salvage as a verified tool-use (the value the
                            # sandbox computed IS correct — verdict "true" for tool).
                            if reasoning_store is not None:
                                reasoning_store.record_tool_use(
                                    reasoning_id=str(_ptx), goal_class=_gc, action="tool",
                                    oracle_id=str(payload.get("oracle_id", "") or ""),
                                    verdict="true", reward=1.0,
                                    features=list(_decision_feats),
                                    signature_text=str(payload.get("parent_goal", "") or ""),
                                    recipe_json=str(payload.get("recipe_json", "") or ""))  # §7.E E1.1
                    except Exception as _sl_err:
                        logger.debug(
                            "[synthesis_worker] self-learn reward/record emit failed: %s",
                            _sl_err)
                continue

            if msg_type == TURN_REASONING_RECORD:
                # Failure-replay chat-pause signal: a chat turn just completed →
                # stamp the shared clock so the background revisit driver yields the
                # box to live users (resource contention) and resumes when quiet.
                _chat_activity["ts"] = time.time()
                # §7.B (C1′ + B.2): a NON-verifiable turn (direct/research/IDK; no
                # oracle). (1) graph a Reasoning(kind='turn') record (reward=NULL,
                # a deref-able thought — INV-OML-11); (2) enqueue the FRESH (prompt,
                # response) for the turn-judge daemon (B.2) → SELF_LEARN_REWARD,
                # scored off the recv loop. Single-writer (INV-Syn-19/28).
                try:
                    _rid = str(payload.get("reasoning_id", "") or "")
                    _act_idx = payload.get("action")
                    try:
                        from titan_hcl.synthesis.outer_meta_policy import OUTER_ACTIONS
                        _act = (OUTER_ACTIONS[int(_act_idx)]
                                if _act_idx is not None else "")
                    except Exception:
                        _act = ""
                    # Affective Grounding Loop §7.C — chain_reuse: a `skill_delegate`
                    # turn is an OUTER competence-reuse (a learned skill matched →
                    # reuse, no re-run). Note it on the runtime; the drain loop folds
                    # the accumulated count into a chain_reuse nudge (chat-active).
                    if _act == "skill_delegate" and _affective_runtime is not None:
                        try:
                            _affective_runtime.note_chat_reuse()
                        except Exception:
                            pass
                    if _rid and reasoning_store is not None:
                        reasoning_store.record_turn(
                            reasoning_id=_rid,
                            goal_class=str(payload.get("goal_class", "") or ""),
                            action=_act,
                            features=list(payload.get("features") or []),
                            signature_text=str(payload.get("prompt", "") or ""))
                    if _rid:
                        turn_judge_queue.append({
                            "reasoning_id": _rid,
                            "prompt": str(payload.get("prompt", "") or ""),
                            "response": str(payload.get("response", "") or ""),
                            "action": _act or "direct",
                            "goal_class": str(payload.get("goal_class", "") or ""),
                            # §7.2 — carried so the judge-deferred `conversation`
                            # episode can link to the interlocutor + skip the Maker.
                            "user_id": str(payload.get("user_id", "") or ""),
                            "is_maker": bool(payload.get("is_maker", False)),
                            # B.2 — carried so the turn-judge can attribute its quality
                            # reward to the model the router served (MODEL_QUALITY_FEEDBACK).
                            "served_model": str(payload.get("served_model", "") or ""),
                        })
                    # §7.2 — conversation_context working-memory leg (the 2nd deferred
                    # WM item-type). UNGATED + per-turn (unlike the judge-deferred,
                    # gated `conversation` episode): cognitive_worker must always know
                    # the CURRENT interlocutor for reasoning.get_context(). Targeted,
                    # coalesced per-interlocutor, soft. Mirrors WORD_LEARNED→active_word.
                    try:
                        from titan_hcl.bus import emit_turn_context as _emit_tc
                        _emit_tc(send_queue, name,
                                 str(payload.get("user_id", "") or ""),
                                 goal_class=str(payload.get("goal_class", "") or ""),
                                 is_maker=bool(payload.get("is_maker", False)))
                    except Exception as _tc_emit_err:  # noqa: BLE001
                        logger.debug("[synthesis_worker] TURN_CONTEXT emit "
                                     "failed: %s", _tc_emit_err)
                    # §7.1 — if the MAKER is speaking, also queue the turn for the
                    # Maker-fact extractor (gated + LLM off the recv loop).
                    if (_rid and bool(payload.get("is_maker"))
                            and maker_fact_queue is not None):
                        maker_fact_queue.append(
                            {"prompt": str(payload.get("prompt", "") or "")})
                        # Observability — the gate now OPENS for Maker turns (was
                        # dead fleet-wide; BUG-MAKER-FACT-EXTRACTOR-GATE-DEAD). No
                        # PII: logs only that a Maker turn was enqueued, not content.
                        logger.info(
                            "[MakerFact gate] Maker turn enqueued for fact "
                            "extraction (is_maker=True, rid=%s)", _rid)
                except Exception as _tr_err:
                    logger.debug("[synthesis_worker] turn record/judge-enqueue "
                                 "failed: %s", _tr_err)
                continue

            if msg_type == MAKER_ASSESSMENT_RECORD:
                # §7.B (B.3): a MAKER rating → graph a MakerAssessment bond record
                # under SELF (SELF_HAS_MAKER_ASSESSMENT) + DuckDB scalars, via the
                # single writer. The reward itself already rode SELF_LEARN_REWARD to
                # self_learning (with the maker weight). Maker-only (endpoint-gated).
                try:
                    if reasoning_store is not None:
                        _mrid = str(payload.get("reasoning_id", "") or "")
                        if _mrid:
                            reasoning_store.record_maker_assessment(
                                reasoning_id=_mrid,
                                score=float(payload.get("score", 0.0) or 0.0),
                                scale=str(payload.get("scale", "") or ""),
                                reward=float(payload.get("reward", 0.0) or 0.0),
                                turn_summary=str(payload.get("turn_summary", "") or ""))
                except Exception as _ma_err:
                    swallow_warn('[synthesis_worker] maker_assessment write failed', _ma_err,
                                 key="modules.synthesis_worker.maker_assessment_write_failed", throttle=100)
                continue

            if msg_type == MAKER_FACT_RECORD:
                # §7.1: a fact ABOUT the Maker (from the gated post-turn extractor) →
                # persist a provenance-tagged MakerFact under the Maker hub (DuckDB +
                # Kuzu), via the single writer. Dynamic placement (reinforce vs version)
                # is inside MakerStore.record_fact. Sovereign + epistemic-honest. Soft.
                try:
                    if maker_store is not None:
                        _cat = str(payload.get("category", "") or "")
                        _val = str(payload.get("value", "") or "")
                        if _cat and _val:
                            maker_store.record_fact(
                                category=_cat, value=_val,
                                provenance=str(payload.get("provenance", "maker-told")
                                               or "maker-told"),
                                confidence=float(payload.get("confidence", 0.7) or 0.7),
                                source_turn=str(payload.get("source_turn", "") or ""))
                except Exception as _mf_err:
                    swallow_warn('[synthesis_worker] maker_fact write failed', _mf_err,
                                 key="modules.synthesis_worker.maker_fact_write_failed", throttle=100)
                continue

            if msg_type == bus.FAILED_ATTEMPT_ENQUEUE:
                # Unified failure-replay (EEL-B2/P9): agency's P8.2 corrector EXHAUSTED
                # on a new autonomous problem → queue it for an idle revisit. Synthesis
                # is the sole writer (INV-Syn-19/INV-OML-8).
                if failed_attempt_store is None:
                    continue
                try:
                    failed_attempt_store.enqueue(
                        problem=str(payload.get("problem", "")),
                        goal_class=str(payload.get("goal_class", "")),
                        action=str(payload.get("action", "") or ""),
                        helper=str(payload.get("helper", "") or ""),
                        intent_seed=payload.get("intent_seed"),
                        features=payload.get("features"),
                        attempt_history=payload.get("attempt_history"),
                        why_failed=str(payload.get("why_failed", "") or ""),
                        known_target=payload.get("known_target"),
                    )
                except Exception as _fae_err:  # noqa: BLE001
                    logger.debug("[synthesis_worker][fail-replay] enqueue failed: %s",
                                 _fae_err)
                continue

            if msg_type == bus.FAILED_ATTEMPT_REVISIT_RESULT:
                # Unified failure-replay (EEL-B2/P9): the agency corrector reported a
                # revisit outcome. On SOLVED → SINK 1 (EEL-G3): anchor a POSITIVE
                # corrected skill cell (a competence that never existed live) + mark
                # the row resolved. Else → bump (back to pending) / abandon after
                # max_revisits. (SINK 2 — the boosted IQL reward — already rode the
                # agency's SELF_LEARN_REWARD emit.)
                if failed_attempt_store is None:
                    continue
                _pid = str(payload.get("problem_id", "") or "")
                if not _pid:
                    continue
                _solved = bool(payload.get("solved"))
                try:
                    if _solved:
                        _skill_id = ""
                        if procedural_skill_store is not None:
                            try:
                                from titan_hcl.synthesis.skill_store import (
                                    compute_skill_id)
                                _o = str(payload.get("oracle_id", "") or "")
                                _g = str(payload.get("goal_class", "") or "")
                                _ts = str(payload.get("task_shape", "") or "")
                                if _o and _g and _ts:
                                    procedural_skill_store.enqueue_score_event(
                                        oracle_id=_o, goal_class=_g, task_shape=_ts,
                                        success=True)
                                    _skill_id = compute_skill_id(_o, _g)
                            except Exception as _sk_err:  # noqa: BLE001
                                logger.debug("[synthesis_worker][fail-replay] skill "
                                             "anchor failed: %s", _sk_err)
                        failed_attempt_store.mark_resolved(_pid, skill_id=_skill_id)
                        logger.info("[synthesis_worker][fail-replay] RESOLVED %s → "
                                    "skill=%s (EEL-G3 corrected skill anchored)",
                                    _pid, _skill_id or "-")
                    else:
                        _status = failed_attempt_store.bump_attempt(
                            _pid, correction=str(payload.get("correction", "") or ""),
                            verdict="unsolved")
                        logger.info("[synthesis_worker][fail-replay] revisit unsolved "
                                    "%s → %s", _pid, _status)
                except Exception as _far_err:  # noqa: BLE001
                    logger.debug("[synthesis_worker][fail-replay] result handler "
                                 "failed: %s", _far_err)
                continue

            if msg_type == bus.AUTONOMOUS_SKILL_SCORE:
                # P1 (BUG-AUTONOMOUS-SUCCESS-NO-SKILL-CELL, 2026-06-20): a FRESH
                # (non-revisit) autonomous routing outcome from agency's P8 judge →
                # enqueue a skill_score_event so autonomous tool-use forms skill cells
                # (not only chat tool-use). Mirrors the revisit Sink-1 enqueue; synthesis
                # is the sole writer (INV-Syn-19). Idempotent on the event content-hash.
                if procedural_skill_store is not None:
                    try:
                        _o = str(payload.get("oracle_id", "") or "")
                        _g = str(payload.get("goal_class", "") or "")
                        _ts = str(payload.get("task_shape", "") or "")
                        if _o and _g and _ts:
                            procedural_skill_store.enqueue_score_event(
                                oracle_id=_o, goal_class=_g, task_shape=_ts,
                                success=bool(payload.get("success")))
                    except Exception as _ass_err:  # noqa: BLE001
                        logger.debug("[synthesis_worker][P1] autonomous skill "
                                     "score enqueue failed: %s", _ass_err)
                # ── pattern_logic feed (RFP_pattern_logic §7.1) — ADDITIVE, try-
                # wrapped. An autonomous skill outcome is a verified-transition
                # (success → TRUE) — broadcast it for pattern_logic_worker.
                try:
                    _pl_g = str(payload.get("goal_class", "") or "")
                    if _pl_g:
                        send_queue.put_nowait({
                            "type": bus.VERIFIED_TRANSITION, "src": name,
                            "dst": "pattern_logic", "ts": time.time(),
                            "payload": {
                                "context": _pl_g,
                                "frame": _pl_g,
                                "oracle_id": str(payload.get("oracle_id", "") or ""),
                                "tool_id": str(payload.get("task_shape", "") or ""),
                                "verdict": bool(payload.get("success")),
                                "substrate": "outer",
                                "source": "skill_score",
                            },
                        })
                except Exception:
                    pass
                continue

            if msg_type == bus.RESEARCH_CONFIRMED:
                # P3 (BUG-RESEARCH-LANE-NOT-IN-SKILLSTORE, 2026-06-20): the user
                # CONFIRMED a researched answer → the informational oracle fired
                # (§1.0; INV-EEL-2 oracle-verified). Mint a positive ProceduralSkill
                # cell so the research QUERY-shape becomes delegatable (EEL §1.3:
                # "the research query-shape ... accrues +1s → becomes a positive
                # skill"). Keyed on goal_class(user_prompt) — the QUERY, not the
                # answer-content (DK.5 only has content) — so match_procedural_skill
                # (semantic recall on the incoming goal_text) recalls it for future
                # like goals. Per confirmed use (accrues +1s). Synthesis sole-writer
                # (INV-Syn-19); idempotent on the event content-hash (parent=node_id).
                # Additive: memory_worker still promotes the FACT off the same event.
                if procedural_skill_store is not None:
                    try:
                        _q = str(payload.get("user_prompt", "") or "")
                        _src = str(payload.get("acquired_source", "") or "")
                        if _q and _src:
                            from titan_hcl.synthesis.goal_class import (
                                goal_class as _gcf, task_shape_for_goal as _tsf)
                            # pass the event ts so a REPLAYED RESEARCH_CONFIRMED
                            # (same node_id + ts) dedups on the content-hash event_id,
                            # while genuinely distinct confirmations still accrue +1s.
                            _ets = payload.get("ts")
                            procedural_skill_store.enqueue_score_event(
                                oracle_id="web_api_oracle",
                                goal_class=_gcf(_q),
                                task_shape=_tsf("informational", _src, _q),
                                success=True,
                                parent_tool_call_tx=str(
                                    payload.get("node_id", "") or ""),
                                ts=float(_ets) if _ets is not None else None)
                    except Exception as _rcs_err:  # noqa: BLE001
                        logger.debug("[synthesis_worker][P3] research skill enqueue "
                                     "failed: %s", _rcs_err)
                continue

            if msg_type == SELF_LEARN_MACRO_READY:
                # S2 (INV-OML-11): the self_learning worker distilled a winning
                # macro-strategy → persist it as a `Reasoning(kind='macro_strategy')`
                # node under SELF → LEARNING → REASONING via the single writer.
                if reasoning_store is None:
                    continue
                try:
                    _gc = str(payload.get("goal_class", "") or "")
                    _action = str(payload.get("action_name", "tool") or "tool")
                    _rid = str(payload.get("label") or f"macro::{_gc}")
                    _ucount = int(payload.get("use_count", 1))
                    # §7.D D.1 — provenance: the macro's verified tool_use leaves
                    # (the worker has no leaf ids; they live in this store). The
                    # payload may carry explicit child composite ids (D.4b
                    # macro-of-macros); else join the leaves by (goal_class, action).
                    composed_from = list(payload.get("composed_from") or [])
                    if not composed_from:
                        composed_from = reasoning_store.leaf_reasoning_ids(_gc, _action)
                    # §7.D D.2 — verified-only Idea-tier anchor (FC-3 / INV-OML-6).
                    # Only the composite is individually anchored; leaves stay
                    # Merkle-snapshot-covered. Soft-fail → empty anchor (still stored).
                    _anchor_tx = ""
                    try:
                        _anchor_tx = writer.write_reasoning_composite(
                            reasoning_id=_rid, goal_class=_gc, action=_action,
                            use_count=_ucount, composed_from=composed_from)
                    except Exception as _anchor_err:  # noqa: BLE001
                        logger.debug("[synthesis_worker] composite anchor soft-fail: %s",
                                     _anchor_err)
                    # §7.E (E1.1) — carry the modal leaf recipe onto the composite so
                    # E.1 can symbolically REPLAY it on the hot path (else the macro
                    # has recipe_json='' → E.1 can NEVER fire — the gap caught live
                    # fleet-wide 2026-06-13). '' for non-templatizable/cold goal_classes
                    # (→ E.1's LLM fallback for that composite).
                    _macro_recipe = ""
                    try:
                        _macro_recipe = reasoning_store.modal_leaf_recipe(composed_from)
                    except Exception:  # noqa: BLE001
                        _macro_recipe = ""
                    reasoning_store.write_macro(
                        reasoning_id=_rid,
                        goal_class=_gc,
                        action=_action,
                        signature=list(payload.get("signature") or []),
                        b_i=float(payload.get("b_i", 1.0)),
                        c=float(payload.get("c", 1.0)),
                        time_cost=float(payload.get("time_cost", 1.0)),
                        use_count=_ucount,
                        anchor_tx=_anchor_tx,
                        composed_from=composed_from,
                        recipe_json=_macro_recipe,
                    )
                    logger.info("[synthesis_worker] v1.1 macro-strategy stored under Self: "
                                "%s (anchored=%s, composed_from=%d, recipe=%s)",
                                _rid, bool(_anchor_tx), len(composed_from),
                                bool(_macro_recipe))
                except Exception as _macro_err:  # noqa: BLE001
                    swallow_warn('[synthesis_worker] macro store failed', _macro_err,
                                 key="modules.synthesis_worker.macro_store_failed", throttle=100)
                continue

            if msg_type == bus.PATTERN_MODEL_READY:
                # OFFER-outer (RFP_pattern_logic §7.1): pattern_logic_worker promoted a
                # cross-substrate MODEL → persist it as a Reasoning(kind='macro_strategy')
                # composite via the single writer (INV-Syn-19) so EngineRecall + the OML
                # `composite_match` φ(s) features surface it. source="pattern_logic" tags
                # provenance. Additive — mirrors the SELF_LEARN_MACRO_READY path.
                if reasoning_store is None:
                    continue
                try:
                    _pl_rid = str(payload.get("reasoning_id") or "")
                    _pl_gc = str(payload.get("goal_class", "") or "")
                    _pl_action = str(payload.get("action", "tool") or "tool")
                    if not (_pl_rid and _pl_gc):
                        continue
                    _pl_anchor = ""
                    try:
                        _pl_anchor = writer.write_reasoning_composite(
                            reasoning_id=_pl_rid, goal_class=_pl_gc, action=_pl_action,
                            use_count=int(payload.get("use_count", 1)))
                    except Exception:  # noqa: BLE001
                        pass
                    reasoning_store.write_macro(
                        reasoning_id=_pl_rid, goal_class=_pl_gc, action=_pl_action,
                        signature=list(payload.get("signature") or []),
                        b_i=float(payload.get("use_count", 1)),
                        c=float(payload.get("c", 0.85)),
                        time_cost=float(payload.get("time_cost", 0.5)),
                        use_count=int(payload.get("use_count", 1)),
                        anchor_tx=_pl_anchor, source="pattern_logic")
                    logger.info("[synthesis_worker] pattern_logic MODEL persisted as "
                                "composite: %s (gc=%s action=%s anchored=%s)",
                                _pl_rid, _pl_gc, _pl_action, bool(_pl_anchor))
                except Exception as _pl_err:  # noqa: BLE001
                    swallow_warn('[synthesis_worker] pattern_logic model persist failed', _pl_err,
                                 key="modules.synthesis_worker.pattern_logic_model_persist_failed", throttle=100)
                continue

            if msg_type == RESEARCH_CONCEPT_SEED:
                # DK.1 (§7.D-knowledge): memory_worker anchored a confirmed
                # research finding → enqueue it for the research-wiki daemon to
                # seed/refine a declarative `Engram` concept (the LLM name-call +
                # writer ops run off this recv-loop thread). Bounded deque (drops
                # oldest if flooded). No-op if the daemon never started (no
                # engram_store / cgn_bridge on this box) — the seed just isn't made.
                try:
                    research_wiki_queue.append({
                        "tx_hash": str(payload.get("tx_hash", "") or ""),
                        "content": str(payload.get("content", "") or ""),
                        "domain_hint": str(payload.get("domain_hint", "") or ""),
                        "source": str(payload.get("source", "") or ""),       # DK.5
                        "volatile": bool(payload.get("volatile", False)),     # DK.5/Axis-1
                        "felt_coverage": float(payload.get("felt_coverage", 0.0) or 0.0),
                        # RFP_titan_research_agent §7.P3 (3c) — the autonomous-curiosity
                        # target (present only on the autonomous path) forces DK.1 to
                        # refine Z + credit a ground-concept skill (None on the chat path).
                        "_research_target": payload.get("_research_target"),
                    })
                except Exception as _seed_err:  # noqa: BLE001
                    logger.debug("[synthesis_worker] research concept seed "
                                 "enqueue failed: %s", _seed_err)
                continue

            if msg_type == USER_FEEDBACK_SIGNAL:
                # Phase 9 INV-Syn-24 — Tier-2 explicit user feedback override.
                if user_feedback_override is None:
                    continue
                _tc_tx = payload.get("tool_call_tx")
                _verdict = payload.get("verdict")
                if not isinstance(_tc_tx, str) or not _tc_tx:
                    continue
                try:
                    user_feedback_override.apply(
                        tool_call_tx=_tc_tx,
                        verdict=str(_verdict or ""),
                        skill_id=payload.get("skill_id"),
                        source=str(payload.get("source", "explicit")),
                    )
                except Exception as _uf_err:
                    logger.warning(
                        "[synthesis_worker] user feedback override failed: %s",
                        _uf_err)
                continue

            if msg_type == MAINTAIN_BUNDLE:
                # Phase 2 D-P2-4 standing-contract maintenance event.
                # Payload shape (see titan_hcl/bus.py MAINTAIN_BUNDLE doc):
                #   {entity_class, entity_id, fork, tx_hash, epoch_id, ts,
                #    significance?, source?}
                entity_class = payload.get("entity_class")
                entity_id = payload.get("entity_id")
                fork = payload.get("fork")
                tx_hash = payload.get("tx_hash")
                if not all(isinstance(x, str) and x for x in
                           (entity_class, entity_id, fork, tx_hash)):
                    logger.debug(
                        "[synthesis_worker] MAINTAIN_BUNDLE missing required "
                        "field(s); payload=%s", payload)
                    continue
                tx_record = {
                    "tx_hash": tx_hash,
                    "epoch_id": int(payload.get("epoch_id", 0)),
                    "ts": float(payload.get("ts", time.time())),
                    "significance": float(payload.get("significance", 0.0)),
                    "source": str(payload.get("source", "")),
                }
                try:
                    bundle_store.maintain(
                        entity_class, entity_id, fork, tx_record)
                    bundles_maintained += 1
                except Exception as exc:
                    logger.warning(
                        "[synthesis_worker] bundle_store.maintain failed: %s",
                        exc, exc_info=True)
                continue

            if msg_type == SYNTHESIS_FORK_COMMAND:
                # Phase 5 §P5.A-G — hypothesis-fork lifecycle command
                # dispatch. api process publishes; synthesis_worker (sole
                # writer per INV-Syn-8) executes + emits a result event
                # carrying request_id so the api can correlate.
                request_id = payload.get("request_id", "")
                op = payload.get("op", "")
                if hypothesis_fork_store is None:
                    _send(send_queue, SYNTHESIS_FORK_COMMAND_RESULT,
                          name, "all", {
                              "request_id": request_id, "op": op,
                              "ok": False,
                              "error": "hypothesis_fork_store_not_wired",
                          })
                    continue
                try:
                    if op == "create":
                        new_fid = hypothesis_fork_store.create_fork(
                            intent=str(payload.get("intent", "")),
                            root_anchor=payload.get("root_anchor"),
                            parent_concept_id=payload.get("parent_concept_id"),
                        )
                        result = {"ok": True, "fork_id": new_fid}
                    elif op == "record_exploration_tx":
                        hypothesis_fork_store.record_exploration_tx(
                            str(payload.get("fork_id", "")),
                            str(payload.get("tx_hash", "")),
                        )
                        result = {"ok": True}
                    elif op == "graduate_manual":
                        verdict = {
                            "oracle_id": "manual:maker",
                            "verdict": "true",
                            "evidence_ref": str(
                                payload.get("evidence_ref", "manual_trigger")
                            ),
                            "cost": 0.0, "latency_ms": 0,
                            "ts": time.time(),
                        }
                        tx = hypothesis_fork_store.graduate_oracle(
                            fork_id=str(payload.get("fork_id", "")),
                            oracle_verdict=verdict,
                            concept_name=payload.get("concept_name"),
                        )
                        result = {"ok": True, "anchor_tx": tx}
                    elif op == "abandon":
                        tx = hypothesis_fork_store.abandon(
                            fork_id=str(payload.get("fork_id", "")),
                            reason=str(payload.get(
                                "reason", "manual_abandon")),
                        )
                        result = {"ok": True, "tombstone_tx": tx}
                    elif op == "sweep":
                        if fork_gc is None:
                            result = {
                                "ok": False,
                                "error": "fork_gc_not_wired",
                            }
                        else:
                            dry_run = bool(payload.get(
                                "dry_run", not fork_gc_live_mode,
                            ))
                            report = fork_gc.sweep(dry_run=dry_run)
                            result = {
                                "ok": True,
                                "dry_run": report.dry_run,
                                "forks_visited": report.forks_visited,
                                "forks_pruned": report.forks_pruned,
                                "forks_skipped": report.forks_skipped,
                                "total_nodes_dropped":
                                    report.total_nodes_dropped,
                            }
                    else:
                        result = {
                            "ok": False, "error": f"unknown_op:{op}",
                        }
                    # Re-export snapshot eagerly so the next api GET sees
                    # the new state immediately (don't wait 60s).
                    try:
                        fork_exporter_holder["fn"]()
                    except Exception:
                        pass
                except Exception as e:
                    logger.warning(
                        "[synthesis_worker] SYNTHESIS_FORK_COMMAND op=%s "
                        "failed: %s", op, e, exc_info=True,
                    )
                    result = {"ok": False, "error": str(e)}

                _send(send_queue, SYNTHESIS_FORK_COMMAND_RESULT,
                      name, "all", {
                          "request_id": request_id, "op": op, **result,
                      })
                continue

            if msg_type == SYNTHESIS_BUFFER_COMMAND:
                # Phase 7 §P7.H — ACT-R working-memory buffer write surface.
                # agno_worker (caller-side BufferCache) publishes set/clear
                # commands; synthesis_worker is sole writer per INV-Syn-16.
                # Soft-fail: bad ops + bad payloads are logged at WARN and
                # dropped (no caller is waiting on a response — write-
                # through is fire-and-forget per INV-Syn-17).
                if actr_buffer_store is None:
                    logger.debug(
                        "[synthesis_worker] SYNTHESIS_BUFFER_COMMAND dropped "
                        "— ActrBufferStore not wired this session"
                    )
                    continue
                op = (payload.get("op") or "").lower()
                chat_id = payload.get("chat_id") or ""
                buf_name = payload.get("buffer_name") or ""
                try:
                    if op == "set":
                        actr_buffer_store.persist(
                            chat_id=chat_id,
                            buffer_name=buf_name,
                            content=payload.get("content") or "",
                            concept_ids=payload.get("concept_ids") or [],
                            ts=payload.get("ts"),
                        )
                    elif op == "clear":
                        actr_buffer_store.clear(
                            chat_id=chat_id, buffer_name=buf_name,
                        )
                    else:
                        logger.warning(
                            "[synthesis_worker] SYNTHESIS_BUFFER_COMMAND "
                            "unknown op=%r (chat_id=%s buffer=%s) — dropping",
                            op, chat_id, buf_name,
                        )
                except Exception as e:
                    logger.warning(
                        "[synthesis_worker] SYNTHESIS_BUFFER_COMMAND op=%s "
                        "chat_id=%s buffer=%s failed: %s",
                        op, chat_id, buf_name, e,
                    )
                continue

            if msg_type == DREAM_STATE_CHANGED:
                # Phase 4 §P4.G — dream-boundary consolidation listener.
                # On dreaming=True transition fire one ConsolidationPass
                # in a worker thread (rate-limited by dream window so a
                # noisy publisher can't blow the LLM budget). On
                # dreaming=False: log only — the pass running in the
                # background must finish on its own.
                # The DREAM_STATE_CHANGED payload key is `is_dreaming` (set by
                # dream_state_worker; life_force/observatory/timechain all read
                # `is_dreaming`). This consumer read `dreaming` → ALWAYS False →
                # the entire dream-boundary operator loop (ConsolidationPass ③,
                # procedural miner + LLM judge ④, oracle companion flush W6,
                # ForkGC) NEVER fired on any real dream. Root cause of "0 real
                # concepts / 0 compiled skills". (2026-06-01)
                dreaming = bool(payload.get("is_dreaming", False))
                if dreaming:
                    dream_start_ts = float(
                        payload.get("ts", time.time())
                    )
                    logger.info(
                        "[synthesis_worker] DREAM_STATE_CHANGED dreaming=True "
                        "ts=%.3f — scheduling consolidation pass",
                        dream_start_ts,
                    )
                    # Option C — ONE ordered orchestrator thread runs the full
                    # dream sequence (oracle-flush → judge → flush-barrier →
                    # miner → skill-verify → consolidation → fork-gc) so the
                    # INV-Syn-21 happens-before holds (miner sees the judge's
                    # scored_by) and nothing races on the shared DuckDB/Kuzu/
                    # FAISS handles. Rate-limited to ≤1 per dream window inside.
                    _maybe_run_dream_passes_async(dream_start_ts)
                else:
                    logger.debug(
                        "[synthesis_worker] DREAM_STATE_CHANGED dreaming=False "
                        "— pass continues in background if running",
                    )
                continue

            # KERNEL_EPOCH_TICK + everything else: no-op in Phase 1. The
            # recompute_loop drives on wall-clock, not on this tick.

    finally:
        stop_event.set()
        _set_engine_recall(None)
        try:
            store.close()
        except Exception:
            logger.exception("[synthesis_worker] store close failed")
        try:
            bundle_store.close()
        except Exception:
            logger.exception("[synthesis_worker] bundle_store close failed")
        try:
            status_writer.close()
        except Exception:
            logger.exception("[synthesis_worker] status_writer close failed")
        # Stop the single writer thread LAST — store.close()/bundle_store.close()
        # submit their final CHECKPOINT + conn-close ops through it (submit_sync,
        # so they have already drained by the time we get here); this joins the
        # now-idle writer thread.
        try:
            db_writer.close()
        except Exception:
            logger.exception("[synthesis_worker] db_writer close failed")
        logger.info("[synthesis_worker] shutdown complete")
