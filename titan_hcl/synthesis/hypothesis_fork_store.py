"""HypothesisForkStore — sole writer of the hypothesis-fork lifecycle."""
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from titan_hcl.synthesis.writer import READ, on_writer, resolve_writer

logger = logging.getLogger(__name__)


# ── Exceptions ──────────────────────────────────────────────────────


class ForkNotFound(Exception):
    """Fork id has no row in hypothesis_forks."""


class ForkStateError(Exception):
    """Lifecycle transition rejected (e.g. graduate-twice, abandon-graduated)."""


class GraduationGateError(Exception):
    """Graduation preconditions not met (oracle verdict false / use_count <3)."""


# ── Use-count threshold for graduate_used (arch default) ──

USE_COUNT_GRADUATION_THRESHOLD = 3



DEFAULT_ACTIVATION_FLOOR = -3.0    # B_i below -3.0 = roughly one access >1 day stale
DEFAULT_WINDOW_SEC = 7.0 * 86400.0  # 7 days quiet → abandon-eligible


# ── Public dataclasses ─────────────────────────────────────────────


@dataclass(frozen=True)
class HypothesisFork:
    """The materialized state of one fork. Immutable snapshot; mutations happen via HypothesisForkStore methods which
    write through to DuckDB.
    """

    fork_id: str
    root_anchor: Optional[str]              # None = net-new; tx_hash = repair fork
    parent_concept_id: Optional[str]        # required when root_anchor != None
    intent: str
    status: str                              # 'open' | 'graduated' | 'abandoned'
    created_at: float
    last_touched: float
    use_count: int
    activation: float                        # last computed B_i (snapshot)
    graduated_at: Optional[float] = None
    graduated_concept_id: Optional[str] = None
    graduated_anchor_tx: Optional[str] = None
    abandoned_at: Optional[float] = None
    abandoned_tombstone_tx: Optional[str] = None
    abandonment_reason: Optional[str] = None


# ── Duck-typed dependency protocols (for unit-test substitution) ──


class _ActivationStoreLike(Protocol):
    def record_access(self, item_id: str, ts: float) -> None: ...


class _EngramStoreLike(Protocol):
    def create_concept(
        self, concept_id: str, name: str, memory_type: str,
        composed_from: Optional[list[tuple[str, int]]] = None,
        derivation_evidence: Optional[list[str]] = None,
    ) -> Any: ...

    def bump_version(
        self, concept_id: str,
        composed_from: Optional[list[tuple[str, int]]] = None,
        derivation_evidence: Optional[list[str]] = None,
        groundedness_at_bump: Optional[float] = None,
    ) -> Any: ...


class _OuterMemoryWriterLike(Protocol):
    def write_concept_version_with_proof(
        self, *, concept_id: str, version: int, name: str, memory_type: str,
        parent_version_tx: Optional[str],
        composed_from: list[tuple[str, int]],
        derivation_evidence: list[str], groundedness: float,
        derivation_merkle_root: str, oracle_verdict: dict, **kwargs,
    ) -> tuple[str, str]: ...

    def write_tombstone(
        self, *, fork_id: str, root_anchor: Optional[str], intent: str,
        explored_from: float, explored_to: float, exploration_root: str,
        abandonment_reason: str, reference_count_pruned: int, **kwargs,
    ) -> str: ...


# ── Fork-id generation (deterministic, but no key collisions) ────


def _make_fork_id(intent: str, ts: float, root_anchor: Optional[str]) -> str:
    """sha256(intent || ts || root_anchor or '')[:16] — 64-bit space, collision probability negligible at fleet
    scale, opaque to outside observers (intent + ts not directly reversible). The 16-hex (8-byte) length matches
    the convention used by Phase-4 EngramStore for concept_id collisions.
    """
    seed = f"{intent}|{ts:.6f}|{root_anchor or ''}".encode()
    return hashlib.sha256(seed).hexdigest()[:16]


# ── HypothesisForkStore ─────────────────────────────────────────────


class HypothesisForkStore:
    """Sole writer of hypothesis-fork lifecycle."""

    def __init__(
        self,
        *,
        duckdb_conn: Any,                    # open DuckDB connection (synthesis.duckdb)
        kuzu_graph: Any,                     # TitanKnowledgeGraph
        engram_store: _EngramStoreLike,
        outer_memory_writer: _OuterMemoryWriterLike,
        activation_store: _ActivationStoreLike,
        activation_floor: float = DEFAULT_ACTIVATION_FLOOR,
        ttl_window_sec: float = DEFAULT_WINDOW_SEC,
        clock: Any = time.time,
        snapshot_path: Optional[str] = None,
        writer: Any = None,
    ):
        self._db = duckdb_conn
        self._graph = kuzu_graph
        self._concepts = engram_store
        self._writer = outer_memory_writer
        self._db_writer = resolve_writer(writer)
        self._activation = activation_store
        self._floor = float(activation_floor)
        self._window = float(ttl_window_sec)
        self._clock = clock
        self._snapshot_path = snapshot_path
        self._exploration_txs: dict[str, list[str]] = {}
        self._init_schema()
        self._load_exploration_log_from_durable_state()


    @on_writer
    def _init_schema(self) -> None:
        """CREATE TABLE IF NOT EXISTS hypothesis_forks (idempotent)."""
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS hypothesis_forks (
                fork_id        TEXT PRIMARY KEY,
                root_anchor    TEXT,
                parent_concept_id TEXT,
                intent         TEXT NOT NULL,
                status         TEXT NOT NULL CHECK(status IN ('open','graduated','abandoned')),
                created_at     DOUBLE NOT NULL,
                last_touched   DOUBLE NOT NULL,
                use_count      INTEGER NOT NULL DEFAULT 0,
                activation     DOUBLE,
                graduated_at   DOUBLE,
                graduated_concept_id TEXT,
                graduated_anchor_tx  TEXT,
                abandoned_at   DOUBLE,
                abandoned_tombstone_tx TEXT,
                abandonment_reason TEXT
            )
        """)
        # Indices for hot paths: status-scan (sweep), last_touched-scan (TTL).
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS hf_status_idx "
            "ON hypothesis_forks(status)"
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS hf_last_touched_idx "
            "ON hypothesis_forks(last_touched)"
        )
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS hypothesis_fork_explorations (
                fork_id   TEXT NOT NULL,
                tx_hash   TEXT NOT NULL,
                recorded_at DOUBLE NOT NULL,
                PRIMARY KEY (fork_id, tx_hash)
            )
        """)

    @on_writer
    def _load_exploration_log_from_durable_state(self) -> None:
        """Rehydrate the in-memory exploration map from hypothesis_fork_explorations after a worker restart."""
        try:
            rows = self._db.execute(
                "SELECT fork_id, tx_hash FROM hypothesis_fork_explorations "
                "ORDER BY recorded_at"
            ).fetchall()
        except Exception as e:
            logger.warning(
                "[HypothesisForkStore] exploration-log rehydrate failed: %s", e,
            )
            return
        for fork_id, tx_hash in rows:
            self._exploration_txs.setdefault(fork_id, []).append(tx_hash)
        if rows:
            logger.info(
                "[HypothesisForkStore] rehydrated %d exploration TXs across "
                "%d forks", len(rows), len(self._exploration_txs),
            )

    # ── Public surface — lifecycle ────────────────────────────────────

    @on_writer
    def create_fork(
        self,
        *,
        intent: str,
        root_anchor: Optional[str] = None,
        parent_concept_id: Optional[str] = None,
    ) -> str:
        """Create a fresh hypothesis fork (status='open') and return its id."""
        if not intent or not intent.strip():
            raise ValueError("intent must be a non-empty string")
        if (root_anchor is None) != (parent_concept_id is None):
            raise ValueError(
                "root_anchor and parent_concept_id must both be None "
                "(net-new fork) or both non-None (repair fork)"
            )
        # Repair-fork: parent must resolve.
        if parent_concept_id is not None:
            latest = self._graph.spine_get_latest_concept(parent_concept_id)
            if latest is None:
                raise ForkStateError(
                    f"repair fork: parent_concept_id={parent_concept_id!r} "
                    "has no Concept rows in spine (call create_concept first)"
                )

        now = self._clock()
        fork_id = _make_fork_id(intent, now, root_anchor)

        # Step 1: DuckDB INSERT. PRIMARY KEY collision (same intent+ts+root
        # within the microsecond, vanishingly improbable) → caller retries.
        self._db.execute(
            "INSERT INTO hypothesis_forks "
            "(fork_id, root_anchor, parent_concept_id, intent, status, "
            " created_at, last_touched, use_count, activation) "
            "VALUES (?, ?, ?, ?, 'open', ?, ?, 0, 0.0)",
            (fork_id, root_anchor, parent_concept_id, intent, now, now),
        )

        # Step 2: Kuzu HypothesisFork node. If this fails AFTER the DuckDB
        # row landed, we keep going (the spine is rebuildable from chain;
        # the DuckDB row is the source of truth for lifecycle state).
        created_in_kuzu = self._graph.fork_create_node(
            fork_id=fork_id, root_anchor=root_anchor or "",
            activation=0.0, status="open",
        )
        if not created_in_kuzu:
            logger.warning(
                "[HypothesisForkStore] create_fork(%s): Kuzu node insert "
                "skipped (probably duplicate) — DuckDB stays canonical",
                fork_id,
            )

        # Step 3: EXPLORES edge for repair forks.
        if parent_concept_id is not None:
            latest = self._graph.spine_get_latest_concept(parent_concept_id)
            if latest is not None:
                ok = self._graph.fork_add_explores_edge(
                    fork_id=fork_id,
                    concept_id=parent_concept_id,
                    version=latest["version"],
                )
                if not ok:
                    logger.warning(
                        "[HypothesisForkStore] create_fork(%s): EXPLORES "
                        "edge to %s v%d failed — spine + lifecycle may "
                        "diverge until next sweep",
                        fork_id, parent_concept_id, latest["version"],
                    )

        # Step 4: initial activation touch.
        self._activation.record_access(f"fork:{fork_id}", now)

        logger.info(
            "[HypothesisForkStore] created fork=%s type=%s root_anchor=%s "
            "intent=%r",
            fork_id,
            "repair" if root_anchor else "net_new",
            (root_anchor[:16] + "...") if root_anchor else "∅",
            intent[:64],
        )
        # write-through: closes P5 cascade flake (snapshot lag on create)
        self._maybe_write_through_snapshot()
        return fork_id

    @on_writer
    def record_exploration_tx(self, fork_id: str, tx_hash: str) -> None:
        """Track one exploration TX hash inside an active fork. Called by the synthesis engine when it anchors a TX with
        `fork_class="hypothesis"` + matching fork_id. Stored in-memory + DuckDB durable; consumed at graduation
        (Merkle root over the list) or abandonment (proof of what existed before pruning).
        """
        fork = self.get_fork(fork_id)
        if fork is None:
            raise ForkNotFound(
                f"record_exploration_tx({fork_id}): no such fork"
            )
        if fork.status != "open":
            raise ForkStateError(
                f"record_exploration_tx({fork_id}): fork is {fork.status!r}, "
                "must be 'open'"
            )
        self._exploration_txs.setdefault(fork_id, []).append(tx_hash)
        try:
            self._db.execute(
                "INSERT INTO hypothesis_fork_explorations "
                "(fork_id, tx_hash, recorded_at) VALUES (?, ?, ?) "
                "ON CONFLICT DO NOTHING",
                (fork_id, tx_hash, self._clock()),
            )
        except Exception as e:
            logger.warning(
                "[HypothesisForkStore] record_exploration_tx(%s,%s) durable "
                "write failed: %s — in-memory list preserved",
                fork_id, tx_hash, e,
            )
        # write-through: closes P5 cascade flake (snapshot lag on record)
        self._maybe_write_through_snapshot()

    @on_writer
    def graduate_oracle(
        self,
        *,
        fork_id: str,
        oracle_verdict: dict,
        concept_name: Optional[str] = None,
    ) -> str:
        """Graduate a fork via oracle-verified path (arch)."""
        fork = self.get_fork(fork_id)
        if fork is None:
            raise ForkNotFound(f"graduate_oracle: no fork {fork_id!r}")
        if fork.status != "open":
            raise ForkStateError(
                f"graduate_oracle({fork_id}): status={fork.status!r}, "
                "must be 'open'"
            )
        if str(oracle_verdict.get("verdict", "unknown")).lower() != "true":
            raise GraduationGateError(
                f"graduate_oracle({fork_id}): verdict="
                f"{oracle_verdict.get('verdict')!r}, must be 'true'"
            )
        return self._graduate(
            fork=fork, oracle_verdict=oracle_verdict,
            concept_name=concept_name,
        )

    @on_writer
    def graduate_used(
        self,
        *,
        fork_id: str,
        concept_name: Optional[str] = None,
    ) -> str:
        """Graduate a fork via use-count path (arch, threshold from = 3)."""
        fork = self.get_fork(fork_id)
        if fork is None:
            raise ForkNotFound(f"graduate_used: no fork {fork_id!r}")
        if fork.status != "open":
            raise ForkStateError(
                f"graduate_used({fork_id}): status={fork.status!r}, "
                "must be 'open'"
            )
        if fork.use_count < USE_COUNT_GRADUATION_THRESHOLD:
            raise GraduationGateError(
                f"graduate_used({fork_id}): use_count={fork.use_count}, "
                f"threshold={USE_COUNT_GRADUATION_THRESHOLD}"
            )
        synthetic_verdict = {
            "oracle_id": "use_threshold",
            "verdict": "true",
            "evidence_ref": f"use_count={fork.use_count}",
            "cost": 0.0,
            "latency_ms": 0,
            "ts": self._clock(),
        }
        return self._graduate(
            fork=fork, oracle_verdict=synthetic_verdict,
            concept_name=concept_name,
        )

    @on_writer
    def abandon(
        self,
        *,
        fork_id: str,
        reason: str = "activation_below_floor",
    ) -> Optional[str]:
        """Abandon a fork: write tombstone TX, mark status='abandoned'."""
        fork = self.get_fork(fork_id)
        if fork is None:
            raise ForkNotFound(f"abandon: no fork {fork_id!r}")
        if fork.status in ("abandoned", "graduated"):
            logger.info(
                "[HypothesisForkStore] abandon(%s) idempotent no-op "
                "(status=%s)", fork_id, fork.status,
            )
            return None

        # Compute the Merkle root over exploration TXs — proves what was
        # tried even after the underlying TXs are forgotten.
        from titan_hcl.synthesis.merkle import merkle_root_hex
        exploration_tx_list = list(self._exploration_txs.get(fork_id, ()))
        exploration_root = merkle_root_hex(exploration_tx_list)

        now = self._clock()
        tombstone_tx = self._writer.write_tombstone(
            fork_id=fork_id,
            root_anchor=fork.root_anchor,
            intent=fork.intent,
            explored_from=fork.created_at,
            explored_to=fork.last_touched,
            exploration_root=exploration_root,
            abandonment_reason=reason,
            reference_count_pruned=0,   # populated by the GC sweep batch
        )

        # Update lifecycle row.
        self._db.execute(
            "UPDATE hypothesis_forks SET status='abandoned', "
            "abandoned_at=?, abandoned_tombstone_tx=?, abandonment_reason=? "
            "WHERE fork_id=?",
            (now, tombstone_tx, reason, fork_id),
        )
        self._graph.fork_update_status(
            fork_id=fork_id, status="abandoned", activation=fork.activation,
        )

        # Drop the in-memory exploration log immediately — the Merkle root
        # is anchored on-chain. The durable companion table will be cleaned
        # up by the cascade-GC sweep (which fires the per-fork batch event).
        self._exploration_txs.pop(fork_id, None)

        logger.info(
            "[HypothesisForkStore] abandoned fork=%s reason=%s "
            "tombstone_tx=%s exploration_root=%s exploration_count=%d",
            fork_id, reason, tombstone_tx[:16], exploration_root[:16],
            len(exploration_tx_list),
        )
        # write-through: closes P5 cascade flake (snapshot lag on abandon)
        self._maybe_write_through_snapshot()
        return tombstone_tx

    # ── Public surface — FORK_READ observer ────────────────────

    @on_writer
    def on_fork_read(self, fork_id: str) -> Optional[str]:
        """Increment use_count + touch activation for a fork the SC handler just FORK_READ-ed. Auto-fires graduate_used()
        at the threshold.
        """
        fork = self.get_fork(fork_id)
        if fork is None:
            raise ForkNotFound(f"on_fork_read: no fork {fork_id!r}")
        if fork.status != "open":
            # Not an error — FORK_READ on a graduated fork is a legitimate
            # query, it just doesn't bump use_count.
            return None

        now = self._clock()
        new_count = fork.use_count + 1
        self._db.execute(
            "UPDATE hypothesis_forks SET use_count=?, last_touched=? "
            "WHERE fork_id=?",
            (new_count, now, fork_id),
        )
        self._activation.record_access(f"fork:{fork_id}", now)

        # Auto-graduate exactly once at threshold crossing.
        if new_count >= USE_COUNT_GRADUATION_THRESHOLD:
            try:
                return self.graduate_used(
                    fork_id=fork_id, concept_name=fork.intent[:64],
                )
            except GraduationGateError:
                # Race: another caller already graduated. Soft-fail.
                logger.info(
                    "[HypothesisForkStore] on_fork_read(%s) auto-graduate "
                    "raced — already graduated", fork_id,
                )
        return None

    # ── Public surface — readers ──────────────────────────────────────

    @on_writer
    def get_fork(self, fork_id: str) -> Optional[HypothesisFork]:
        rows = self._db.execute(
            "SELECT fork_id, root_anchor, parent_concept_id, intent, status, "
            "created_at, last_touched, use_count, activation, "
            "graduated_at, graduated_concept_id, graduated_anchor_tx, "
            "abandoned_at, abandoned_tombstone_tx, abandonment_reason "
            "FROM hypothesis_forks WHERE fork_id = ?",
            (fork_id,),
        ).fetchall()
        if not rows:
            return None
        row = rows[0]
        return HypothesisFork(
            fork_id=row[0], root_anchor=row[1], parent_concept_id=row[2],
            intent=row[3], status=row[4], created_at=float(row[5]),
            last_touched=float(row[6]), use_count=int(row[7] or 0),
            activation=float(row[8] or 0.0),
            graduated_at=float(row[9]) if row[9] is not None else None,
            graduated_concept_id=row[10],
            graduated_anchor_tx=row[11],
            abandoned_at=float(row[12]) if row[12] is not None else None,
            abandoned_tombstone_tx=row[13],
            abandonment_reason=row[14],
        )

    def list_active(self) -> list[HypothesisFork]:
        return self._list_by_status("open")

    def list_by_status(self, status: str) -> list[HypothesisFork]:
        return self._list_by_status(status)

    @on_writer
    def _list_by_status(self, status: str) -> list[HypothesisFork]:
        ids = [
            row[0] for row in self._db.execute(
                "SELECT fork_id FROM hypothesis_forks WHERE status = ? "
                "ORDER BY last_touched DESC",
                (status,),
            ).fetchall()
        ]
        out: list[HypothesisFork] = []
        for fid in ids:
            f = self.get_fork(fid)
            if f is not None:
                out.append(f)
        return out

    @on_writer
    def find_below_floor(
        self,
        floor: Optional[float] = None,
        window_sec: Optional[float] = None,
    ) -> list[str]:
        """Return fork_ids whose activation has been below `floor` with no touch within `window_sec`."""
        floor_v = self._floor if floor is None else float(floor)
        window_v = self._window if window_sec is None else float(window_sec)
        cutoff = self._clock() - window_v
        rows = self._db.execute(
            "SELECT fork_id FROM hypothesis_forks "
            "WHERE status='open' AND activation < ? AND last_touched < ? "
            "ORDER BY last_touched",
            (floor_v, cutoff),
        ).fetchall()
        return [r[0] for r in rows]

    @on_writer(READ)
    def pending_gc_targets(self) -> list[str]:
        """Forks whose lifecycle has ended (graduated or abandoned) but the Kuzu HypothesisFork node + cascade subnodes
        still exist. The nightly sweep reads this and pruges them.
        """
        rows = self._db.execute(
            "SELECT fork_id FROM hypothesis_forks "
            "WHERE status IN ('graduated','abandoned') "
            "ORDER BY graduated_at NULLS LAST, abandoned_at NULLS LAST"
        ).fetchall()
        live = self._graph.fork_ids_all()
        # Existence check only, deliberately status-agnostic — the Kuzu status
        # may lag DuckDB's, and DuckDB is the lifecycle source of truth.
        # DuckDB's ORDER BY is preserved.
        return [fid for (fid,) in rows if fid in live]

    @on_writer
    def update_activation(self, fork_id: str, base_level: float) -> None:
        """Called by the synthesis_worker recompute loop to persist the fork's latest B_i to DuckDB + Kuzu (so
        find_below_floor and the Observatory readout reflect current activation).
        """
        if not self._db.execute(
            "SELECT 1 FROM hypothesis_forks WHERE fork_id=?",
            (fork_id,),
        ).fetchone():
            return
        self._db.execute(
            "UPDATE hypothesis_forks SET activation=? WHERE fork_id=?",
            (float(base_level), fork_id),
        )
        # Best-effort Kuzu mirror; status unchanged.
        node = self._graph.fork_get_node(fork_id)
        if node is not None:
            self._graph.fork_update_status(
                fork_id=fork_id, status=node["status"],
                activation=float(base_level),
            )

    @on_writer
    def purge_durable_state(self, fork_id: str) -> None:
        """Called by the cascade-GC sweep after Kuzu cleanup: drop the durable exploration log + Kuzu fork node. The
        DuckDB lifecycle row is preserved (canonical audit trail; see comment in module docstring).
        """
        try:
            self._db.execute(
                "DELETE FROM hypothesis_fork_explorations WHERE fork_id=?",
                (fork_id,),
            )
        except Exception as e:
            logger.warning(
                "[HypothesisForkStore] purge_durable_state(%s) explorations "
                "delete failed: %s", fork_id, e,
            )
        try:
            self._graph.fork_delete_node(fork_id)
        except Exception as e:
            logger.warning(
                "[HypothesisForkStore] purge_durable_state(%s) Kuzu node "
                "delete failed: %s", fork_id, e,
            )

    # ── Snapshot export (cross-process read surface — mirrors P4 FU-1) ─

    def _maybe_write_through_snapshot(self) -> None:
        """write-through: if `snapshot_path` was supplied at construction, export the snapshot synchronously after a
        lifecycle mutator commits. Soft-fail — logs WARN; never raises (export errors must not block the caller's
        transaction).
        """
        if not self._snapshot_path:
            return
        try:
            self.export_snapshot(self._snapshot_path)
        except Exception as e:
            logger.warning(
                "[HypothesisForkStore] write-through snapshot export failed: %s", e,
            )

    @on_writer
    def export_snapshot(self, snapshot_path: str) -> int:
        """Atomic JSON export of all hypothesis_forks rows + summary stats."""
        import json
        import os

        rows = self._db.execute(
            "SELECT fork_id, root_anchor, parent_concept_id, intent, status, "
            "created_at, last_touched, use_count, activation, "
            "graduated_at, graduated_concept_id, graduated_anchor_tx, "
            "abandoned_at, abandoned_tombstone_tx, abandonment_reason "
            "FROM hypothesis_forks ORDER BY created_at"
        ).fetchall()

        forks: list[dict] = []
        summary = {"open": 0, "graduated": 0, "abandoned": 0}
        for row in rows:
            status = row[4]
            if status in summary:
                summary[status] += 1
            forks.append({
                "fork_id": row[0],
                "root_anchor": row[1],
                "parent_concept_id": row[2],
                "intent": row[3],
                "status": status,
                "created_at": float(row[5]),
                "last_touched": float(row[6]),
                "use_count": int(row[7] or 0),
                "activation": float(row[8] or 0.0),
                "graduated_at": float(row[9]) if row[9] is not None else None,
                "graduated_concept_id": row[10],
                "graduated_anchor_tx": row[11],
                "abandoned_at": float(row[12]) if row[12] is not None else None,
                "abandoned_tombstone_tx": row[13],
                "abandonment_reason": row[14],
            })

        payload = {
            "version": 1,
            "exported_at": self._clock(),
            "forks": forks,
            "summary": summary,
        }
        os.makedirs(os.path.dirname(snapshot_path) or ".", exist_ok=True)
        tmp_path = snapshot_path + ".tmp"
        try:
            with open(tmp_path, "w") as f:
                json.dump(payload, f, separators=(",", ":"))
            os.replace(tmp_path, snapshot_path)
        except Exception as e:
            logger.warning(
                "[HypothesisForkStore] export_snapshot write failed: %s", e,
            )
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            return 0
        return len(forks)

    # ── Internal: graduate-path orchestration ─────────────────────────

    @on_writer
    def _graduate(
        self,
        *,
        fork: HypothesisFork,
        oracle_verdict: dict,
        concept_name: Optional[str],
    ) -> str:
        """Shared graduation path consumed by both `graduate_oracle` and `graduate_used`. Encapsulates the repair-vs-net-
        new branching + Merkle-root computation + canonical-TX emission + DuckDB/Kuzu state update.
        """
        from titan_hcl.synthesis.merkle import merkle_root_hex
        exploration_tx_list = list(self._exploration_txs.get(fork.fork_id, ()))
        derivation_merkle_root = merkle_root_hex(exploration_tx_list)

        is_repair = fork.root_anchor is not None and fork.parent_concept_id is not None
        if not is_repair and concept_name is None:
            raise ValueError(
                "graduate (net-new): concept_name is required to materialize "
                "the brand-new concept; received None"
            )

        if is_repair:
            # Reuse EngramStore.bump_version — enforced
            # the existing hard test (`test_bump_version_inserts_new_row_"
            # "without_mutating_parent`).
            parent_id = fork.parent_concept_id
            assert parent_id is not None  # narrowing for typecheck
            latest = self._graph.spine_get_latest_concept(parent_id)
            if latest is None:
                raise ForkStateError(
                    f"graduate (repair): parent {parent_id} has no spine row"
                )

            # Use bump_version directly — it handles the OuterMemoryWriter
            # call internally via the standard path, returning a
            # Engram whose anchor_tx is the canonical write hash.
            new_cv = self._concepts.bump_version(
                parent_id,
                composed_from=[],
                derivation_evidence=exploration_tx_list,
                derivation_merkle_root=derivation_merkle_root,
                oracle_verdict=oracle_verdict,
            )
            concept_anchor_tx = new_cv.anchor_tx
            new_concept_id = new_cv.concept_id
            new_version = new_cv.version
        else:
            # Net-new fork: synthesize a deterministic concept_id from the
            # name + a creation timestamp so two parallel forks with the
            # same intent don't collide.
            now = self._clock()
            seed = f"{concept_name}|{now:.6f}|{fork.fork_id}".encode()
            new_concept_id = hashlib.sha256(seed).hexdigest()[:16]
            new_cv = self._concepts.create_concept(
                new_concept_id,
                str(concept_name),
                "declarative",
                composed_from=[],
                derivation_evidence=exploration_tx_list,
                derivation_merkle_root=derivation_merkle_root,
                oracle_verdict=oracle_verdict,
            )
            concept_anchor_tx = new_cv.anchor_tx
            new_version = new_cv.version

        # Update lifecycle row.
        now = self._clock()
        self._db.execute(
            "UPDATE hypothesis_forks SET status='graduated', "
            "graduated_at=?, graduated_concept_id=?, graduated_anchor_tx=? "
            "WHERE fork_id=?",
            (now, new_concept_id, concept_anchor_tx, fork.fork_id),
        )
        self._graph.fork_update_status(
            fork_id=fork.fork_id, status="graduated",
            activation=fork.activation,
        )

        # Drop the in-memory exploration log; durable companion table is
        # cleaned by the cascade-GC sweep via purge_durable_state.
        self._exploration_txs.pop(fork.fork_id, None)

        logger.info(
            "[HypothesisForkStore] graduated fork=%s type=%s → "
            "concept=%s v%d anchor_tx=%s oracle=%s",
            fork.fork_id,
            "repair" if is_repair else "net_new",
            new_concept_id, new_version, concept_anchor_tx[:16],
            oracle_verdict.get("oracle_id", "?"),
        )
        # write-through: closes P5 cascade flake (snapshot lag on graduate)
        self._maybe_write_through_snapshot()
        return concept_anchor_tx


__all__ = (
    "HypothesisForkStore",
    "HypothesisFork",
    "ForkNotFound",
    "ForkStateError",
    "GraduationGateError",
    "USE_COUNT_GRADUATION_THRESHOLD",
    "DEFAULT_ACTIVATION_FLOOR",
    "DEFAULT_WINDOW_SEC",
)
