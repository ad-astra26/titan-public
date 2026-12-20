"""EngramStore — sole writer of the Kuzu Concept spine."""
from __future__ import annotations

import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Protocol

from titan_hcl.synthesis.writer import WRITE, READ, on_writer, resolve_writer
from titan_hcl._phase_c_constants import SYNTHESIS_WRITER_BATCH_DEADLINE_S
from titan_hcl.synthesis.grounding_combiner import GroundingCombiner
from titan_hcl.utils.silent_swallow import swallow_warn

logger = logging.getLogger(__name__)

_EDGES_SNAPSHOT_NAME = "spine_edges.json"


def _edges_path_for(snapshot_path: str) -> str:
    import os as _os
    return _os.path.join(_os.path.dirname(snapshot_path) or ".",
                         _EDGES_SNAPSHOT_NAME)


def _atomic_write_json(path: str, payload: dict) -> bool:
    """tmp + os.replace. Returns False on failure (never raises)."""
    import json as _json
    import os as _os
    try:
        _os.makedirs(_os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            _json.dump(payload, fh, separators=(",", ":"))
        _os.replace(tmp, path)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("[EngramStore] atomic write failed for %s: %s", path, exc)
        try:
            _os.unlink(path + ".tmp")
        except OSError:
            pass
        return False


_GROUNDEDNESS_EPSILON = 1e-4

SPINE_REANCHOR_EVERY = 20


@dataclass
class _SpineExportState:
    """ALL spine-export bookkeeping, in ONE place, on EVERY store."""

    #: Starts TRUE: after a restart the on-disk snapshot may be missing or
    #: stale, and a store that never mutates must still publish once.
    dirty: bool = True
    #: Named rows whose VALUES changed — patchable by primary key (indexed).
    dirty_pks: set = field(default_factory=set)
    #: Incremental exports since the last full rebuild (re-anchor budget).
    incr_since_full: int = 0
    full_reasons: dict = field(default_factory=dict)
    #: Rows in the snapshot currently on disk — returned verbatim on a skipped
    #: pass so telemetry never reports 0 for a valid snapshot.
    last_rows: int = 0
    #: One-shot latch so the "cannot build a PK" warning is loud once, not
    #: every mutation.
    pk_warned: bool = False

_EXPORT_YIELD_EVERY = 256    # rows between GIL yields
_EXPORT_YIELD_S = 0.0005     # tiny sleep — guarantees a GIL-release window

# default persisted location of the learned grounding combiner. CWD
# relative `data/`, matching synthesis.duckdb's default (synthesis_worker runs
# with CWD=repo root); overridable via EngramStore(combiner_path=…) for tests.
_DEFAULT_COMBINER_PATH = os.path.join("data", "grounding_combiner.json")


# ── Exceptions ──────────────────────────────────────────────────────


class ParentVersionMissing(Exception):
    """bump_version() called with a concept_id that has no rows."""


class WriterFailure(Exception):
    """outer_memory_writer.write_concept_version raised; the Kuzu insert was rolled back before this propagated.
    Wrapping preserves the cause for diagnosis.
    """


# ── Public dataclasses ──────────────────────────────────────────────


@dataclass(frozen=True)
class Engram:
    """The materialized result of create_concept / bump_version."""

    concept_id: str
    version: int
    name: str
    memory_type: str  # declarative|procedural|episodic|meta
    groundedness: float
    anchor_tx: str
    created_at: float


@dataclass(frozen=True)
class EngramSpine:
    """Aggregate of all versions for one concept_id + composition edges. Returned by `read_spine()` / used by spine-
    aware recall.
    """

    concept_id: str
    latest_version: int
    versions: tuple[Engram, ...]
    composed_from: tuple[tuple[str, int], ...]  # (parent_concept_id, version)
    composed_into: tuple[tuple[str, int], ...]  # (child_concept_id, version)


# ── Writer protocol (duck-typed; real impl is) ─────────────────


class _EngramWriter(Protocol):
    def write_concept_version(
        self,
        *,
        concept_id: str,
        version: int,
        name: str,
        memory_type: str,
        parent_version_tx: Optional[str],
        composed_from: list[tuple[str, int]],
        derivation_evidence: list[str],
        groundedness: float,
        derivation_merkle_root: Optional[str] = None,
    ) -> str: ...




@dataclass
class _GroundednessParams:
    """Defaults match titan_params.toml [synthesis.groundedness]."""

    w_e: float = 0.3   # episodic encounters
    w_c: float = 0.3   # distinct contexts
    w_p: float = 0.4   # procedural links (highest in P4 since felt=0)
    w_f: float = 0.0   # felt-state coverage (populates)


def _load_groundedness_params_from_toml() -> _GroundednessParams:
    """Best-effort load of `[synthesis.groundedness]` from titan_params.toml."""
    try:
        from titan_hcl.params import get_params
        sub = get_params("synthesis").get("groundedness", {})
        return _GroundednessParams(
            w_e=float(sub.get("w_e", 0.3)),
            w_c=float(sub.get("w_c", 0.3)),
            w_p=float(sub.get("w_p", 0.4)),
            w_f=float(sub.get("w_f", 0.0)),
        )
    except Exception:
        return _GroundednessParams()


def _norm_log_count(n: int | float) -> float:
    """Smooth normalization for an unbounded count: log1p / log(1+50) so a count of 50 saturates to ~1.0. Cheap, no
    candidate-pool dependency, and safe for first-version concepts where the count is 0.
    """
    if n <= 0:
        return 0.0
    return min(1.0, math.log1p(float(n)) / math.log1p(50.0))


def compute_groundedness(
    *,
    episodic_encounters: int,
    distinct_contexts: int,
    procedural_links: int,
    felt_coverage: float = 0.0,
    params: _GroundednessParams | None = None,
) -> float:
    """Returns groundedness in [0.0, 1.0]. Each count term is log-normalized so any single term saturates at ~50; the
    weighted sum is clamped to [0, 1].
    """
    p = params or _GroundednessParams()
    e = _norm_log_count(episodic_encounters)
    c = _norm_log_count(distinct_contexts)
    pr = _norm_log_count(procedural_links)
    raw = p.w_e * e + p.w_c * c + p.w_p * pr + p.w_f * felt_coverage
    if raw < 0.0:
        return 0.0
    if raw > 1.0:
        return 1.0
    return raw



_AXIS_NAMES = ("used", "verified", "felt", "fluent")

# how many top research-curiosity gaps ride in the
# spine snapshot for agency to pick/rotate over (a small pool, not the whole tail).
_RESEARCH_GAPS_TOP_N = 12


@dataclass
class _BlendParams:
    """[synthesis.engram.grounding] — percentile-blend weights + NARS horizon. Weights lean on `used` at launch (the
    live signal); variance-gating means a flat axis is excluded + the remaining weights renormalize, so the spread
    is always driven by whatever actually varies.
    """

    w_used: float = 0.40
    w_verified: float = 0.0   # procedural-only; N/A on thought-Engrams ( spine-partition) — structurally 0, excluded from the thought-Engram blend
    w_felt: float = 0.20
    w_fluent: float = 0.15
    nars_k: float = 1.0


def _load_blend_params_from_toml() -> _BlendParams:
    """Best-effort load of `[synthesis.engram.grounding]`; in-code defaults on any error."""
    try:
        # C.3b: read [synthesis.engram.grounding]
        # from the SHM slot; defaults preserved on any error.
        from titan_hcl.params import get_params
        sub = get_params("synthesis").get("engram", {}).get("grounding", {})
        return _BlendParams(
            w_used=float(sub.get("w_used", 0.40)),
            w_verified=float(sub.get("w_verified", 0.0)),
            w_felt=float(sub.get("w_felt", 0.20)),
            w_fluent=float(sub.get("w_fluent", 0.15)),
            nars_k=float(sub.get("nars_k", 1.0)),
        )
    except Exception:
        return _BlendParams()


def compute_axes(
    *,
    provisional: float = 0.0,
    oracle_evidence: int = 0,
    felt_coverage: float = 0.0,
    fluent: float = 0.0,
    nars_k: float = 1.0,
) -> dict[str, float]:
    """The 4 grounding axes stored on the Engram (option-1 v1): used = the **provisional grounding blend**
    (`compute_groundedness`) — the consistent, stable rank base across the WHOLE population (pre-D Engrams are
    backfilled from their stored `groundedness`, same scale, no magic constant). The pure log1p-B_i decomposition
    graduates with the learned reduction. verified = NARS c = n/(n+k), n = oracle scored_by evidence count.
    PROCEDURAL-SPINE ONLY ( spine-partition): thought-Engram consolidation passes no oracle_evidence (members are
    thoughts → no scored_by) → 0; w_verified=0 in the blend. Column kept for BRAIN-compat (BRAIN derives c from
    procedural TXs at ingest). felt = felt_coverage ([0,1]) fluent = recall-citation rate ([0,1]; 0 at launch —
    attribution deferred) The recall scalar is the population percentile-blend of these (reduce step).
    """
    n = max(0, int(oracle_evidence))
    return {
        "used": float(provisional),
        "verified": (n / (n + nars_k)) if (n + nars_k) > 0 else 0.0,
        "felt": max(0.0, min(1.0, float(felt_coverage))),
        "fluent": max(0.0, min(1.0, float(fluent))),
    }


def _percentile_ranks(values: list[float]) -> list[float]:
    """Empirical-CDF percentile rank ∈ (0,1] for each value (fraction ≤ v). A constant population maps every value to
    1.0 (no discrimination — the caller variance-gates flat axes out of the blend).
    """
    import bisect
    n = len(values)
    if n == 0:
        return []
    srt = sorted(values)
    return [bisect.bisect_right(srt, v) / n for v in values]


def reduce_population_to_scalars(
    axes_rows: list[dict], params: _BlendParams | None = None,
) -> dict[str, float]:
    """Map [{"key", used, verified, felt, fluent}] → {key: groundedness scalar}. Percentile-normalize EACH axis
    across the population, then blend ONLY the axes that actually vary (variance > 1e-9), renormalizing their
    weights — so the scalar's spread is driven by whatever signal exists (at launch: `used` alone → full [0,1]).
    All-flat population → all 0.0 (nothing to discriminate on).
    """
    p = params or _BlendParams()
    if not axes_rows:
        return {}
    weights = {"used": p.w_used, "verified": p.w_verified,
               "felt": p.w_felt, "fluent": p.w_fluent}
    pct: dict[str, list[float]] = {}
    active: list[str] = []
    for ax in _AXIS_NAMES:
        vals = [float(r.get(ax, 0.0) or 0.0) for r in axes_rows]
        pct[ax] = _percentile_ranks(vals)
        if (max(vals) - min(vals)) > 1e-9 and weights[ax] > 1e-12:
            active.append(ax)
    if not active:
        # No axis varies (single Engram, or a population not yet carrying axis
        # data) → percentile can't discriminate. Return {} so the caller KEEPS
        # each Engram's provisional scalar rather than zeroing it.
        return {}
    wsum = sum(weights[ax] for ax in active) or 1.0
    out: dict[str, float] = {}
    for i, r in enumerate(axes_rows):
        s = sum((weights[ax] / wsum) * pct[ax][i] for ax in active)
        out[r["key"]] = max(0.0, min(1.0, s))
    return out


_HYPOTHESIS_FORK_ID = re.compile(r"[0-9a-f]{16}\Z")


def rank_research_gaps(
    candidates: list[dict], *, n: int = 5, min_used: float = 1e-9,
) -> list[dict]:
    """Rank declarative concepts as autonomous research-curiosity GAPS ( step 1). Each candidate is `{concept_id,
    version, name, used, groundedness, domain_hint}`; multiple versions may appear → dedup to the LATEST version
    per concept_id first (a low-groundedness OLD version must not mask a grounded latest). Salience = `used` × (1
    − groundedness) — *"I keep meeting Z but don't grasp it"*: prefers OFTEN-encountered AND poorly-grounded
    concepts; `min_used` drops never- encountered noise. Returns the top-n by salience, each carrying its current
    `groundedness` as the verifiable-research BASELINE. PURE (no I/O) — unit-tested.
    """
    latest: dict[str, dict] = {}
    for c in candidates:
        cid = c.get("concept_id")
        if not cid:
            continue
        if _HYPOTHESIS_FORK_ID.fullmatch(str(cid)):
            continue  # internal hypothesis-fork hash — not a knowledge gap
        v = int(c.get("version", 1) or 1)
        if cid not in latest or v > int(latest[cid].get("version", 1) or 1):
            latest[cid] = c
    scored: list[dict] = []
    for c in latest.values():
        used = float(c.get("used", 0.0) or 0.0)
        if used <= float(min_used):
            continue
        g = max(0.0, min(1.0, float(c.get("groundedness", 0.0) or 0.0)))
        scored.append({
            "concept_id": c["concept_id"],
            "version": int(c.get("version", 1) or 1),
            "name": c.get("name", "") or "",
            "domain_hint": c.get("domain_hint", "general") or "general",
            "groundedness": g,              # the verifiable-research BASELINE
            "used": used,
            "salience": used * (1.0 - g),
        })
    # primary: salience DESC; tie-break: lowest groundedness (bigger gap) first.
    scored.sort(key=lambda r: (r["salience"], -r["groundedness"]), reverse=True)
    return scored[: max(1, int(n))]


# ── EngramStore ────────────────────────────────────────────────────


class EngramStore:
    """Sole writer of the Kuzu Concept spine. Instantiate ONCE inside `synthesis_worker`."""

    def __init__(
        self,
        graph: Any,                             # TitanKnowledgeGraph
        outer_memory_writer: _EngramWriter,
        *,
        groundedness_params: _GroundednessParams | None = None,
        clock: Any = time.time,                  # injectable for deterministic tests
        db_writer: Any = None,
        combiner_path: str | None = None,
    ):
        self._graph = graph
        self._writer = outer_memory_writer
        self._db_writer = resolve_writer(db_writer)
        self._params = groundedness_params or _GroundednessParams()
        self._blend = _load_blend_params_from_toml()  # percentile-blend params
        self._clock = clock
        # the learned grounding combiner. Loaded once; inactive (→
        # blend) until a train-step beats the blend on held-out citation AUC.
        if combiner_path is None:
            # Through TITAN_DATA_DIR (the kernel's per-worker data dir; shadow kernels and tests redirect
            # it) — the cwd-relative default wrote the repo's data/ from every in-process worker test.
            from titan_hcl.core.shadow_data_dir import resolve_data_path
            combiner_path = resolve_data_path(_DEFAULT_COMBINER_PATH)
        self._combiner_path = combiner_path
        self._combiner = GroundingCombiner.load(self._combiner_path)

    # ── Public surface ────────────────────────────────────────

    @on_writer
    def create_concept(
        self,
        concept_id: str,
        name: str,
        memory_type: str,
        composed_from: Optional[list[tuple[str, int]]] = None,
        derivation_evidence: Optional[list[str]] = None,
        derivation_merkle_root: Optional[str] = None,
        oracle_verdict: Optional[dict] = None,
        domain_hint: str = "",
        created_epoch: float = 0.0,
    ) -> Engram:
        """Materialize a brand-new spine concept at v=1."""
        if memory_type not in ("declarative", "procedural", "episodic", "meta"):
            raise ValueError(f"invalid memory_type: {memory_type!r}")
        composed_from = list(composed_from or [])
        derivation_evidence = list(derivation_evidence or [])

        # The v=1 row has zero episodic/context/procedural history yet —
        # groundedness starts at the contribution from composed_from depth
        # (1 link per base, capped by the log-normalizer).
        initial_groundedness = compute_groundedness(
            episodic_encounters=0,
            distinct_contexts=0,
            procedural_links=len(composed_from),
            felt_coverage=0.0,
            params=self._params,
        )

        try:
            if oracle_verdict is not None:
                tx_hash, _verdict_tx = self._writer.write_concept_version_with_proof(
                    concept_id=concept_id,
                    version=1,
                    name=name,
                    memory_type=memory_type,
                    parent_version_tx=None,
                    composed_from=composed_from,
                    derivation_evidence=derivation_evidence,
                    groundedness=initial_groundedness,
                    derivation_merkle_root=derivation_merkle_root,
                    oracle_verdict=oracle_verdict,
                )
            else:
                tx_hash = self._writer.write_concept_version(
                    concept_id=concept_id,
                    version=1,
                    name=name,
                    memory_type=memory_type,
                    parent_version_tx=None,  # v=1 — genesis of this spine concept
                    composed_from=composed_from,
                    derivation_evidence=derivation_evidence,
                    groundedness=initial_groundedness,
                    derivation_merkle_root=derivation_merkle_root,
                )
        except Exception as e:
            logger.error(
                "[EngramStore] create_concept(%s) writer failed: %s",
                concept_id, e,
            )
            raise WriterFailure(
                f"write_concept_version failed for {concept_id} v=1: {e}"
            ) from e

        # Step 2: INSERT the row.
        created = self._graph.spine_create_concept_node(
            concept_id=concept_id, version=1, name=name,
            memory_type=memory_type, groundedness=initial_groundedness,
            anchor_tx=tx_hash, created_at=self._clock(),
            domain_hint=domain_hint, created_epoch=float(created_epoch or 0.0),
        )
        if created:
            self.mark_spine_dirty("create_concept")
        if not created:
            logger.warning(
                "[EngramStore] create_concept(%s) found existing v=1 row "
                "after a successful TX anchor — spine + chain may diverge",
                concept_id,
            )

        # Step 3: composition edges. Best-effort; missing endpoints are
        # logged but do not abort (the parent concept may have been
        # GC'd or may exist only on chain).
        self._maintain_composition_edges(
            from_concept_id=concept_id, from_version=1,
            composed_from=composed_from,
        )

        # Step 4: a `domain="self"` engram (the soul-diary
        # self-about content) joins the Self hub via SELF_HAS_ENGRAM, so one-hop
        # self-recall stays current. Best-effort — never aborts the create.
        if (domain_hint or "").strip().lower() == "self":
            try:
                self._graph.spine_link_self_engram(concept_id, 1)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[EngramStore] SELF_HAS_ENGRAM link for %s failed: %s",
                    concept_id, e)

        return Engram(
            concept_id=concept_id, version=1, name=name,
            memory_type=memory_type, groundedness=initial_groundedness,
            anchor_tx=tx_hash, created_at=self._clock(),
        )

    @on_writer
    def bump_version(
        self,
        concept_id: str,
        composed_from: Optional[list[tuple[str, int]]] = None,
        derivation_evidence: Optional[list[str]] = None,
        groundedness_at_bump: Optional[float] = None,
        derivation_merkle_root: Optional[str] = None,
        oracle_verdict: Optional[dict] = None,
        domain_hint: str = "",
    ) -> Engram:
        """Insert v(n+1) for an existing concept. parent stays immutable; parent MUST exist or ParentVersionMissing
        raises.
        """
        latest = self._graph.spine_get_latest_concept(concept_id)
        if latest is None:
            raise ParentVersionMissing(
                f"bump_version({concept_id}): no existing version found "
                "(call create_concept first)"
            )

        composed_from = list(composed_from or [])
        derivation_evidence = list(derivation_evidence or [])
        new_version = latest["version"] + 1
        parent_tx = latest["anchor_tx"]
        name = latest["name"]
        memory_type = latest["memory_type"]
        # Default groundedness for the bump: recompute fresh; caller may
        # override with `groundedness_at_bump` if they already have a value.
        if groundedness_at_bump is None:
            groundedness_at_bump = compute_groundedness(
                episodic_encounters=0,  # consolidation-pass-side compute
                distinct_contexts=0,
                procedural_links=len(composed_from),
                felt_coverage=0.0,
                params=self._params,
            )

        try:
            if oracle_verdict is not None:
                tx_hash, _verdict_tx = self._writer.write_concept_version_with_proof(
                    concept_id=concept_id,
                    version=new_version,
                    name=name,
                    memory_type=memory_type,
                    parent_version_tx=parent_tx,
                    composed_from=composed_from,
                    derivation_evidence=derivation_evidence,
                    groundedness=groundedness_at_bump,
                    derivation_merkle_root=derivation_merkle_root,
                    oracle_verdict=oracle_verdict,
                )
            else:
                tx_hash = self._writer.write_concept_version(
                    concept_id=concept_id,
                    version=new_version,
                    name=name,
                    memory_type=memory_type,
                    parent_version_tx=parent_tx,
                    composed_from=composed_from,
                    derivation_evidence=derivation_evidence,
                    groundedness=groundedness_at_bump,
                    derivation_merkle_root=derivation_merkle_root,
                )
        except Exception as e:
            logger.error(
                "[EngramStore] bump_version(%s,v%d) writer failed: %s",
                concept_id, new_version, e,
            )
            raise WriterFailure(
                f"write_concept_version failed for {concept_id} "
                f"v={new_version}: {e}"
            ) from e

        created = self._graph.spine_create_concept_node(
            concept_id=concept_id, version=new_version, name=name,
            memory_type=memory_type, groundedness=groundedness_at_bump,
            anchor_tx=tx_hash, created_at=self._clock(),
            domain_hint=domain_hint,
        )
        if created:
            self.mark_spine_dirty("bump_version")
        if not created:
            logger.warning(
                "[EngramStore] bump_version(%s,v%d) found existing row "
                "after TX anchor — spine + chain may diverge",
                concept_id, new_version,
            )

        self._maintain_composition_edges(
            from_concept_id=concept_id, from_version=new_version,
            composed_from=composed_from,
        )

        return Engram(
            concept_id=concept_id, version=new_version, name=name,
            memory_type=memory_type, groundedness=groundedness_at_bump,
            anchor_tx=tx_hash, created_at=self._clock(),
        )

    @on_writer
    def add_composition_edge(
        self,
        from_concept: tuple[str, int],
        to_concept: tuple[str, int],
        direction: str = "from",
    ) -> bool:
        """Explicit composition-edge maintenance — exposed for the rare case consolidation discovers a back-edge after
        the fact (e.g. v3 turns out to also derive from a concept already in the graph but not listed in
        derivation_evidence at bump time). Direction semantics match `TitanKnowledgeGraph.spine_add_composition_edge`.
        """
        _ok = self._graph.spine_add_composition_edge(
            from_concept[0], from_concept[1],
            to_concept[0], to_concept[1],
            direction=direction,
        )
        if _ok:
            self.mark_spine_dirty("add_composition_edge")
        return _ok

    @on_writer
    def recompute_groundedness(
        self,
        concept_id: str,
        version: int,
        *,
        episodic_encounters: int = 0,
        distinct_contexts: int = 0,
        procedural_links: int = 0,
        felt_coverage: float = 0.0,
        oracle_evidence: int = 0,
    ) -> float:
        """Store the provisional grounding blend + the 4 axes (option-1) for this (concept_id, version). `axis_used` =
        the provisional blend (the stable rank base); the scalar is refined to the population percentile-blend by
        `recompute_population_groundedness` at the dream boundary (this provisional keeps recall sane between passes).
        Returns the provisional (0.0 if missing).
        """
        new_value = compute_groundedness(
            episodic_encounters=episodic_encounters,
            distinct_contexts=distinct_contexts,
            procedural_links=procedural_links,
            felt_coverage=felt_coverage,
            params=self._params,
        )
        axes = compute_axes(
            provisional=new_value,
            oracle_evidence=oracle_evidence,
            felt_coverage=felt_coverage,
            fluent=0.0,  # fresh-version seed; the LIVE recall-citation rate
                         # is injected at the dream population recompute (fluent_lookup)
            nars_k=self._blend.nars_k,
        )
        updated = self._graph.spine_update_groundedness(
            concept_id, version, new_value, axes=axes,
        )
        if not updated:
            return 0.0
        # Value-only change to a row that already exists → PATCHABLE. Naming the
        # row is what lets the export fetch it by indexed pk instead of scanning
        # all 22,472. A structural change must use mark_spine_dirty() instead.
        self.mark_spine_row_dirty(concept_id, version)
        return new_value

    @on_writer
    def decay_groundedness(
        self, concept_id: str, version: int, *, factor: float,
    ) -> float:
        """DK.3 (M3 contradiction / M4 orphan) — DURABLY decay a concept's groundedness by `factor` ∈ (0,1]. Reads the
        current scalar + writes `current·factor` to BOTH `groundedness` AND `axis_used` (the rank base the dream
        population-recompute re-blends from) so the demotion SURVIVES the next dream boundary — a one-shot
        `groundedness` write alone would be restored from the stale `axis_used`. This is the faithful
        "recompute_groundedness↓" of the pinned mechanic for the proportional decay cases (M2 volatile-stale uses
        `recompute_groundedness` with zero inputs to drop below the floor outright). Returns the new value (0.0 if the
        row is missing / on soft-fail). Writer-thread (Kuzu writer-owned).
        """
        f = max(0.0, min(1.0, float(factor)))
        row = self._graph.spine_get_latest_concept(concept_id)
        if not row or int(row.get("version") or 0) != int(version):
            row = self._graph.spine_get_concept_version(concept_id, int(version))
        if not row:
            return 0.0
        cur = float(row.get("groundedness") or 0.0)
        new_value = cur * f
        try:
            updated = self._graph.spine_update_groundedness(
                concept_id, int(version), new_value, axes={"used": new_value})
        except Exception as e:  # noqa: BLE001
            swallow_warn(f'[EngramStore] decay_groundedness({concept_id} v{version}) soft-fail', e,
                         key="synthesis.engram_store.decay_groundedness_v_soft_fail", throttle=100)
            return 0.0
        if updated:
            self.mark_spine_row_dirty(concept_id, version)
        return new_value if updated else 0.0

    @on_writer(READ)
    def _read_population_axes(self) -> list[dict]:
        """The read half of the population recompute — the only part that needs the writer thread up front. Split out so
        the percentile blend, the per-row callbacks and the batch assembly can run on the CALLER.
        """
        return self._graph.spine_read_engram_axes()

    def recompute_population_groundedness(
        self,
        fluent_lookup: Optional[Callable[[str, int], Optional[float]]] = None,
        axes_sink: Optional[Callable[[list[dict]], None]] = None,
    ) -> int:
        """Dream-boundary pass (option-1): read EVERY Engram's axes, percentile- normalize the population (variance-gated
        blend) → write the `groundedness` scalar back. `axis_used` is the consistent rank base (the provisional
        blend); pre-D Engrams whose `axis_used` is still 0 are BACKFILLED once from their stored `groundedness` (same
        scale) so the WHOLE population discriminates from the first pass. This is what makes groundedness DISCRIMINATE
        (vs the old saturate-at-50 scalar). Returns rows updated.
        """
        # ── handle op #1: the read, on the writer thread ────────────────
        try:
            rows = self._read_population_axes()
        except Exception as e:
            logger.warning("[EngramStore] recompute_population: read axes failed: %s", e)
            return 0
        if not rows:
            return 0
        for r in rows:
            r["key"] = (r["concept_id"], int(r["version"]))
            # override the stored (stale) fluent with the live citation rate.
            if fluent_lookup is not None:
                try:
                    fl = fluent_lookup(r["concept_id"], int(r["version"]))
                except Exception:
                    fl = None
                if fl is not None:
                    r["fluent"] = float(fl)
                    r["_fluent_updated"] = True
            # One-time backfill: a pre-D Engram has axis_used==0 but a real
            # provisional `groundedness` — seed axis_used from it (same scale) so
            # the population shares one rank base. Marked for persistence below.
            if (r.get("used") or 0.0) <= 0.0 and (r.get("groundedness") or 0.0) > 0.0:
                r["used"] = float(r["groundedness"])
                r["_backfill_used"] = True
        if self._combiner.is_active():
            scalars = {r["key"]: self._combiner.score(r) for r in rows}
        else:
            scalars = reduce_population_to_scalars(rows, self._blend)
        pending: list[tuple] = []
        changed = 0
        for r in rows:
            sc = scalars.get(r["key"])
            if sc is None:
                continue
            # Persist the backfilled axis_used + live fluent alongside the new
            # scalar.
            axes: dict = {}
            if r.get("_backfill_used"):
                axes["used"] = r["used"]
            if r.get("_fluent_updated"):
                axes["fluent"] = r["fluent"]
            if (abs(float(sc) - float(r.get("groundedness") or 0.0))
                    > _GROUNDEDNESS_EPSILON) or axes:
                changed += 1
            pending.append((r["concept_id"], int(r["version"]), float(sc),
                            axes or None))

        n = 0
        try:
            _res = self._db_writer.submit_batch(
                pending,
                apply=lambda rows: (
                    self._graph.spine_update_groundedness_bulk(rows),
                    self.mark_spine_dirty("recompute_population_groundedness"),
                )[0],
                op_class=WRITE,
                label="EngramStore.recompute_population_groundedness",
            ).result(timeout=SYNTHESIS_WRITER_BATCH_DEADLINE_S)
            n = _res.ok_rows
            if _res.failed_slices:
                logger.warning(
                    "[EngramStore] recompute_population: %d slice(s) failed, "
                    "%d rows written; first errors: %s",
                    _res.failed_slices, _res.ok_rows, _res.errors[:3])
        except Exception as e:
            logger.warning(
                "[EngramStore] recompute_population: batch write failed: %s", e)
        # denormalize the fresh axes for the recall-event snapshot cache.
        if axes_sink is not None:
            try:
                axes_sink([
                    {"concept_id": r["concept_id"], "version": int(r["version"]),
                     "used": float(r.get("used") or 0.0),
                     "verified": float(r.get("verified") or 0.0),
                     "felt": float(r.get("felt") or 0.0),
                     "fluent": float(r.get("fluent") or 0.0)}
                    for r in rows])
            except Exception as e:
                swallow_warn('[EngramStore] axes_sink soft-fail', e,
                             key="synthesis.engram_store.axes_sink_soft_fail", throttle=100)
        logger.info(
            "[EngramStore] population groundedness recomputed: %d/%d Engrams "
            "(percentile-blend, §7.D%s) — %d/%d scalars actually MOVED "
            "(|Δ|>%.0e); writes batched, writer-sliced",
            n, len(rows),
            "; fluent live" if fluent_lookup is not None else "",
            changed, len(pending), _GROUNDEDNESS_EPSILON)
        return n

    def train_grounding_combiner(self, events: Iterable[tuple]) -> dict:
        """offline train-step (dream boundary / boot; idle-gated by the caller). Retrain the learned combiner on the
        recall-citation `events` ([(axes-record, cited-bool)]); it SELF-GATES (activates only if it beats the
        percentile-blend on held-out citation AUC) and is hot-swapped + persisted in place. The blend baseline is the
        very reduction it would replace, computed via `reduce_population_to_scalars` on the holdout (the callable is
        injected to avoid a grounding_combiner→engram_store circular import). Soft-fail → keep prior state. Returns
        the metrics dict.
        """
        try:
            def _blend_scorer(axes_list: list[list[float]]) -> list[float]:
                rows = [{"key": i, "used": a[0], "verified": a[1],
                         "felt": a[2], "fluent": a[3]}
                        for i, a in enumerate(axes_list)]
                sc = reduce_population_to_scalars(rows, self._blend)
                # {} (no axis varies) → neutral 0.5 baseline (chance).
                return [sc.get(i, 0.5) for i in range(len(axes_list))]
            metrics = self._combiner.train(
                events, blend_scorer=_blend_scorer, clock=self._clock)
            self._combiner.save(self._combiner_path)
            return metrics
        except Exception as e:
            logger.warning("[EngramStore] train_grounding_combiner failed: %s", e)
            return {"error": str(e), "activated": False}

    def backfill_domain_hints(self, derive_fn: Callable[..., str]) -> int:
        """One-time content backfill of the advisory `domain_hint` for pre- Phase-F Engrams. set `domain_hint` only at
        consolidation time (the LLM `DOMAIN:` line); Engrams that predate it carry "". This pass reads every Engram,
        for each whose `domain_hint` is blank, derives a coarse advisory hint from its NAME via `derive_fn(name,
        memory_type) -> str` (the cheap classifier sanctioned by the fix-plan as the alternative to re-running the
        LLM) and SETs it. Engrams that already carry a hint are NEVER touched; a derive of "" leaves the row blank
        (test artifacts / low-confidence).
        """
        try:
            rows = self._graph.spine_read_engram_domain_rows()
        except Exception as e:
            logger.warning("[EngramStore] backfill_domain_hints: read failed: %s", e)
            return 0
        if not rows:
            return 0
        n = 0
        for r in rows:
            if (r.get("domain_hint") or "").strip():
                continue  # already labeled — never overwrite (mutable, advisory)
            try:
                dh = derive_fn(r.get("name") or "", r.get("memory_type") or "")
            except Exception as e:
                logger.debug(
                    "[EngramStore] backfill_domain_hints: derive %s failed: %s",
                    r.get("concept_id"), e)
                continue
            if not dh:
                continue  # leave blank (test artifact / low-confidence)
            try:
                if self._graph.spine_set_domain_hint(
                        r["concept_id"], int(r["version"]), dh):
                    n += 1
                    self.mark_spine_dirty("backfill_domain_hints")
            except Exception as e:
                logger.warning(
                    "[EngramStore] backfill_domain_hints: set %s v%s failed: %s",
                    r["concept_id"], r["version"], e)
        if n:
            logger.info(
                "[EngramStore] domain_hint backfill: %d/%d Engrams labeled", n, len(rows))
        return n

    @on_writer
    def recompute_groundedness_batch(
        self,
        rows: Iterable[dict],
    ) -> int:
        """Apply recompute_groundedness across a batch. Each input row is a dict with keys: concept_id, version,
        episodic_encounters, distinct_contexts, procedural_links, felt_coverage (optional). Returns the number of rows
        successfully updated.
        """
        n = 0
        for r in rows:
            try:
                self.recompute_groundedness(
                    r["concept_id"], int(r["version"]),
                    episodic_encounters=int(r.get("episodic_encounters", 0)),
                    distinct_contexts=int(r.get("distinct_contexts", 0)),
                    procedural_links=int(r.get("procedural_links", 0)),
                    felt_coverage=float(r.get("felt_coverage", 0.0)),
                )
                n += 1
            except Exception as e:
                logger.warning(
                    "[EngramStore] recompute_groundedness_batch row failed: "
                    "%r: %s", r, e,
                )
        return n

    # ── Snapshot export (cross-process read surface — FU-1) ──────────


    _spine_state: "_SpineExportState | None" = None

    @property
    def _spine(self) -> "_SpineExportState":
        """The spine-export state, built on first touch."""
        st = self.__dict__.get("_spine_state")
        if st is None:
            st = _SpineExportState()
            self._spine_state = st
        return st

    def mark_spine_dirty(self, reason: str = "unspecified") -> None:
        """Record that the exported view changed STRUCTURALLY → full rebuild."""
        _st = self._spine
        _st.dirty = True
        _r = str(reason or "unspecified")
        _st.full_reasons[_r] = _st.full_reasons.get(_r, 0) + 1

    def mark_spine_clean(self) -> None:
        """Clear the flag. ⚠️ Only ever call this BEFORE reading the rows — see `begin_spine_export`."""
        _st = self._spine
        _st.dirty = False
        _st.dirty_pks.clear()
        _st.full_reasons.clear()

    def mark_spine_row_dirty(self, concept_id: str, version: int) -> None:
        """Record that ONE existing row's values changed — patchable."""
        try:
            self._spine.dirty_pks.add(
                self._graph._spine_pk(concept_id, int(version)))
        except Exception as _pk_err:  # noqa: BLE001
            if not self._spine.pk_warned:
                self._spine.pk_warned = True
                logger.warning(
                    "[EngramStore] cannot build a spine PK (%s) — incremental "
                    "export is DISABLED, every pass falls back to a full scan",
                    _pk_err)
            self.mark_spine_dirty("pk_unavailable")

    def spine_full_reasons(self) -> dict:
        """Counted reasons a full rebuild is pending, for the current window."""
        return dict(self._spine.full_reasons)

    def spine_dirty_pks(self) -> set:
        return set(self._spine.dirty_pks)

    def spine_export_mode(self) -> str:
        """"full" | "incremental" | "none" — decided, never guessed."""
        _st = self._spine
        if _st.dirty:
            return "full"
        if _st.incr_since_full >= SPINE_REANCHOR_EVERY:
            return "full"
        if _st.dirty_pks:
            return "incremental"
        return "none"

    def note_spine_exported(self, mode: str) -> None:
        """Record a completed export so the re-anchor budget stays honest."""
        if mode == "full":
            self._spine.incr_since_full = 0
        elif mode == "incremental":
            self._spine.incr_since_full += 1

    def spine_needs_export(self) -> bool:
        """True when a mutation has landed since the last export began."""
        return self.spine_export_mode() != "none"

    def begin_spine_export(self) -> None:
        """🔒 Clear the flag BEFORE the rows are read. Never after."""
        _st = self._spine
        _st.dirty = False
        _st.dirty_pks.clear()
        _st.full_reasons.clear()

    @on_writer(READ)
    def _fetch_spine_rows_by_pk(self, pks: list) -> list:
        """Fetch ONLY the named rows, by the table's one indexed column."""
        out: list = []
        if not pks:
            return out
        try:
            qr = self._graph._conn.execute(
                "MATCH (c:Engram) WHERE c.pk IN $pks "
                "RETURN c.concept_id, c.version, c.name, c.memory_type, "
                "c.groundedness, c.anchor_tx, c.created_at, c.axis_used, "
                "c.axis_verified, c.axis_felt, c.axis_fluent, c.domain_hint",
                {"pks": list(pks)},
            )
            _yi = 0
            while qr.has_next():
                out.append(qr.get_next())
                _yi += 1
                if _yi % _EXPORT_YIELD_EVERY == 0:
                    time.sleep(_EXPORT_YIELD_S)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "[EngramStore] incremental spine fetch failed (%s) — the caller "
                "MUST fall back to a full rebuild rather than ship a stale patch",
                e)
            return None          # ← sentinel: caller falls back to full
        return out

    @on_writer(READ)
    def _fetch_spine_export_rows(self) -> tuple:
        """The ONLY part of the spine export that needs the writer thread."""
        concepts_raw: list = []
        try:
            qr = self._graph._conn.execute(
                "MATCH (c:Engram) "
                "RETURN c.concept_id, c.version, c.name, c.memory_type, "
                "c.groundedness, c.anchor_tx, c.created_at, c.axis_used, "
                "c.axis_verified, c.axis_felt, c.axis_fluent, c.domain_hint"
            )
            _yi = 0
            while qr.has_next():
                concepts_raw.append(qr.get_next())
                _yi += 1
                if _yi % _EXPORT_YIELD_EVERY == 0:
                    time.sleep(_EXPORT_YIELD_S)   # release GIL → heartbeat ticks
        except Exception as e:
            logger.warning(
                "[EngramStore] export_snapshot: concept fetch failed: %s", e,
            )

        edges: dict = {}
        for rel in ("COMPOSED_FROM", "COMPOSED_INTO"):
            bucket: list = []
            try:
                qr = self._graph._conn.execute(
                    f"MATCH (a:Engram)-[:{rel}]->(b:Engram) "
                    f"RETURN a.concept_id, a.version, b.concept_id, b.version"
                )
                _yi = 0
                while qr.has_next():
                    bucket.append(qr.get_next())
                    _yi += 1
                    if _yi % _EXPORT_YIELD_EVERY == 0:
                        time.sleep(_EXPORT_YIELD_S)
            except Exception as e:
                logger.debug(
                    "[EngramStore] export_snapshot: %s edge fetch failed: %s",
                    rel, e,
                )
            edges[rel] = bucket
        return concepts_raw, edges["COMPOSED_FROM"], edges["COMPOSED_INTO"]

    @staticmethod
    def _spine_row_to_concept(row) -> dict:
        """The ONE row→snapshot-dict mapping."""
        return {
            "concept_id": row[0],
            "version": int(row[1]),
            "name": row[2],
            "memory_type": row[3],
            "groundedness": float(row[4]),
            "anchor_tx": row[5],
            "created_at": float(row[6]),
            # The 4 decomposed grounding axes, visible on the API.
            "axis_used": float(row[7]) if row[7] is not None else 0.0,
            "axis_verified": float(row[8]) if row[8] is not None else 0.0,
            "axis_felt": float(row[9]) if row[9] is not None else 0.0,
            "axis_fluent": float(row[10]) if row[10] is not None else 0.0,
            # advisory domain hint (free-text; "" when unset).
            "domain_hint": row[11] if row[11] is not None else "",
        }

    def _export_snapshot_patched(self, snapshot_path: str, pks: list):
        """Merge only the changed rows into the previous snapshot."""
        import json as _json
        import os as _os

        try:
            with open(snapshot_path, "r", encoding="utf-8") as fh:
                prev = _json.load(fh)
        except (OSError, ValueError):   # missing / unreadable / not JSON
            return None
        if not isinstance(prev, dict) or not isinstance(prev.get("concepts"), list):
            return None

        rows = self._fetch_spine_rows_by_pk(pks)
        if rows is None:                      # the read itself failed
            return None

        changed: dict = {}
        for row in rows:
            try:
                mapped = self._spine_row_to_concept(row)
                changed[(str(mapped["concept_id"]), mapped["version"])] = mapped
            except Exception:  # noqa: BLE001 — shape drift ⇒ rebuild
                return None

        # A dirty pk with no row back means the row is NOT in the graph — either
        # it never landed or the shape changed under us. Either way a patch would
        # be guessing, so decline.
        if len(changed) != len(pks):
            logger.info(
                "[EngramStore] patch declined — %d dirty pk(s) but %d row(s) "
                "returned; rebuilding to stay truthful", len(pks), len(changed))
            return None

        out = []
        replaced = 0
        for c in prev["concepts"]:
            key = (str(c.get("concept_id")), int(c.get("version", 0)))
            if key in changed:
                out.append(changed.pop(key)); replaced += 1
            else:
                out.append(c)
        if changed:
            # A changed row that is not in the previous snapshot is a NEW row —
            # structural, and this path must not invent it.
            logger.info(
                "[EngramStore] patch declined — %d changed row(s) absent from "
                "the previous snapshot (structural change); rebuilding",
                len(changed))
            return None

        prev["concepts"] = out
        prev["exported_at"] = self._clock()
        tmp = snapshot_path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                _json.dump(prev, fh, separators=(",", ":"))
            _os.replace(tmp, snapshot_path)   # atomic, same as the full path
        except (OSError, TypeError, ValueError) as e:
            logger.warning("[EngramStore] patched snapshot write failed: %s", e)
            try:
                _os.unlink(tmp)
            except Exception:  # noqa: BLE001
                pass
            return None
        logger.info("[EngramStore] spine snapshot PATCHED — %d row(s) updated "
                    "in place of a %d-row rebuild", replaced, len(out))
        return len(out)

    def export_snapshot(self, snapshot_path: str) -> int:
        """Atomic JSON export of the full spine state for cross-process readers. Mirrors the standing_store +
        activation_snapshot pattern: synthesis_worker is the sole writer; cross-process consumers (api process for
        `/v6/synthesis/engrams/*`) read this JSON snapshot — the same Kuzu file CANNOT be opened read-only against an
        active RW writer in Kuzu 0.11 (read_only=True still acquires the exclusive lock), so the snapshot pattern is
        the canonical cross-process read surface.
        """
        _mode = self.spine_export_mode()
        if _mode == "none":
            logger.debug(
                "[EngramStore] export_snapshot skipped — spine unchanged since "
                "the last export (%d rows on disk)", self._spine.last_rows)
            return self._spine.last_rows
        _pks = self.spine_dirty_pks()
        _reasons = self.spine_full_reasons()
        # 🔒 Clear BEFORE the read, never after — a mutation landing mid-export
        # must re-dirty and be picked up next pass, not be wiped by the clear.
        self.begin_spine_export()
        logger.info("[EngramStore] spine export mode=%s rows_changed=%d "
                    "incr_since_full=%d full_reasons=%s", _mode, len(_pks),
                    self._spine.incr_since_full,
                    ",".join(f"{k}x{v}" for k, v in
                             sorted(_reasons.items())) or "-")

        if _mode == "incremental":
            _n = self._export_snapshot_patched(snapshot_path, sorted(_pks))
            if _n is not None:
                self.note_spine_exported("incremental")
                self._spine.last_rows = _n
                return _n
            # Patch impossible (no prior snapshot, unreadable, or the by-pk read
            # failed) → rebuild rather than ship something stale.
            logger.info("[EngramStore] spine export mode=full (patch declined)")
            _mode = "full"

        # ── the handle op, and ONLY the handle op, on the writer thread ──
        concepts_raw, from_raw, into_raw = self._fetch_spine_export_rows()

        concepts: list[dict] = []
        if True:
            _yi = 0
            for row in concepts_raw:
                concepts.append(self._spine_row_to_concept(row))
                _yi += 1
                if _yi % _EXPORT_YIELD_EVERY == 0:
                    time.sleep(_EXPORT_YIELD_S)   # release GIL → heartbeat ticks

        concepts.sort(key=lambda r: (r["concept_id"], r["version"]))

        edges_from: list[list[list]] = []
        edges_into: list[list[list]] = []
        for raw, bucket in ((from_raw, edges_from), (into_raw, edges_into)):
            _yi = 0
            for row in raw:
                bucket.append([
                    [row[0], int(row[1])],
                    [row[2], int(row[3])],
                ])
                _yi += 1
                if _yi % _EXPORT_YIELD_EVERY == 0:
                    time.sleep(_EXPORT_YIELD_S)   # release GIL → heartbeat ticks

        try:
            research_gaps = rank_research_gaps(
                [{"concept_id": c["concept_id"], "version": c["version"],
                  "name": c["name"], "used": c.get("axis_used", 0.0),
                  "groundedness": c["groundedness"],
                  "domain_hint": c.get("domain_hint") or "general"}
                 for c in concepts if c.get("memory_type") == "declarative"],
                n=_RESEARCH_GAPS_TOP_N)
        except Exception as e:  # noqa: BLE001 — gaps are advisory; never break export
            swallow_warn('[EngramStore] export_snapshot: gap rank failed', e,
                         key="synthesis.engram_store.export_snapshot_gap_rank_failed", throttle=100)
            research_gaps = []

        snapshot_id = float(self._clock())
        edges_path = _edges_path_for(snapshot_path)
        if not _atomic_write_json(edges_path, {
                "version": 1,
                "exported_at": snapshot_id,
                "snapshot_id": snapshot_id,
                "composition_edges": {"from": edges_from, "into": edges_into},
        }):
            # Do NOT publish a concepts file claiming a generation the edge
            # file cannot match — a reader would join fresh concepts to stale
            # edges and never know.
            logger.warning(
                "[EngramStore] export_snapshot: edge write failed (%s) — "
                "skipping this generation rather than publishing a torn pair",
                edges_path)
            return 0

        payload = {
            "version": 1,
            "exported_at": snapshot_id,
            "snapshot_id": snapshot_id,
            "concepts": concepts,
            "research_gaps": research_gaps,
            "composition_edges_moved_to": _EDGES_SNAPSHOT_NAME,
        }

        import json
        import os
        os.makedirs(os.path.dirname(snapshot_path) or ".", exist_ok=True)
        tmp_path = snapshot_path + ".tmp"
        try:
            with open(tmp_path, "w") as f:
                json.dump(payload, f, separators=(",", ":"))
            os.replace(tmp_path, snapshot_path)
        except Exception as e:
            logger.warning(
                "[EngramStore] export_snapshot atomic write failed: %s", e,
            )
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            return 0
        # Remember what is on disk so a later SKIPPED pass reports the real
        # count rather than 0 (a skip means the snapshot is still valid).
        self._spine.last_rows = len(concepts)
        self.note_spine_exported("full")
        return len(concepts)

    @on_writer
    def latest_concept(self, concept_id: str) -> Optional[dict]:
        """The latest-version row for ``concept_id`` (``{concept_id, version, name, memory_type, groundedness, anchor_tx,
        created_at, ...}``) or ``None`` if the concept does not exist yet. Thin public wrapper over
        spine_get_latest_concept — the create-vs-bump dedup probe for the DK.1 research-concept seed: a confirmed
        research finding whose proposed concept_id already exists is a bump_version refinement ( mutate-not-update),
        else a fresh create_concept. Kuzu is writer-owned (@on_writer).
        """
        return self._graph.spine_get_latest_concept(concept_id)

    @on_writer
    def list_declarative_concepts(self, limit: int = 200) -> list[dict]:
        """Latest-version declarative `Engram` concepts (each `{concept_id, version, name, groundedness, anchor_tx,
        domain_hint}`), groundedness DESC. The DK.2 concept-of-concepts survey reads this to group base concepts by
        `domain_hint` and compose a summary. Kuzu is writer-owned (@on_writer).
        """
        try:
            return self._graph.spine_list_concepts(
                limit=int(limit), memory_type="declarative")
        except Exception as e:  # noqa: BLE001
            swallow_warn('[EngramStore] list_declarative_concepts failed', e,
                         key="synthesis.engram_store.list_declarative_concepts_failed", throttle=100)
            return []

    @on_writer
    def lowest_grounded_concepts(self, n: int = 5, *,
                                 min_used: float = 1e-9) -> list[dict]:
        """The top-n autonomous research-curiosity GAPS ( step 1): declarative concepts Titan has ENCOUNTERED but
        understands LEAST, each carrying its current groundedness BASELINE for the verifiable before/after
        measurement. Reads the Kuzu spine (writer-owned) → ranks via the pure `rank_research_gaps`. Soft-fail → [].
        """
        try:
            candidates = self._graph.spine_research_gap_candidates()
        except Exception as e:  # noqa: BLE001
            swallow_warn('[EngramStore] lowest_grounded_concepts read failed', e,
                         key="synthesis.engram_store.lowest_grounded_concepts_read_failed", throttle=100)
            return []
        return rank_research_gaps(candidates, n=int(n), min_used=float(min_used))

    @on_writer
    def concept_has_consumers(self, concept_id: str) -> bool:
        """DK.3 (M4) — True if any Engram composes FROM this concept (an incoming `COMPOSED_FROM` edge). The orphan pass
        keeps a concept that something else cites. Kuzu writer-owned (@on_writer).
        """
        try:
            return bool(self._graph.spine_concept_has_consumers(str(concept_id)))
        except Exception as e:  # noqa: BLE001
            swallow_warn(f'[EngramStore] concept_has_consumers({concept_id}) failed', e,
                         key="synthesis.engram_store.concept_has_consumers_failed", throttle=100)
            return True  # conservative — never orphan on a read error

    def read_spine_strands(self, concept_id: str, version: int) -> Optional[dict]:
        """Four spine strands for a (concept_id, version) as Timechain-anchor (tx_hash) lists — the read surface
        CGNMeaningOracle.meaning_of consumes ( read path; AUDIT).
        """
        if version is None or int(version) <= 0:
            row = self._graph.spine_get_latest_concept(concept_id)
        else:
            row = self._graph.spine_get_concept_version(concept_id, int(version))
        if not row:
            return None
        resolved_version = int(row.get("version") or 0)
        own_anchor = row.get("anchor_tx") or ""

        declarative: list[str] = []
        procedural: list[str] = []
        episodic: list[str] = []
        if own_anchor:
            declarative.append(own_anchor)
        try:
            qr = self._graph._conn.execute(
                "MATCH (a:Engram {concept_id: $cid, version: $v})"
                "-[:COMPOSED_FROM]->(b:Engram) "
                "RETURN b.memory_type, b.anchor_tx",
                {"cid": concept_id, "v": resolved_version},
            )
            while qr.has_next():
                mrow = qr.get_next()
                mtype, atx = mrow[0], (mrow[1] or "")
                if not atx:
                    continue
                if mtype == "declarative":
                    declarative.append(atx)
                elif mtype == "procedural":
                    procedural.append(atx)
                elif mtype == "episodic":
                    episodic.append(atx)
                # 'meta' parents are not one of the four spine strands — skip.
        except Exception as e:
            logger.debug(
                "[EngramStore] read_spine_strands: COMPOSED_FROM read failed "
                "for %s:%s: %s", concept_id, resolved_version, e)
        return {
            "declarative_anchors": declarative,
            "procedural_anchors": procedural,
            "episodic_anchors": episodic,
            "felt_anchors": [],
        }

    # ── Internal helpers ─────────────────────────────────────

    @on_writer
    def _maintain_composition_edges(
        self,
        from_concept_id: str,
        from_version: int,
        composed_from: list[tuple[str, int]],
    ) -> None:
        """Best-effort composition-edge insertion. Missing endpoints are logged at DEBUG; the spine is rebuildable from
        chain so a missed edge is recoverable.
        """
        for parent_id, parent_ver in composed_from:
            ok_from = self._graph.spine_add_composition_edge(
                from_concept_id, from_version, parent_id, parent_ver,
                direction="from",
            )
            if ok_from:
                self.mark_spine_dirty("_maintain_composition_edges")
            ok_into = self._graph.spine_add_composition_edge(
                parent_id, parent_ver, from_concept_id, from_version,
                direction="into",
            )
            if not (ok_from or ok_into):
                logger.debug(
                    "[EngramStore] composition edge %s v%d ↔ %s v%d skipped"
                    " (likely missing endpoint)",
                    from_concept_id, from_version, parent_id, parent_ver,
                )


__all__ = (
    "EngramStore",
    "Engram",
    "EngramSpine",
    "ParentVersionMissing",
    "WriterFailure",
    "compute_groundedness",
    "_GroundednessParams",
    "_load_groundedness_params_from_toml",
)
