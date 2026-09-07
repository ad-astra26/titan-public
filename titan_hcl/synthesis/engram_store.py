"""EngramStore — sole writer of the Kuzu Concept spine (Phase 4 / §P4.B).

Per `ARCHITECTURE_synthesis_engine.md` §6 + §10 + INV-Syn-3 (extended) +
INV-3 + INV-4 + INV-10, this module is the ONLY surface authorized to
materialize spine concepts and bump their versions.

Invariants enforced HERE (high-level), not on the bare Kuzu helpers in
`direct_memory.py` (which are intentionally primitive so read-only consumers
can use them):

- **INV-3** — `bump_version()` NEVER mutates the parent row. It INSERTs
  `(concept_id, v+1)` as a new row. Parent stays immutable + on-chain.
  `recompute_groundedness()` updates only the *derived metric column*
  (not identity, version, lineage, or anchor_tx).

- **INV-4** — every `create_concept` + `bump_version` call ends with an
  `outer_memory_writer.write_concept_version(...)` call (P4.D). Writer
  failure rolls back the Kuzu insert before propagating the exception, so
  the spine never holds a row whose TX never landed on the chain.

- **INV-10** — `bump_version()` requires the parent concept_id to exist;
  raises `ParentVersionMissing` rather than silently creating a v=1 ghost.

- **INV-Syn-3 (extended → INV-Syn-7 proposed in P4.K)** — EngramStore is
  only ever instantiated inside `synthesis_worker`. Cross-process readers
  go through `BridgeRecall.read_concept_spine()` (P4.H, watermark-gated).

The `outer_memory_writer` parameter is a duck-typed protocol — anything
exposing `.write_concept_version(concept_id, version, name, memory_type,
parent_version_tx, composed_from, derivation_evidence, groundedness,
derivation_merkle_root) -> str` (the returned TX hash) works. Tests
inject a fake; production wires the real OuterMemoryWriter (P4.D).
"""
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

# ── GIL-yield cadence for the long row-iteration loops in export_snapshot ──────
# The spine export iterates the full Engram graph + serializes it; that work is
# pure-Python and holds the GIL for its whole duration. Being on its own daemon
# thread does NOT help (threads share one GIL), so a large spine under box load
# stretched the export to ~10s, starving the synthesis HEARTBEAT thread → the
# Supervisor's false `shm_pid_dead` kill → 5-in-600s flap → terminate (root-cause
# 2026-06-15; cf. feedback_no_bulk_cpu_on_worker_thread_gil_starves_heartbeat).
# A periodic `time.sleep` RELEASES the GIL, giving the heartbeat thread a window
# to tick, so the per-chunk GIL-hold is bounded to ~one chunk's work (ms) — well
# under the ~1s shm_pid_dead threshold — at ANY spine size or load. These yield
# points are the designated progress-counter sites for the GIL-free liveness RFP.
#: Rows per writer op in the population-groundedness recompute. The whole
#: 19k-row write used to be ONE op holding the single writer thread for 366 s
#: (measured T1 2026-08-23), so nothing else — the nightly fork GC included —
#: could be scheduled for six minutes. Chunking does not make the total work
#: smaller; it makes the thread INTERRUPTIBLE, which is the part that matters.
#: Sibling file holding `composition_edges`. Split out 2026-08-23: the edges
#: were 23.3 MB of a 28.9 MB snapshot (81 %) with exactly ONE consumer, while
#: four other readers parsed them and never looked at them.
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


#: A percentile blend nudges nearly every scalar, so an exact-equality skip
#: would skip almost nothing. This epsilon is what makes "did it actually
#: change?" a meaningful question — currently MEASURED, not acted on.
_GROUNDEDNESS_EPSILON = 1e-4

#: Incremental spine exports allowed before a FULL rebuild re-anchors the
#: snapshot. A patch-maintained artifact can drift from its source silently;
#: this bounds that drift in TIME rather than trusting it never happens.
#: 20 x ~1 min export cadence => a full rebuild at least every ~20 min.
SPINE_REANCHOR_EVERY = 20

_EXPORT_YIELD_EVERY = 256    # rows between GIL yields
_EXPORT_YIELD_S = 0.0005     # tiny sleep — guarantees a GIL-release window

# §7.E — default persisted location of the learned grounding combiner. CWD-
# relative `data/`, matching synthesis.duckdb's default (synthesis_worker runs
# with CWD=repo root); overridable via EngramStore(combiner_path=…) for tests.
_DEFAULT_COMBINER_PATH = os.path.join("data", "grounding_combiner.json")


# ── Exceptions ──────────────────────────────────────────────────────


class ParentVersionMissing(Exception):
    """INV-10: bump_version() called with a concept_id that has no rows."""


class WriterFailure(Exception):
    """INV-4: outer_memory_writer.write_concept_version raised; the Kuzu
    insert was rolled back before this propagated. Wrapping preserves the
    cause for diagnosis."""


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
    """Aggregate of all versions for one concept_id + composition edges.
    Returned by `read_spine()` / used by spine-aware recall (P4.H)."""

    concept_id: str
    latest_version: int
    versions: tuple[Engram, ...]
    composed_from: tuple[tuple[str, int], ...]  # (parent_concept_id, version)
    composed_into: tuple[tuple[str, int], ...]  # (child_concept_id, version)


# ── Writer protocol (duck-typed; real impl is P4.D) ─────────────────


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


# ── Groundedness formula (§P4.E) ────────────────────────────────────


@dataclass
class _GroundednessParams:
    """Defaults match titan_params.toml [synthesis.groundedness]."""

    w_e: float = 0.3   # episodic encounters
    w_c: float = 0.3   # distinct contexts
    w_p: float = 0.4   # procedural links (highest in P4 since felt=0)
    w_f: float = 0.0   # felt-state coverage (Phase 7+ populates)


def _load_groundedness_params_from_toml() -> _GroundednessParams:
    """Best-effort load of `[synthesis.groundedness]` from titan_params.toml.

    Returns the in-code defaults on any error (file missing, parse error,
    subtable missing) so tests + unit scenarios that don't need the toml
    keep working. Production synthesis_worker calls this at boot."""
    try:
        # RFP_config_as_shm_state §7.C/C.3b: read the [synthesis] section from
        # the SHM slot (config-as-state, INV-CFG-7) instead of re-parsing
        # titan_params.toml. SHM-absent (pytest/pre-daemon) falls back inside
        # get_params; on any error we keep the in-code defaults below.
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
    """Smooth normalization for an unbounded count: log1p / log(1+50) so a
    count of 50 saturates to ~1.0. Cheap, no candidate-pool dependency, and
    safe for first-version concepts where the count is 0."""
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
    """Per `PLAN_synthesis_engine_Phase4.md §P4.E`. Returns groundedness
    in [0.0, 1.0]. Each count term is log-normalized so any single term
    saturates at ~50; the weighted sum is clamped to [0, 1].

    `felt_coverage` is a [0, 1] float owned by the inner-outer bridge
    (Phase 7+); in P4 callers pass 0.0 and `w_f` is also 0.0 so the term
    is identically zero. Kept in the signature so the bridge phase only
    has to flip a parameter, not change the formula or callers."""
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


# ── Phase D — decomposed axes + population-percentile reduction (§7.D) ────────
# BRAIN §3.4 anti-collapse: store the 4 grounding axes ABSOLUTE/independent; the
# recall-ranking scalar is a derived percentile-normalized blend recomputed across
# the live population at the dream boundary (guaranteed discrimination, no magic
# saturation constant). At launch only `used` varies (verified/felt sparse,
# fluent=0); the variance-gated blend lets `used`'s percentile spread drive the
# scalar across [0,1], with the other axes enriching forward.

_AXIS_NAMES = ("used", "verified", "felt", "fluent")

# RFP_titan_research_agent §1.4 — how many top research-curiosity gaps ride in the
# spine snapshot for agency to pick/rotate over (a small pool, not the whole tail).
_RESEARCH_GAPS_TOP_N = 12


@dataclass
class _BlendParams:
    """[synthesis.engram.grounding] — percentile-blend weights + NARS horizon.
    Weights lean on `used` at launch (the live signal); variance-gating means a
    flat axis is excluded + the remaining weights renormalize, so the spread is
    always driven by whatever actually varies."""

    w_used: float = 0.40
    w_verified: float = 0.0   # procedural-only; N/A on thought-Engrams (§6.2.3 spine-partition / BUG-ENGRAM-AXIS-VERIFIED) — structurally 0, excluded from the thought-Engram blend
    w_felt: float = 0.20
    w_fluent: float = 0.15
    nars_k: float = 1.0


def _load_blend_params_from_toml() -> _BlendParams:
    """Best-effort load of `[synthesis.engram.grounding]`; in-code defaults on any error."""
    try:
        # RFP_config_as_shm_state §7.C/C.3b: read [synthesis.engram.grounding]
        # from the SHM slot (INV-CFG-7); defaults preserved on any error.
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
    """The 4 grounding axes stored on the Engram (§6.2.3 / §7.D, option-1 v1):
      used     = the **provisional grounding blend** (`compute_groundedness`) — the
                 consistent, stable rank base across the WHOLE population (pre-D
                 Engrams are backfilled from their stored `groundedness`, same
                 scale, no magic constant). The pure log1p-B_i decomposition
                 graduates with the §7.E learned reduction.
      verified = NARS c = n/(n+k), n = oracle scored_by evidence count.
                 PROCEDURAL-SPINE ONLY (§6.2.3 spine-partition): thought-Engram
                 consolidation passes no oracle_evidence (members are thoughts →
                 no scored_by) → 0; w_verified=0 in the blend. Column kept for
                 BRAIN-compat (BRAIN derives c from procedural TXs at ingest).
      felt     = felt_coverage (§7.C; [0,1])
      fluent   = recall-citation rate ([0,1]; 0 at launch — attribution deferred)
    The recall scalar is the population percentile-blend of these (reduce step)."""
    n = max(0, int(oracle_evidence))
    return {
        "used": float(provisional),
        "verified": (n / (n + nars_k)) if (n + nars_k) > 0 else 0.0,
        "felt": max(0.0, min(1.0, float(felt_coverage))),
        "fluent": max(0.0, min(1.0, float(fluent))),
    }


def _percentile_ranks(values: list[float]) -> list[float]:
    """Empirical-CDF percentile rank ∈ (0,1] for each value (fraction ≤ v). A
    constant population maps every value to 1.0 (no discrimination — the caller
    variance-gates flat axes out of the blend)."""
    import bisect
    n = len(values)
    if n == 0:
        return []
    srt = sorted(values)
    return [bisect.bisect_right(srt, v) / n for v in values]


def reduce_population_to_scalars(
    axes_rows: list[dict], params: _BlendParams | None = None,
) -> dict[str, float]:
    """Map [{"key", used, verified, felt, fluent}] → {key: groundedness scalar}.
    Percentile-normalize EACH axis across the population, then blend ONLY the axes
    that actually vary (variance > 1e-9), renormalizing their weights — so the
    scalar's spread is driven by whatever signal exists (at launch: `used` alone →
    full [0,1]). All-flat population → all 0.0 (nothing to discriminate on)."""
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
        # An axis joins the blend only if it BOTH varies AND carries positive
        # weight. The weight>0 guard makes a zero-weight axis (today: `verified`,
        # procedural-only per §6.2.3 spine-partition) a true exclusion — even if a
        # stray value ever makes it vary, it cannot drive the scalar (which would
        # otherwise collapse all scalars to 0 when it is the sole varying axis).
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


# RFP_titan_research_agent §1.4 — hypothesis_fork_store mints net-new fork concepts
# with a 16-hex sha256 concept_id (`hypothesis_fork_store.py:968`). Those are INTERNAL
# reasoning hypotheses, not external-knowledge gaps Titan "keeps meeting" — and being
# unverified they're low-grounded, so they'd dominate the gap rank and send autonomous
# web-research at internal artifacts. Exclude them: a research-curiosity gap must be a
# named knowledge concept, never a raw fork hash.
_HYPOTHESIS_FORK_ID = re.compile(r"[0-9a-f]{16}\Z")


def rank_research_gaps(
    candidates: list[dict], *, n: int = 5, min_used: float = 1e-9,
) -> list[dict]:
    """Rank declarative concepts as autonomous research-curiosity GAPS
    (`RFP_titan_research_agent` §1.4 step 1). Each candidate is
    `{concept_id, version, name, used, groundedness, domain_hint}`; multiple
    versions may appear → dedup to the LATEST version per concept_id first (a
    low-groundedness OLD version must not mask a grounded latest). Salience =
    `used` × (1 − groundedness) — *"I keep meeting Z but don't grasp it"*: prefers
    OFTEN-encountered AND poorly-grounded concepts; `min_used` drops never-
    encountered noise. Returns the top-n by salience, each carrying its current
    `groundedness` as the verifiable-research BASELINE. PURE (no I/O) — unit-tested.

    Self-emergent (no magic threshold): the ranking is purely relative to the live
    population's own `used`/`groundedness`; the absolute cut is only `min_used > 0`
    (encountered-at-all). `feedback_no_hardcoded_values_emergence_over_determinism`."""
    latest: dict[str, dict] = {}
    for c in candidates:
        cid = c.get("concept_id")
        if not cid:
            continue
        if _HYPOTHESIS_FORK_ID.fullmatch(str(cid)):
            continue  # internal hypothesis-fork hash — not a knowledge gap (§1.4)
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
    """Sole writer of the Kuzu Concept spine. Instantiate ONCE inside
    `synthesis_worker` (INV-Syn-3 / INV-11)."""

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
        # ── Spine-export dirty flag (BUG-SPINE-EXPORT-READ-DEGRADES-…-20260826) ──
        # The export is three UNBOUNDED scans of the Engram node table + both
        # composition-edge tables, ON the single writer thread. Measured on
        # mainnet T1 2026-09-06 at N=22,472 concepts: mean 21.5 s per pass, max
        # 54.2 s, 93.8% of all export time, an 8.6% writer-blocked duty cycle in
        # 17-54 s blocks. Everything else queues behind it (observed live as
        # `submit_sync(READ) MISSED ITS DEADLINE after 30.0s`).
        #
        # A periodic full regeneration of a near-static artifact is the wrong
        # shape, so the pass is driven by CHANGE instead of by a timer. Starts
        # TRUE: after a restart the on-disk snapshot may be missing or stale, and
        # a store that never mutates must still publish once.
        self._spine_dirty: bool = True
        #: Named rows whose VALUES changed — patchable by primary key (indexed).
        self._spine_dirty_pks: set[str] = set()
        #: Incremental exports since the last full rebuild (re-anchor budget).
        self._spine_incr_since_full: int = 0
        #: Counted reasons a FULL rebuild was forced in the current window.
        #: Measured 2026-09-07: 9 of 20 exports were still full and NOTHING
        #: recorded which mutation caused them, so "why is half the work still a
        #: 22,621-row scan?" needed archaeology. Counts, not a set: a rare
        #: structural change and one that fires constantly need different fixes.
        self._spine_full_reasons: dict = {}
        #: rows in the snapshot currently on disk — returned verbatim on a
        #: skipped pass so telemetry never reports 0 for a valid snapshot.
        self._spine_last_rows: int = 0
        # Single-writer-thread (Option C): the Kuzu spine graph is touched only
        # on the one SynthesisWriter thread (the @on_writer methods below) —
        # consolidation writes, recompute exports, and fork-gc prunes can no
        # longer race on it. Named `_db_writer` because `_writer` holds the
        # bus-only OuterMemoryWriter. INV-Syn-7 sole writer preserved. Tests
        # inject none → InlineWriter runs ops inline.
        self._db_writer = resolve_writer(db_writer)
        self._params = groundedness_params or _GroundednessParams()
        self._blend = _load_blend_params_from_toml()  # §7.D percentile-blend params
        self._clock = clock
        # §7.E — the learned grounding combiner. Loaded once; inactive (→ §7.D
        # blend) until a train-step beats the blend on held-out citation AUC.
        self._combiner_path = combiner_path or _DEFAULT_COMBINER_PATH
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
        """Materialize a brand-new spine concept at v=1.

        `created_epoch` (§7.D-knowledge DK.3 / M0) = the EMERGENT-epoch creation
        stamp (consciousness_age.bin::age_epochs at create) so the wiki-lint TTL
        can age this concept in epochs; 0.0 → grandfathered evergreen.

        Caller MUST have registered `concept_id` with CGN first (P4.C). This
        method does NOT touch CGN — that's the caller's job (separation of
        concerns: CGN registration belongs to the orchestrator, P4.G).

        Sequence (INV-4):
          1. Compute initial groundedness from supplied composed_from depth.
          2. Anchor the v=1 TX via outer_memory_writer (parent_version_tx=None).
          3. INSERT the Concept row into Kuzu, anchor_tx = writer-returned hash.
          4. Best-effort COMPOSED_FROM + COMPOSED_INTO edges to each base.

        If step 2 raises, step 3 never runs (no orphan Kuzu row).
        If step 3 raises after a successful step 2, we keep going — the TX is
        canonical, the Kuzu row is a derived index that can be rebuilt from
        the chain (INV-2). We log a HARD warning so it surfaces.
        """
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

        # Step 1: anchor the v=1 TX. Writer failure aborts the whole op. G4
        # (AUDIT §5.3): when a proof (oracle_verdict) is supplied — fork
        # graduation — emit the SINGLE canonical concept-version TX WITH the
        # derivation merkle root + companion verdict (INV-4 single write), NOT a
        # bare TX the caller then DUPLICATES with a second
        # write_concept_version_with_proof.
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
            # Pre-existing row at v=1 — surfaces a logic error in the
            # caller (P4.G must dedup before calling create_concept).
            # We don't roll back the TX (it's canonical) but we surface
            # the divergence loudly so the operator notices.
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

        # Step 4 (§7.P3a / INV-SD-16): a `domain="self"` engram (the soul-diary +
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
        """Insert v(n+1) for an existing concept. INV-3: parent stays
        immutable; INV-10: parent MUST exist or ParentVersionMissing raises.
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
            # G4 (AUDIT §5.3): with a proof (oracle_verdict, fork graduation),
            # emit the SINGLE canonical version TX WITH merkle root + companion
            # verdict (INV-4 single write); else a bare version TX.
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

        # Composition edges: each parent in composed_from must get both a
        # COMPOSED_FROM (new_version → parent) and COMPOSED_INTO
        # (new_version → parent's later compositions) edge. Per §10 the
        # bidirectional edge model means both directions are added for
        # parent-child traversal.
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
        """Explicit composition-edge maintenance — exposed for the rare case
        consolidation discovers a back-edge after the fact (e.g. v3 turns
        out to also derive from a concept already in the graph but not
        listed in derivation_evidence at bump time). Direction semantics
        match `TitanKnowledgeGraph.spine_add_composition_edge`."""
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
        """Store the provisional grounding blend + the 4 axes (§7.D, option-1) for
        this (concept_id, version). `axis_used` = the provisional blend (the stable
        rank base); the scalar is refined to the population percentile-blend by
        `recompute_population_groundedness` at the dream boundary (this provisional
        keeps recall sane between passes). Returns the provisional (0.0 if missing)."""
        new_value = compute_groundedness(
            episodic_encounters=episodic_encounters,
            distinct_contexts=distinct_contexts,
            procedural_links=procedural_links,
            felt_coverage=felt_coverage,
            params=self._params,
        )
        axes = compute_axes(
            provisional=new_value,  # the consistent, stable rank base (§7.D option-1)
            oracle_evidence=oracle_evidence,
            felt_coverage=felt_coverage,
            fluent=0.0,  # §7.E.0: fresh-version seed; the LIVE recall-citation rate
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
        """§7.D-knowledge DK.3 (M3 contradiction / M4 orphan) — DURABLY decay a
        concept's groundedness by `factor` ∈ (0,1]. Reads the current scalar +
        writes `current·factor` to BOTH `groundedness` AND `axis_used` (the rank
        base the dream population-recompute re-blends from) so the demotion
        SURVIVES the next dream boundary — a one-shot `groundedness` write alone
        would be restored from the stale `axis_used`. This is the faithful
        "recompute_groundedness↓" of the pinned mechanic for the proportional
        decay cases (M2 volatile-stale uses `recompute_groundedness` with zero
        inputs to drop below the floor outright). Returns the new value (0.0 if
        the row is missing / on soft-fail). Writer-thread (Kuzu writer-owned)."""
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
        """The read half of the population recompute — the only part that needs
        the writer thread up front. Split out so the percentile blend, the
        per-row callbacks and the batch assembly can run on the CALLER."""
        return self._graph.spine_read_engram_axes()

    def recompute_population_groundedness(
        self,
        fluent_lookup: Optional[Callable[[str, int], Optional[float]]] = None,
        axes_sink: Optional[Callable[[list[dict]], None]] = None,
    ) -> int:
        """Dream-boundary pass (§7.D, option-1): read EVERY Engram's axes, percentile-
        normalize the population (variance-gated blend) → write the `groundedness`
        scalar back. `axis_used` is the consistent rank base (the provisional blend);
        pre-D Engrams whose `axis_used` is still 0 are BACKFILLED once from their
        stored `groundedness` (same scale) so the WHOLE population discriminates from
        the first pass. This is what makes groundedness DISCRIMINATE (vs the old
        saturate-at-50 scalar). Returns rows updated.

        §7.E.0: `fluent_lookup(concept_id, version) → float|None` injects the LIVE
        recall-citation rate over the stored `axis_fluent` so the 4th axis varies and
        enters the blend; `axes_sink(rows)` receives the final per-Engram axes for the
        recall-event snapshot cache. Both optional/soft — None = §7.D behaviour."""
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
            # §7.E.0 — override the stored (stale) fluent with the live citation rate.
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
        # §7.E — reduce to the recall scalar via the LEARNED combiner when it is
        # active (O(1) per-Engram dot-product over the raw axes), else the §7.D
        # population percentile-blend. The combiner only activates after beating
        # the blend on held-out citation AUC, so this is a safe, self-gated swap.
        if self._combiner.is_active():
            scalars = {r["key"]: self._combiner.score(r) for r in rows}
        else:
            scalars = reduce_population_to_scalars(rows, self._blend)
        # ── still on the CALLER thread: assemble the write batch ────────
        # Also MEASURES how many scalars actually moved. Not acted on yet: a
        # percentile blend perturbs nearly every value, so whether skipping is
        # worth anything is an empirical question, and guessing at it is how
        # this arc lost two days. Log the number, decide from the number.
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

        # ── ONE unit of work; the WRITER slices it (INV-Syn-32 batch clause).
        # The caller-side chunking this replaces forced 39 round-trips, inflated
        # the recompute 366s→457s and consolidation 83–192s→790s, and silently
        # dropped 1,000 rows when two chunks reported a missed deadline
        # (T1 2026-08-23). Awaiting the future is the happens-before edge — every
        # write has landed when it returns — which is what INV-Syn-21 needs.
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
            # ROWS, never slices — they differ by up to the slice size, and
            # confusing them re-creates the 18413/19413 mis-report from the
            # other side (RFP_writer_batch_unit R2).
            n = _res.ok_rows
            if _res.failed_slices:
                logger.warning(
                    "[EngramStore] recompute_population: %d slice(s) failed, "
                    "%d rows written; first errors: %s",
                    _res.failed_slices, _res.ok_rows, _res.errors[:3])
        except Exception as e:
            logger.warning(
                "[EngramStore] recompute_population: batch write failed: %s", e)
        # §7.E.0 — denormalize the fresh axes for the recall-event snapshot cache.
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
        """§7.E — offline train-step (dream boundary / boot; idle-gated by the
        caller). Retrain the learned combiner on the recall-citation `events`
        ([(axes-record, cited-bool)]); it SELF-GATES (activates only if it beats
        the §7.D percentile-blend on held-out citation AUC) and is hot-swapped +
        persisted in place. The blend baseline is the very reduction it would
        replace, computed via `reduce_population_to_scalars` on the holdout (the
        callable is injected to avoid a grounding_combiner→engram_store circular
        import). Soft-fail → keep prior state. Returns the metrics dict."""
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
        """One-time content backfill of the advisory §7.F `domain_hint` for pre-
        Phase-F Engrams (BUG-ENGRAM-DOMAIN-HINT-NOT-BACKFILLED). Phase F set
        `domain_hint` only at consolidation time (the LLM `DOMAIN:` line);
        Engrams that predate it carry "". This pass reads every Engram and, for
        each whose `domain_hint` is blank, derives a coarse advisory hint from
        its NAME via `derive_fn(name, memory_type) -> str` (the cheap classifier
        sanctioned by the §7.F fix-plan as the alternative to re-running the
        LLM) and SETs it. Engrams that already carry a hint are NEVER touched; a
        derive of "" leaves the row blank (test artifacts / low-confidence).

        IDEMPOTENT + cheap (bounded Engram count) — safe to run every boot,
        mirroring the §7.D population-recompute precedent. Runs INSIDE
        synthesis_worker (the sole SynthesisWriter, G21) so it owns the Kuzu RW
        handle — no external-process lock conflict. Returns rows updated."""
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
                "[EngramStore] domain_hint backfill: %d/%d Engrams labeled "
                "(§7.F)", n, len(rows))
        return n

    @on_writer
    def recompute_groundedness_batch(
        self,
        rows: Iterable[dict],
    ) -> int:
        """Apply recompute_groundedness across a batch. Each input row is
        a dict with keys: concept_id, version, episodic_encounters,
        distinct_contexts, procedural_links, felt_coverage (optional).
        Returns the number of rows successfully updated."""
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

    # ── Spine-export change tracking ────────────────────────────────────
    # `EngramStore` is the SOLE caller of every graph mutator the export reads
    # (`spine_create_concept_node`, `spine_update_groundedness`,
    # `spine_update_groundedness_bulk`, `spine_add_composition_edge`,
    # `spine_set_domain_hint`) — verified 2026-09-06 by grep across titan_hcl/,
    # and consistent with G21 single-writer. That is what makes a flag here
    # sufficient rather than merely convenient.

    def mark_spine_dirty(self, reason: str = "unspecified") -> None:
        """Record that the exported view changed STRUCTURALLY → full rebuild.

        Over-marking is SAFE (one redundant export); under-marking is a silently
        stale cross-process snapshot, so when in doubt, mark.

        `reason` is not decoration: a full rebuild reads all 22,621 rows and
        blocks the single writer for 12-62 s, so knowing WHICH mutation forces
        one is the difference between fixing the right thing and guessing.
        """
        self._spine_dirty = True
        _r = str(reason or "unspecified")
        self._spine_full_reasons[_r] = self._spine_full_reasons.get(_r, 0) + 1

    def mark_spine_clean(self) -> None:
        """Clear the flag. ⚠️ Only ever call this BEFORE reading the rows —
        see `begin_spine_export`."""
        self._spine_dirty = False
        self._spine_dirty_pks.clear()
        self._spine_full_reasons.clear()

    def mark_spine_row_dirty(self, concept_id: str, version: int) -> None:
        """Record that ONE existing row's values changed — patchable.

        Use only where the row already exists in the snapshot. Anything changing
        the snapshot's SHAPE (a new concept, a version bump, a new composition
        edge) must call `mark_spine_dirty()` instead: a patch merges changed rows
        into the previous file and can never ADD a row it has never seen.
        """
        try:
            self._spine_dirty_pks.add(
                self._graph._spine_pk(concept_id, int(version)))
        except Exception as _pk_err:  # noqa: BLE001
            # Cannot name the row → fall back to the safe, expensive answer.
            # ⚠️ LOUD on purpose. A silent fallback here would degrade every
            # incremental export to a full 22k-row scan while every surrounding
            # check still reported success — the exact shape this arc keeps
            # finding. If this fires, incremental export is OFF, not merely slow.
            if not getattr(self, "_spine_pk_warned", False):
                self._spine_pk_warned = True
                logger.warning(
                    "[EngramStore] cannot build a spine PK (%s) — incremental "
                    "export is DISABLED, every pass falls back to a full scan",
                    _pk_err)
            self.mark_spine_dirty("pk_unavailable")

    def spine_full_reasons(self) -> dict:
        """Counted reasons a full rebuild is pending, for the current window."""
        return dict(self._spine_full_reasons)

    def spine_dirty_pks(self) -> set:
        return set(self._spine_dirty_pks)

    def spine_export_mode(self) -> str:
        """"full" | "incremental" | "none" — decided, never guessed.

        FULL wins whenever both apply: a structural change in the window must
        never be downgraded to a patch because a value update also happened. FULL
        also wins once the re-anchor budget is spent, so a patch-maintained
        snapshot cannot drift indefinitely.
        """
        if self._spine_dirty:
            return "full"
        if self._spine_incr_since_full >= SPINE_REANCHOR_EVERY:
            return "full"
        if self._spine_dirty_pks:
            return "incremental"
        return "none"

    def note_spine_exported(self, mode: str) -> None:
        """Record a completed export so the re-anchor budget stays honest."""
        if mode == "full":
            self._spine_incr_since_full = 0
        elif mode == "incremental":
            self._spine_incr_since_full += 1

    def spine_needs_export(self) -> bool:
        """True when a mutation has landed since the last export began.

        Cheap and side-effect-free: it must never touch the graph, or the check
        would cost what it is trying to avoid.
        """
        return self.spine_export_mode() != "none"

    def begin_spine_export(self) -> None:
        """🔒 Clear the flag BEFORE the rows are read. Never after.

        Clearing afterwards would wipe any mutation that landed *during* the
        export, and that change would not reach the snapshot until some later,
        unrelated write dirtied the flag again — a silently stale snapshot,
        strictly worse than an expensive fresh one. Clearing first means a
        concurrent mutation re-dirties and the next pass re-exports: at worst one
        redundant export, never a lost one. (Same ordering argument as INV-DISK-1:
        release before deciding.)

        ⚠️ Clears the dirty SET as well as the flag. An earlier version cleared
        only the flag, so after one incremental export the pks stayed set, the
        mode stayed "incremental" forever, and every pass re-patched the same
        rows and rewrote the whole 8.5 MB snapshot. No test caught it because
        none asserted the POST-CONDITION — that a completed export leaves
        nothing to do. There is one now.
        """
        self._spine_dirty = False
        self._spine_dirty_pks.clear()
        self._spine_full_reasons.clear()

    @on_writer(READ)
    def _fetch_spine_rows_by_pk(self, pks: list) -> list:
        """Fetch ONLY the named rows, by the table's one indexed column.

        `pk` is the Engram table's `PRIMARY KEY` (Kuzu 0.11 has no composite PK,
        so it is a synthetic `<concept_id>:v<version>`). It is the ONLY indexed
        column — which is why the dirty set is keyed on it and why filtering on
        `version` was rejected: an unindexed predicate still scans all 22,472
        rows and reduces only what is RETURNED, not the cost.

        Same 12 columns and the same GIL-yield discipline as the full scan, so a
        patched row is byte-for-byte what a rebuild would have produced.
        """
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
        """The ONLY part of the spine export that needs the writer thread.

        Runs the three Kuzu queries and drains their result sets into plain
        Python lists, then returns. Result-set iteration IS a handle operation
        (`_GuardedConn`: "result objects are consumed inside the same submitted
        closure, on the writer thread"), so it cannot move — but everything
        after it can, and that is where the time was going.

        INV-Syn-32 / BUG-SPINE-EXPORT-IS-A-90S-OP-ON-THE-WRITER-THREAD-20260822:
        `export_snapshot` used to hold the single writer thread for the WHOLE
        export — dict building, sort, gap ranking and a full-history
        `json.dump` — measured at 90–180 s on a loaded box against a ~9 s
        healthy baseline. Nothing else could be scheduled meanwhile, which is
        why the nightly fork GC's 30 s read never once got a slot. That is a
        direct violation of `@on_writer`'s own contract: *pure native-handle op,
        no heavy compute*."""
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
        """The ONE row→snapshot-dict mapping.

        Both the full rebuild and the incremental patch go through this. When it
        lived only inside the full path, the patch grew a second, subtly
        different copy (no float()/int() coercion, no None-defaults) and produced
        rows that LOOKED right and were not equal to a rebuild's. A load-bearing
        fact with two definitions already has a bug waiting.
        """
        return {
            "concept_id": row[0],
            "version": int(row[1]),
            "name": row[2],
            "memory_type": row[3],
            "groundedness": float(row[4]),
            "anchor_tx": row[5],
            "created_at": float(row[6]),
            # The 4 decomposed grounding axes (§7.D), visible on the API.
            "axis_used": float(row[7]) if row[7] is not None else 0.0,
            "axis_verified": float(row[8]) if row[8] is not None else 0.0,
            "axis_felt": float(row[9]) if row[9] is not None else 0.0,
            "axis_fluent": float(row[10]) if row[10] is not None else 0.0,
            # §7.F advisory domain hint (free-text; "" when unset).
            "domain_hint": row[11] if row[11] is not None else "",
        }

    def _export_snapshot_patched(self, snapshot_path: str, pks: list):
        """Merge only the changed rows into the previous snapshot.

        Returns the new row count, or **None** to mean *"I could not do this
        safely — rebuild instead."* Every failure path returns None rather than
        writing something partial: a silently stale snapshot is the failure mode
        this whole arc keeps meeting, and it is strictly worse than an expensive
        correct one.

        Safe here ONLY because the exported node set is append/update-only —
        nothing in the graph layer `DETACH DELETE`s an `Engram` (verified
        2026-09-07; `tests/test_spine_incremental_export.py` fails if a delete
        path is ever added). A patch can never notice a row that vanished.
        """
        import json as _json
        import os as _os

        # ⚠️ NARROW on purpose. The first version of this caught bare `Exception`
        # around the load — and `json` was not imported in this module, so every
        # patch raised NameError, was swallowed, and silently declined to a full
        # rebuild. It "worked" and did nothing, which is the exact defect class
        # this fix exists to remove, committed inside the fix itself. Only a
        # genuinely absent/corrupt snapshot may be handled here; a programming
        # error must surface.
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
        """Atomic JSON export of the full spine state for cross-process
        readers. Mirrors the standing_store + activation_snapshot pattern:
        synthesis_worker is the sole writer (G21); cross-process consumers
        (api process for `/v6/synthesis/engrams/*`) read this JSON
        snapshot — the same Kuzu file CANNOT be opened read-only against
        an active RW writer in Kuzu 0.11 (read_only=True still acquires
        the exclusive lock), so the snapshot pattern is the canonical
        cross-process read surface.

        Schema:
            {
              "version": 1,
              "exported_at": <wall-clock seconds>,
              "concepts": [
                {concept_id, version, name, memory_type, groundedness,
                 anchor_tx, created_at},
                ...
              ],  # ALL versions of every concept (sorted concept_id asc, version asc)
              "composition_edges": {
                "from": [[(from_id, from_ver), (to_id, to_ver)], ...],
                "into": [[(from_id, from_ver), (to_id, to_ver)], ...]
              }
            }

        Atomic write via tmp + os.replace. Returns the total concept-row
        count in the snapshot (NOT the latest-version count — full
        history). Empty graph → returns 0 and writes a minimal payload
        so the api endpoint can distinguish "spine empty" from "snapshot
        missing".
        """
        # ── Change-driven: skip the whole pass when nothing has mutated ──
        # This is the 8.6% writer-blocked duty cycle, removed rather than made
        # cheaper. `spine_needs_export()` touches no handle, so the check itself
        # costs nothing on the writer. Returns the LAST known row count so the
        # caller's telemetry stays truthful about the snapshot on disk (which is
        # still valid — that is the whole point of skipping).
        _mode = self.spine_export_mode()
        if _mode == "none":
            logger.debug(
                "[EngramStore] export_snapshot skipped — spine unchanged since "
                "the last export (%d rows on disk)", self._spine_last_rows)
            return self._spine_last_rows
        _pks = self.spine_dirty_pks()
        # 🔒 Clear BEFORE the read, never after — a mutation landing mid-export
        # must re-dirty and be picked up next pass, not be wiped by the clear.
        self.begin_spine_export()
        # Observable on purpose: shape 2's skip was DEBUG-only, and the skip rate
        # had to be reconstructed afterwards from an unrelated systematic sample.
        # One line per export (not per pass) is cheap and makes the next
        # measurement a read instead of archaeology.
        logger.info("[EngramStore] spine export mode=%s rows_changed=%d "
                    "incr_since_full=%d full_reasons=%s", _mode, len(_pks),
                    self._spine_incr_since_full,
                    ",".join(f"{k}x{v}" for k, v in
                             sorted(self.spine_full_reasons().items())) or "-")

        if _mode == "incremental":
            _n = self._export_snapshot_patched(snapshot_path, sorted(_pks))
            if _n is not None:
                self.note_spine_exported("incremental")
                self._spine_last_rows = _n
                return _n
            # Patch impossible (no prior snapshot, unreadable, or the by-pk read
            # failed) → rebuild rather than ship something stale.
            logger.info("[EngramStore] spine export mode=full (patch declined)")
            _mode = "full"

        # ── the handle op, and ONLY the handle op, on the writer thread ──
        concepts_raw, from_raw, into_raw = self._fetch_spine_export_rows()

        # ── everything below runs on the CALLER thread ────────────────────
        # (the export daemon thread). None of it touches a native handle, so
        # none of it belongs on the single writer. This is the split the
        # @on_writer contract prescribes and it is what unblocks every other
        # op during an export.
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

        # RFP_titan_research_agent §1.4 step 2 — the autonomous research-curiosity
        # GAPS ride in this same snapshot (no extra Kuzu read; computed from the
        # `concepts` already fetched). agency_worker reads them cross-process to pick
        # a target concept Z + its groundedness BASELINE for the verifiable loop.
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

        # ── SPLIT BY ACCESS PATTERN (2026-08-23) ────────────────────────
        # `composition_edges` was 23.3 MB of a 28.9 MB file — 81 % — with
        # exactly ONE consumer (the api per-engram detail endpoint). Metrics,
        # the chat-path SnapshotSpineReader, soul_diary and agency all parsed
        # those 23.3 MB and never touched them. `json.load` holds the GIL, so
        # that was a multi-second freeze of every Python thread in each
        # reader's process, repeatedly, for bytes nobody wanted.
        #
        # The edges MOVE; they are not copied. No fact gains a second home, so
        # there is no derived view to keep in step.
        #
        # `snapshot_id` stamps BOTH files identically so a reader can DETECT
        # skew rather than silently joining fresh concepts to stale edges.
        # Write order is EDGES FIRST, concepts last: the concepts file is the
        # commit point, so a reader holding generation N of concepts is
        # guaranteed the edge file is at least generation N.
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
            #: An explicit POINTER, not a deletion. A reader that still expects
            #: edges here finds a signpost instead of silently getting `{}` and
            #: reporting "no edges" — the false green this split would
            #: otherwise have manufactured.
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
        self._spine_last_rows = len(concepts)
        self.note_spine_exported("full")
        return len(concepts)

    @on_writer
    def latest_concept(self, concept_id: str) -> Optional[dict]:
        """The latest-version row for ``concept_id`` (``{concept_id, version,
        name, memory_type, groundedness, anchor_tx, created_at, ...}``) or
        ``None`` if the concept does not exist yet. Thin public wrapper over
        ``spine_get_latest_concept`` — the create-vs-bump dedup probe for the
        DK.1 research-concept seed (RFP §7.D-knowledge): a confirmed research
        finding whose proposed ``concept_id`` already exists is a
        ``bump_version`` refinement (INV-OML-5 mutate-not-update), else a fresh
        ``create_concept``. Kuzu is writer-owned (@on_writer)."""
        return self._graph.spine_get_latest_concept(concept_id)

    @on_writer
    def list_declarative_concepts(self, limit: int = 200) -> list[dict]:
        """Latest-version declarative `Engram` concepts (each `{concept_id,
        version, name, groundedness, anchor_tx, domain_hint}`), groundedness DESC.
        The DK.2 concept-of-concepts survey reads this to group base concepts by
        `domain_hint` and compose a summary (§7.D-knowledge). Kuzu is
        writer-owned (@on_writer)."""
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
        """The top-n autonomous research-curiosity GAPS (`RFP_titan_research_agent`
        §1.4 step 1): declarative concepts Titan has ENCOUNTERED but understands
        LEAST, each carrying its current groundedness BASELINE for the verifiable
        before/after measurement. Reads the Kuzu spine (writer-owned) → ranks via
        the pure `rank_research_gaps`. Soft-fail → []."""
        try:
            candidates = self._graph.spine_research_gap_candidates()
        except Exception as e:  # noqa: BLE001
            swallow_warn('[EngramStore] lowest_grounded_concepts read failed', e,
                         key="synthesis.engram_store.lowest_grounded_concepts_read_failed", throttle=100)
            return []
        return rank_research_gaps(candidates, n=int(n), min_used=float(min_used))

    @on_writer
    def concept_has_consumers(self, concept_id: str) -> bool:
        """§7.D-knowledge DK.3 (M4) — True if any Engram composes FROM this
        concept (an incoming `COMPOSED_FROM` edge). The orphan pass keeps a
        concept that something else cites. Kuzu writer-owned (@on_writer)."""
        try:
            return bool(self._graph.spine_concept_has_consumers(str(concept_id)))
        except Exception as e:  # noqa: BLE001
            swallow_warn(f'[EngramStore] concept_has_consumers({concept_id}) failed', e,
                         key="synthesis.engram_store.concept_has_consumers_failed", throttle=100)
            return True  # conservative — never orphan on a read error

    def read_spine_strands(self, concept_id: str, version: int) -> Optional[dict]:
        """Four spine strands for a (concept_id, version) as Timechain-anchor
        (tx_hash) lists — the read surface CGNMeaningOracle.meaning_of consumes
        (INV-Syn-1 read path; G3, AUDIT §5.3).

        Per ARCHITECTURE_synthesis_engine.md §6 ("Episodic + declarative strands
        of the spine are Timechain-ref'd, not separate Kuzu nodes — Timechain is
        canonical, INV-2") the strands are NOT separate Kuzu tables; they are
        anchor-hash lists derived from the populated spine — the concept-
        version's own anchor_tx (its definitional/declarative TX, §10) plus its
        COMPOSED_FROM parents' anchor_tx bucketed by each parent's memory_type:
          declarative := [self.anchor_tx] + declarative-typed parents
          procedural  := procedural-typed parents (the USES_SKILL strand is
                          schema-only/unpopulated; composed-from procedural
                          bases are the faithful Timechain-anchored proxy)
          episodic    := episodic-typed parents
          felt        := [] (Phase-7 inner-outer-bridge strand; no Kuzu data
                          backs felt yet → felt coverage = 0; INV-Syn-1: never
                          invent a grounding. The bridge extends Concept with
                          felt anchors later, §15.6.)
        meta-typed parents are not one of the four strands (§6) and are skipped.

        version <= 0 → latest (matches ConceptRef default version=0); >= 1 →
        exact. Missing concept → None (CGNMeaningOracle treats None as an empty
        MeaningStrand). Runs on the single writer thread (@on_writer): Kuzu is
        writer-owned, so off-thread reads raise WriterThreadViolation."""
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
        """Best-effort composition-edge insertion. Missing endpoints are
        logged at DEBUG; the spine is rebuildable from chain so a missed
        edge is recoverable (INV-2)."""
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
