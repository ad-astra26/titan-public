"""Synthesis Engine plug protocols — interface-complete, implementation-incremental."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol, runtime_checkable


# ─────────────────────────────────────────────────────────────────────────
# Shared scalar types
# ─────────────────────────────────────────────────────────────────────────

# Which canonical substrate. Values mirror the fork names used by
# timechain_v2.FORK_IDS where applicable; "kuzu"/"faiss"/"duckdb" are
# non-Timechain substrates.
SubstrateName = Literal["kuzu", "faiss", "timechain", "duckdb"]


SCOp = Literal[
    "search",      # arch: SEARCH — semantic similarity over a fork
    "fork_read",   # arch: FORK_READ — cross-fork query with filters
    "diff",        # arch: DIFF — temporal/state delta
    "cross_ref",   # arch: CROSS_REF — references to a TX across forks
    "get",         # generic point-lookup (kuzu/duckdb)
    "scan",        # generic range/full-scan (duckdb)
    "knn",         # FAISS top-k cosine similarity
]


# ─────────────────────────────────────────────────────────────────────────
# Substrate query / record / write result / health
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class SubstrateQuery:
    """A read request issued to a SubstratePlug."""

    op: SCOp
    args: dict[str, Any] = field(default_factory=dict)
    watermark_ts: Optional[float] = None     # consumer's freshness tolerance
    limit: int = 50


@dataclass
class Record:
    """A single result row from SubstratePlug.read()."""

    kind: Literal["row", "stale", "unsupported_op", "error"]
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class WriteResult:
    """Result of SubstratePlug.write() — synthesis_worker process only."""

    accepted: int
    rejected: int = 0
    evidence_ref: Optional[str] = None


@dataclass
class SubstrateHealth:
    """Health snapshot a SubstratePlug emits — feeds the synth_status.bin watermark composer."""

    name: SubstrateName
    last_consistent_event_ts: float
    lag_s: float
    healthy: bool = True
    error: Optional[str] = None


@runtime_checkable
class SubstratePlug(Protocol):
    """Where memory lives — read-only across process boundaries, watermark-gated."""

    name: SubstrateName

    def read(self, q: SubstrateQuery) -> list[Record]:
        """Read-only, watermark-gated. Returns `Record(kind= "unsupported_op", ...)` for ops the plug has not implemented
        yet (e.g. Timechain SC ops pre-Phase-2).
        """
        ...

    def write(self, recs: list[Record]) -> WriteResult:
        """Write — synthesis_worker process ONLY. Non- synthesis-worker callers MUST NOT invoke this; it is here so the
        worker itself can adopt every substrate through a single contract.
        """
        ...

    def health(self) -> SubstrateHealth:
        """Health snapshot feeding the synth_status.bin watermark composition. Called every 60s by the recompute loop;
        emit cheaply.
        """
        ...


# ─────────────────────────────────────────────────────────────────────────
# Truth oracle
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class OracleClaim:
    """A claim submitted to a TruthOraclePlug for verification."""

    domain: str
    payload: dict[str, Any]
    importance: float = 0.5         # 0..1 — multiplies metabolic gate


@dataclass
class OracleVerdict:
    """Verdict the truth oracle returns. The verdict itself is anchored on the Timechain by the synthesis_worker
    (arch) — verification is provenanced, not just the attempt.
    """

    oracle_id: str                  # e.g. "coding_sandbox" / "solana_rpc" / "x_oracle"
    verdict: Literal["true", "false", "unknown"]
    evidence_ref: str               # opaque pointer (CAS hash / RPC sig / X tweet_id)
    cost: float                     # SOL units (free oracles report 0.0)
    latency_ms: int
    ts: float                       # monotonic time of verdict


@runtime_checkable
class TruthOraclePlug(Protocol):
    """'Is it true?' — verdict anchored on-chain (arch)."""

    oracle_id: str
    cost_class: Literal["free", "metered"]

    def can_handle(self, domain: str) -> bool: ...

    def verify(self, claim: OracleClaim) -> OracleVerdict: ...


# ─────────────────────────────────────────────────────────────────────────
# Meaning oracle (CGN — sole grounding authority)
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class ConceptRef:
    """Reference to a concept in the meaning oracle's namespace. `concept_id` is the CGN node id; `version` follows
    arch versioned concepts (a refined concept produces v(n+1) while v(n) stays immutable on-chain).
    """

    concept_id: str
    version: int = 0


@dataclass
class MeaningStrand:
    """What a concept means, from CGN's perspective. The four strands of the concept spine (arch): declarative (what
    it is), procedural (skills using it), episodic (encounters), felt (emotional ground via emot-CGN). Each strand
    is a Timechain-anchored hash list.
    """

    concept: ConceptRef
    declarative_anchors: list[str] = field(default_factory=list)
    procedural_anchors: list[str] = field(default_factory=list)
    episodic_anchors: list[str] = field(default_factory=list)
    felt_anchors: list[str] = field(default_factory=list)


@dataclass
class FeltContext:
    """Current felt state passed to CGN.ground() to ground a concept in Titan's lived emotional moment. Sourced from
    emot-CGN by the caller.
    """

    valence: float                  # -1..+1
    arousal: float                  # 0..1
    neuromods: dict[str, float] = field(default_factory=dict)   # DA/5HT/NE/GABA/ACh


@dataclass
class Grounding:
    """Result of CGN.ground() — the felt-state link CGN attached to a concept. Returned read-only to the
    synthesis_worker; CGN is the SOLE authority that creates these.
    """

    concept: ConceptRef
    grounding_id: str
    strength: float                 # 0..1
    ts: float


@runtime_checkable
class MeaningOraclePlug(Protocol):
    """'What does it mean / how does it feel?' — CGN, the sole grounding authority. The synthesis engine REQUESTS
    groundings; it never creates them.
    """

    def meaning_of(self, concept: ConceptRef) -> MeaningStrand:
        """Read-only query: what does CGN currently associate with this concept across all four strands of the spine?"""
        ...

    def ground(self, concept: ConceptRef, felt: FeltContext) -> Grounding:
        """Ask CGN to ground this concept in the given felt-state context. CGN is the sole authority — synthesis_worker
        MUST NOT bypass.
        """
        ...


# ─────────────────────────────────────────────────────────────────────────
# Proof strategy (Merkle default; ZK targeted, cost-gated)
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class Proof:
    """A proof attached to a graduation / tombstone / inclusion claim."""

    strategy: Literal["merkle", "zk"]
    commitment: bytes
    payload_ref: Optional[str] = None  # CAS hash / ZK Vault id
    cost: float = 0.0


@runtime_checkable
class ProofStrategyPlug(Protocol):
    """Merkle (default workhorse) / ZK (targeted, opt-in per fork, cost-gated) per arch +. Energy-consistent: ZK
    proving on CPU would blow the no-GPU-farm budget, so Merkle-default is principled, not merely simpler.
    """

    strategy: Literal["merkle", "zk"]

    def commit(self, payload: bytes) -> Proof:
        """Compute the commitment (root / verifier-key commit) for the payload. For Merkle: SHA-256 root. For ZK: prover
        output.
        """
        ...

    def verify(self, proof: Proof, payload: Optional[bytes] = None) -> bool:
        """Verify a previously-issued proof. Merkle verification needs the payload (or its CAS-stored leaves); ZK
        verification does not.
        """
        ...


# ─────────────────────────────────────────────────────────────────────────
# Tool (the engine's single action surface — per arch)
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class ToolCall:
    """A tool invocation issued by the synthesis engine. Every tool call is logged as a procedural-fork TX (arch) and
    oracle-verified where possible — every tool use is anchored + skill-compilable (arch).
    """

    tool_id: str                    # "coding_sandbox" | "events_teacher" | "x_research" | ...
    args: dict[str, Any]
    parent_chat_tx: Optional[str] = None   # links the call to the chat turn that issued it
    parent_goal: Optional[str] = None      # the goal-buffer entry driving the call
    parent_skill_id: Optional[str] = None  # set when invoked through procedural_skill_match
    decision_features: Optional[list] = None   # the 11-D OuterFeatures vector
    decision_action: Optional[int] = None      # the chosen action index


@dataclass
class ToolResult:
    """Result of a ToolPlug.invoke(). The result is logged as a procedural TX with the full payload content-addressed
    (Phase-0 CAS) so the chain carries only the hash reference.
    """

    tool_id: str
    success: bool
    result_summary: str             # human-readable summary
    result_full_hash: Optional[str] = None   # CAS hash of the full payload
    latency_ms: int = 0
    exception: Optional[str] = None


@runtime_checkable
class ToolPlug(Protocol):
    """The engine's single action surface."""

    tool_id: str

    def capabilities(self) -> list[str]:
        """List of capability tags the tool exposes (e.g. for x_research: `["post", "fetch_thread", "fetch_topic",
        "fetch_account"]`). Used by the engine's tool-selection in `RECALL.procedural_skill_match`.
        """
        ...

    def invoke(self, call: ToolCall) -> ToolResult: ...

    def oracle(self) -> Optional[TruthOraclePlug]:
        """Return the truth-oracle surface for this tool if it has one (e.g. coding_sandbox / x_oracle), else None."""
        ...



__all__ = [
    # Substrate
    "SubstrateName", "SCOp", "SubstrateQuery", "Record",
    "WriteResult", "SubstrateHealth", "SubstratePlug",
    # Truth oracle
    "OracleClaim", "OracleVerdict", "TruthOraclePlug",
    # Meaning oracle
    "ConceptRef", "MeaningStrand", "FeltContext", "Grounding",
    "MeaningOraclePlug",
    # Proof
    "Proof", "ProofStrategyPlug",
    # Tool
    "ToolCall", "ToolResult", "ToolPlug",
]
