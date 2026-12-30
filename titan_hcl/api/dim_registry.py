"""titan_hcl/api/dim_registry.py — Trinity 130D dim canonical registry."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, NamedTuple, Optional
from titan_hcl.params import load_titan_params

# Block layout (start_index, length, block_name).
_BLOCKS: list[tuple[int, int, str]] = [
    (0, 5, "inner_body"),
    (5, 15, "inner_mind"),
    (20, 45, "inner_spirit"),
    (65, 5, "outer_body"),
    (70, 15, "outer_mind"),
    (85, 45, "outer_spirit"),
]


# Per-block dim names (harvested from tensor modules; pinned here so the
# registry is self-contained and doesn't depend on the tensor modules at
# import time — useful for arch_map_dim_live which runs as a CLI tool).
INNER_BODY_DIM_NAMES = [
    "interoception", "proprioception", "somatosensation", "entropy", "thermal",
]

INNER_MIND_DIM_NAMES = [
    "memory_depth", "social_cognition", "perceptual_thinking",
    "emotional_thinking", "conceptual_thinking",
    "inner_hearing", "inner_touch", "inner_sight", "inner_taste", "inner_smell",
    "action_drive", "social_will", "creative_will",
    "protective_will", "growth_will",
]

INNER_SPIRIT_DIM_NAMES = [
    # SAT (15)
    "self_recognition", "authenticity", "sovereignty", "boundary_clarity",
    "temporal_continuity", "origin_connection", "growth_trajectory",
    "spatial_presence", "personality_coherence", "essence_purity",
    "resilience", "adaptability", "uniqueness", "integrity", "vitality",
    # CHIT (15)
    "self_awareness_depth", "observation_clarity", "discernment_quality",
    "integration_level", "witness_presence", "pattern_recognition",
    "wisdom_accumulation", "truth_seeking", "attention_depth",
    "reflective_capacity", "dream_awareness", "temporal_awareness",
    "spatial_awareness", "causal_understanding", "meta_cognition",
    # ANANDA (15)
    "purpose_alignment", "meaning_depth", "creative_joy", "harmony_seeking",
    "beauty_perception", "truth_resonance", "connection_fulfillment",
    "growth_satisfaction", "expression_quality", "exploration_joy",
    "rest_fulfillment", "creative_tension", "surrender_capacity",
    "gratitude_depth", "transcendence_glimpse",
]

OUTER_BODY_DIM_NAMES = [
    "interoception", "proprioception", "somatosensation", "entropy", "thermal",
]

OUTER_MIND_DIM_NAMES = [
    # thinking (5)
    "research_effectiveness", "knowledge_retrieval", "situational_awareness",
    "problem_solving", "communication_clarity",
    # feeling (5)
    "social_temperature", "social_connection", "network_weather",
    "environmental_rhythm", "external_information_flow",
    # willing (5)
    "action_throughput", "social_initiative", "creative_output",
    "protective_response", "exploration_drive",
]

OUTER_SPIRIT_DIM_NAMES = [
    # SAT (15) — Material Being. names.
    "world_recognition", "expressive_authenticity", "action_sovereignty",
    "boundary_enforcement", "operational_persistence", "origin_anchoring",
    "observable_growth", "world_footprint", "behavioral_consistency",
    "action_purity", "recovery_speed", "environmental_adaptation",
    "distinctive_voice", "transactional_integrity", "operational_vitality",
    "world_model_depth", "signal_clarity", "threat_discernment",
    "cross_domain_integration", "witness_stability", "situation_recognition",
    "knowledge_growth", "information_quality", "engagement_depth",
    "outcome_reflection", "dream_recall", "circadian_alignment",
    "network_awareness", "causal_attribution", "self_trajectory",
    # ANANDA (15) — Material Fulfillment. names.
    "purpose_effectiveness", "interaction_depth", "creative_impact",
    "system_harmony", "aesthetic_quality", "information_accuracy",
    "community_connection", "capability_growth", "expression_reach",
    "discovery_value", "graceful_rest", "creative_tension",
    "surrender_capacity", "resource_appreciation", "flow_state",
]


_DEFAULTS: dict[tuple[str, int], float] = {
    # Most dims default to 0.5 (the formula's mid-range fallback).
    # Exceptions documented below.
    # outer_spirit SAT[0] world_recognition = 1.0 if soul loaded else 0.0
    ("outer_spirit", 0): 0.0,
    # outer_spirit SAT[5] origin_anchoring = 1.0 if genesis_record else 0.0
    ("outer_spirit", 5): 0.0,
    # outer_spirit CHIT[14] = self_trajectory: cold-start formula returns 0.0
    ("outer_spirit", 29): 0.0,
    # outer_spirit ANANDA[6] community_connection: cold-start min(1, 0/5) = 0.0
    ("outer_spirit", 36): 0.0,
    # outer_spirit ANANDA[8] expression_reach: cold-start = 0.0
    ("outer_spirit", 38): 0.0,
    # outer_spirit ANANDA[11] creative_tension: cold-start (no creates) = 0.0
    ("outer_spirit", 41): 0.0,
    # outer_spirit ANANDA[14] flow_state: cold-start gated by surrender → 0.0
    ("outer_spirit", 44): 0.0,
    # inner_mind feeling[4] inner_smell —: ambient_change cold-start = 0.0
    ("inner_mind", 9): 0.0,
}


class DimEntry(NamedTuple):
    """One row of the registry."""

    full_index: int       # 0..129 — index into the 130D tensor
    block: str            # inner_body | inner_mind | inner_spirit | outer_*
    block_index: int      # 0..N-1 within the block (e.g. 0..14 for spirit)
    name: str
    default_value: float  # documented formula default when inputs absent
    spec_section: str


_BLOCK_NAMES: dict[str, list[str]] = {
    "inner_body": INNER_BODY_DIM_NAMES,
    "inner_mind": INNER_MIND_DIM_NAMES,
    "inner_spirit": INNER_SPIRIT_DIM_NAMES,
    "outer_body": OUTER_BODY_DIM_NAMES,
    "outer_mind": OUTER_MIND_DIM_NAMES,
    "outer_spirit": OUTER_SPIRIT_DIM_NAMES,
}

_BLOCK_SPEC_SECTIONS: dict[str, str] = {
    "inner_body": "§23.4",
    "inner_mind": "§23.5",
    "inner_spirit": "§23.6",
    "outer_body": "§23.7",
    "outer_mind": "§23.8",
    "outer_spirit": "§23.9",
}


def iter_registry() -> Iterator[DimEntry]:
    """Yield all 130 DimEntry rows in full-tensor order."""
    for start, length, block in _BLOCKS:
        names = _BLOCK_NAMES[block]
        spec = _BLOCK_SPEC_SECTIONS[block]
        for i in range(length):
            full_idx = start + i
            yield DimEntry(
                full_index=full_idx,
                block=block,
                block_index=i,
                name=names[i],
                default_value=_DEFAULTS.get((block, i), 0.5),
                spec_section=spec,
            )


def get_registry() -> list[DimEntry]:
    """Return the full registry as a list (130 entries)."""
    return list(iter_registry())


def get_block_for_full_index(full_index: int) -> tuple[str, int]:
    """Map a 0..129 full-tensor index to (block, block_index)."""
    for start, length, block in _BLOCKS:
        if start <= full_index < start + length:
            return block, full_index - start
    raise IndexError(f"full_index {full_index} out of range [0, 130)")


# Sanity check at import time — registry length must equal 130.
assert sum(L for _, L, _ in _BLOCKS) == 130, (
    "registry block layout does not sum to 130 dims"
)



_BLOCK_INPUT_NAMES: dict[str, list[str]] = {
    "inner_body": [
        # body_worker._collect_body_tensor — single composite "body_state"
        "body_state",
    ],
    "inner_mind": [
        "audio_state", "interaction_quality", "visual_state",
        "assessment_quality", "ambient_change", "hormone_levels",
    ],
    "inner_spirit": [
        "consciousness", "topology", "hormone_levels", "hormone_fires",
        "unified_spirit_stats", "sphere_clocks", "memory_stats",
        "expression_stats", "birth_state", "history",
    ],
    "outer_body": [
        "anchor_state", "timechain_v2_stats", "network_monitor",
        "system_sensor", "agency_stats", "hormone_levels", "circadian_stats",
    ],
    "outer_mind": [
        "meta_cgn_stats", "cgn_stats", "memory_stats", "agency_stats",
        "events_teacher_stats", "social_x_gateway_stats", "language_stats",
        "vocab_stats", "knowledge_graph_stats", "verifier_stats",
        "reflex_stats", "jailbreak_stats",
    ],
    "outer_spirit": [
        "action_stats", "creative_stats", "guardian_stats",
        "sovereignty_ratio", "uptime_ratio", "recovery_stats", "social_stats",
        "memory_stats", "hormone_levels", "solana_stats", "assessment_stats",
        "history", "anchor_state", "bus_stats", "cgn_stats",
        "meta_cgn_stats", "language_stats", "memory_growth_metrics",
        "knowledge_graph_stats", "inner_memory_stats", "jailbreak_alerts_stats",
        "output_verifier_stats", "world_footprint_inputs", "deltas_24h",
        "llm_calls_this_hour", "felt_lately",
    ],
}


_BLOCK_INPUT_TO_DIM_INDICES: dict[str, dict[str, set[int]]] = {
    # inner_body 5D — all dims read from the single composite body_state
    # (interoception, proprioception, somatosensation, entropy, thermal).
    "inner_body": {
        "body_state": {0, 1, 2, 3, 4},
    },
    "inner_mind": {
        "audio_state":          {2, 5},
        "interaction_quality":  {1, 6},
        "visual_state":         {2, 7},
        "assessment_quality":   {4, 8},
        "ambient_change":       {9},
        "hormone_levels":       {3, 10, 11, 12, 13, 14},
    },
    "outer_body": {
        "timechain_v2_stats": {0},
        "system_sensor":      {3, 4},
        "anchor_state":       {1, 2},
        "network_monitor":    {1, 2},
        "agency_stats":       {1, 2},
        "hormone_levels":     {1, 2},
        "circadian_stats":    {3},
    },
    "outer_mind": {
        "events_teacher_stats":   {2},
        "social_x_gateway_stats": {5, 6, 9, 11},
        "language_stats":         {4},
        "knowledge_graph_stats":  {1},
        "memory_stats":           {0, 1},
        "cgn_stats":              {0, 3, 14},
        "meta_cgn_stats":         {9, 14},
        "verifier_stats":         {4, 13},
        "jailbreak_stats":        {13},
        "reflex_stats":           {3},
    },
    "outer_spirit": {
        # SAT subset
        "anchor_state":           {5},
        "uptime_ratio":           {4, 14},
        "sovereignty_ratio":      {9},
        "recovery_stats":         {10},
        "action_stats":           {8, 44},
        "guardian_stats":         {3},
        "jailbreak_alerts_stats": {3},
        "solana_stats":           {13},
        "world_footprint_inputs": {7},
        "assessment_stats":       {11, 40},
        "memory_growth_metrics":  {6, 21},
        # CHIT subset
        "cgn_stats":              {15, 21, 28},
        "knowledge_graph_stats":  {15},
        "output_verifier_stats":  {17},
        "language_stats":         {22, 37},
        "memory_stats":           {25},
        "deltas_24h":             {26},
        "history":                {29},
        # ANANDA subset
        "creative_stats":         {32},
        "felt_lately":            {36, 38, 39},
        "hormone_levels":         {14, 43},
    },
}


def get_dims_for_block_input(block: str, input_name: str) -> set[int]:
    """Return the block-relative dim indices that consume ``input_name``."""
    return set(_BLOCK_INPUT_TO_DIM_INDICES.get(block, {}).get(input_name, set()))


def get_inputs_for_block_dim(block: str, block_dim_idx: int) -> set[str]:
    """Return the input arg names that this specific dim's formula reads."""
    out: set[str] = set()
    for name, indices in _BLOCK_INPUT_TO_DIM_INDICES.get(block, {}).items():
        if block_dim_idx in indices:
            out.add(name)
    return out


def filter_inputs_state_for_dim(
    block: str, block_dim_idx: int, block_inputs_state: dict[str, str]
) -> dict[str, str]:
    """Return only the entries in ``block_inputs_state`` that this dim reads."""
    relevant = get_inputs_for_block_dim(block, block_dim_idx)
    if not relevant:
        return dict(block_inputs_state)
    return {k: v for k, v in block_inputs_state.items() if k in relevant}


@dataclass
class DimFiringRecord:
    """Per-dim firing snapshot. Updated every time a tensor block fires."""
    full_index: int
    name: str
    block: str
    block_index: int
    spec_default: float
    spec_section: str
    last_value: Optional[float] = None
    last_value_ts: Optional[float] = None  # epoch when block last produced


@dataclass
class BlockFiringRecord:
    """Per-block firing metadata. One per tensor block (6 total)."""
    block: str
    last_call_ts: Optional[float] = None
    calls_total: int = 0
    last_inputs_state: dict[str, str] = field(default_factory=dict)
    # last_inputs_state values: "real" (non-None, has content) | "default"
    # (passed but matches a default like 0.5/1.0/empty-dict) | "absent"
    # (None or not passed).


def _classify_input(name: str, value: Any) -> str:
    """Classify an input arg value as 'real' | 'default' | 'absent'."""
    if value is None:
        return "absent"
    # Empty dict / list = absent (producer didn't populate)
    if isinstance(value, (dict, list)) and not value:
        return "absent"
    # Numeric defaults (the "neutral" values)
    #   0.5 = mid-range default, 0.0 = cold-start zero, 1.0 = full-presence
    if isinstance(value, (int, float)):
        # Specific neutral values that producers return when their underlying
        # data source is absent. Treat these as DEFAULT (not REAL).
        if value in (0.5, 0.0, 1.0) and name in {
            "interaction_quality", "assessment_quality", "ambient_change",
            "sovereignty_ratio", "uptime_ratio",
        }:
            return "default"
        return "real"
    # Dict/list with content = real
    return "real"


class DimFiringTracker:
    """Process-local tracker + SHM publisher. closes the api_process_separation_enabled=true blind-spot where the API
    process couldn't see in-memory tracker state from worker subprocesses.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._dims: dict[int, DimFiringRecord] = {}
        self._blocks: dict[str, BlockFiringRecord] = {}
        # Initialize all 130 dim records + 6 block records from the
        # canonical registry — guarantees the endpoint always returns
        # the full 130 even before any tensor has fired.
        for entry in iter_registry():
            self._dims[entry.full_index] = DimFiringRecord(
                full_index=entry.full_index,
                name=entry.name,
                block=entry.block,
                block_index=entry.block_index,
                spec_default=entry.default_value,
                spec_section=entry.spec_section,
            )
        for _, _, block_name in _BLOCKS:
            self._blocks[block_name] = BlockFiringRecord(block=block_name)

    def record_block(
        self,
        block: str,
        values: list[float],
        inputs: dict[str, Any],
        ts: Optional[float] = None,
    ) -> None:
        """Called by each tensor producer immediately after computing values."""
        if block not in self._blocks:
            return  # unknown block — ignore (defensive)
        ts = ts if ts is not None else time.time()
        # Classify each input
        expected = _BLOCK_INPUT_NAMES.get(block, [])
        inputs_state: dict[str, str] = {}
        for name in expected:
            if name not in inputs:
                inputs_state[name] = "absent"
            else:
                inputs_state[name] = _classify_input(name, inputs[name])
        # Find block layout
        block_start = None
        block_len = None
        for start, length, name in _BLOCKS:
            if name == block:
                block_start = start
                block_len = length
                break
        if block_start is None or block_len is None:
            return
        with self._lock:
            br = self._blocks[block]
            br.last_call_ts = ts
            br.calls_total += 1
            br.last_inputs_state = inputs_state
            # Update per-dim values
            for i in range(min(block_len, len(values))):
                full_idx = block_start + i
                rec = self._dims.get(full_idx)
                if rec is None:
                    continue
                try:
                    rec.last_value = float(values[i])
                except (TypeError, ValueError):
                    rec.last_value = None
                rec.last_value_ts = ts

    def get_dim_record(self, full_index: int) -> Optional[DimFiringRecord]:
        with self._lock:
            return self._dims.get(full_index)

    def get_all_dim_records(self) -> list[DimFiringRecord]:
        with self._lock:
            return [self._dims[i] for i in range(130) if i in self._dims]

    def get_block_record(self, block: str) -> Optional[BlockFiringRecord]:
        with self._lock:
            return self._blocks.get(block)

    def get_all_block_records(self) -> dict[str, BlockFiringRecord]:
        with self._lock:
            return dict(self._blocks)

    def reset(self) -> None:
        """Reset the tracker (test hook)."""
        with self._lock:
            self.__init__()


# Process-singleton accessor.
_TRACKER: Optional[DimFiringTracker] = None
_TRACKER_LOCK = threading.Lock()


def get_firing_tracker() -> DimFiringTracker:
    """Return the process-local singleton tracker. Lazy-initialized."""
    global _TRACKER
    if _TRACKER is None:
        with _TRACKER_LOCK:
            if _TRACKER is None:
                _TRACKER = DimFiringTracker()
    return _TRACKER


def reset_firing_tracker() -> None:
    """Reset the singleton (test hook)."""
    global _TRACKER
    with _TRACKER_LOCK:
        _TRACKER = None




_SHM_READERS: dict[str, Any] = {}


def read_all_blocks_from_shm() -> dict[str, dict]:
    """Read every block's firing slot via StateRegistryReader."""
    try:
        from titan_hcl.core.state_registry import (
            StateRegistryReader, ensure_shm_root, resolve_titan_id,
        )
        from titan_hcl.logic.dim_firing_state_specs import (
            DIM_FIRING_SPEC_BY_BLOCK,
        )
    except Exception:
        return {}
    out: dict[str, dict] = {}
    try:
        titan_id = resolve_titan_id()
        shm_root = ensure_shm_root(titan_id)
    except Exception:
        return {}
    import msgpack
    for block, spec in DIM_FIRING_SPEC_BY_BLOCK.items():
        reader = _SHM_READERS.get(block)
        if reader is None:
            try:
                reader = StateRegistryReader(spec, shm_root)
                _SHM_READERS[block] = reader
            except Exception:
                continue
        try:
            blob = reader.read_variable()
            if blob is None or len(blob) == 0:
                continue
            payload = msgpack.unpackb(blob, raw=False)
            if isinstance(payload, dict):
                out[block] = payload
        except Exception:
            continue
    return out
