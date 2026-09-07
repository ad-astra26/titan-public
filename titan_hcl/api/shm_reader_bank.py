"""titan_hcl/api/shm_reader_bank.py — typed shm-registry readers for the api_subprocess."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from titan_hcl.core.state_registry import (
    CHI_STATE,
    CODING_EXPLORER_STATE,
    EPOCH_COUNTER,
    HORMONAL_STATE,
    IDENTITY,
    INNER_BODY_5D,
    INNER_MIND_15D,
    INNER_SELF_INSIGHT,
    INNER_SPIRIT_45D,
    SELF_REFLECTION_STATE,
    NEUROMOD_STATE,
    OUTER_BODY_5D,
    OUTER_MIND_15D,
    OUTER_SPIRIT_45D,
    PI_HEARTBEAT_STATE,
    SPHERE_CLOCKS_STATE,
    CGN_BETA_STATE,
    NS_PROGRAM_URGENCIES_INPUT,
    StateRegistryReader,
    TITANVM_REGISTERS,
    TOPOLOGY_30D,
    TRAJECTORY_STATE,
    TRINITY_STATE,
    resolve_shm_root,
    resolve_titan_id,
)
from titan_hcl.logic.session3_state_specs import (
    AGENCY_STATE_SPEC,
    ASSESSMENT_STATE_SPEC,
    OUTPUT_VERIFIER_STATE_SPEC,
    REFLEX_STATE_SPEC,
    SOCIAL_PERCEPTION_STATE_SPEC,
    TIMECHAIN_STATE_SPEC,
)
from titan_hcl.logic.session4_state_specs import (
    BODY_STATE_SPEC,
    EVENTS_TEACHER_STATE_SPEC,
    LANGUAGE_STATE_SPEC,
    MIND_STATE_SPEC,
    SPIRIT_SUPPLEMENTAL_STATE_SPEC,
)
from titan_hcl.logic.spirit_state_specs import (
    FILTER_DOWN_STATE_SPEC,
    RESONANCE_METADATA_SPEC,
    RESONANCE_STATE_SPEC,
    UNIFIED_SPIRIT_METADATA_SPEC,
)
from titan_hcl.logic.memory_state_specs import MEMORY_STATE_SPEC
from titan_hcl.logic.social_graph_state_specs import SOCIAL_GRAPH_STATE_SPEC
from titan_hcl.logic.dream_state_specs import DREAM_STATE_SPEC
from titan_hcl.logic.metabolism_state_specs import METABOLISM_STATE_SPEC
from titan_hcl.logic.life_force_state_specs import LIFE_FORCE_STATE_SPEC
from titan_hcl.logic.meditation_state_specs import MEDITATION_STATE_SPEC
from titan_hcl.logic.studio_state_specs import STUDIO_STATE_SPEC
from titan_hcl.logic.expression_state_specs import EXPRESSION_STATE_SPEC
from titan_hcl.logic.inner_perception_state_specs import (
    INNER_PERCEPTION_STATE_SPEC)
from titan_hcl.logic.interface_advisor_specs import (
    INTERFACE_ADVISOR_STATE_SPEC,
)
from titan_hcl.logic.soul_state_specs import SOUL_STATE_SPEC
from titan_hcl.logic.cgn_engine_state_specs import CGN_ENGINE_STATE_SPEC
from titan_hcl.logic.consciousness_age_state_specs import (
    CONSCIOUSNESS_AGE_SPEC,
)
from titan_hcl.logic.spirit_state_specs import (
    CONSCIOUSNESS_STATE_SPEC,
)
from titan_hcl.logic.reasoning_state_specs import REASONING_STATE_SPEC
from titan_hcl.logic.meta_reasoning_state_specs import META_REASONING_STATE_SPEC
from titan_hcl.logic.meta_teacher_state_specs import META_TEACHER_STATE_SPEC
from titan_hcl.logic.experience_stats_specs import EXPERIENCE_STATS_SPEC
from titan_hcl.logic.guardian_state_specs import GUARDIAN_STATE_SPEC
from titan_hcl.logic.llm_state_specs import LLM_STATE_SPEC
from titan_hcl.logic.media_state_specs import MEDIA_STATE_SPEC
from titan_hcl.logic.msl_state_specs import MSL_STATE_SPEC
from titan_hcl.logic.network_state_specs import NETWORK_STATE_SPEC

logger = logging.getLogger(__name__)


# ── Schema labels ─────────────────────────────────────────────────────
# Index → name lookup so Python-side reads return labelled dicts instead
# of raw arrays. Endpoint code stays readable (no magic offsets).

NEUROMOD_NAMES = ["DA", "5HT", "NE", "ACh", "Endorphin", "GABA"]

CHI_FIELD_NAMES = ["total", "spirit", "mind", "body", "coherence", "urgency"]

SPHERE_CLOCK_NAMES = [
    "inner_body", "inner_mind", "inner_spirit",
    "outer_body", "outer_mind", "outer_spirit",
]
SPHERE_CLOCK_FIELDS = [
    "radius", "scalar_position", "phase", "contraction_velocity",
    "pulse_count", "consecutive_balanced", "last_pulse_age_s",
]

NS_PROGRAM_NAMES = [
    "REFLEX", "FOCUS", "INTUITION", "IMPULSE", "METABOLISM",
    "CREATIVITY", "CURIOSITY", "EMPATHY", "REFLECTION",
    "INSPIRATION", "VIGILANCE",
]
NS_PROGRAM_FIELDS = ["urgency", "fire_count", "total_updates", "last_loss"]

# 11-hormone schema (HormonalSystem). Each row = (level, target
# acceleration, decay) per hormone. Names mirror HormonalSystem.hormone_names.
HORMONE_NAMES = [
    "cortisol", "adrenaline", "oxytocin", "dopamine", "serotonin",
    "endorphin", "melatonin", "growth_hormone", "insulin",
    "thyroid", "estrogen",
]
HORMONE_FIELDS = ["level", "target", "acceleration", "decay"]

TOPOLOGY_PART_NAMES = [
    "inner_body", "inner_mind", "inner_spirit",
    "outer_body", "outer_mind", "outer_spirit",
]
TOPOLOGY_FIELDS = ["coherence", "magnitude", "velocity", "direction", "polarity"]

# Numerical-zero threshold matching titan-rust/.../topology.rs:MIN_MAGNITUDE
# (1e-10) — guards cosine_sim and polarity from zero-magnitude divergence.
_LAYER_OBS_MIN_MAGNITUDE = 1e-10


def _derive_layer_observable(tensor: list[float]) -> dict[str, float]:
    """Python mirror of Rust `topology::TopologyEngine::derive_layer_observables` per-layer derivation. Stateless (no
    prev-tick history), so velocity + direction degrade to 0.0. The 3 stateless fields (coherence, magnitude,
    polarity) are exact 1:1 with the Rust impl.
    """
    from titan_hcl.logic.middle_path import layer_coherence
    n = len(tensor)
    if n == 0:
        return {f: 0.0 for f in TOPOLOGY_FIELDS}
    # Magnitude = l2_norm / sqrt(N) clamped [0, 1] (normalized).
    mag_sq = sum(v * v for v in tensor)
    mag_norm = mag_sq ** 0.5
    magnitude = max(0.0, min(1.0, mag_norm / (n ** 0.5))) if n > 0 else 0.0
    # Coherence = `1 - variance/0.25` (canonical Python middle_path formula).
    coherence = layer_coherence(tensor)
    # Polarity = (mean - 0.5) * 2 clamped [-1, 1]; 0 for zero-magnitude
    # (parity with Rust topology.rs:tensor_polarity).
    if mag_sq < _LAYER_OBS_MIN_MAGNITUDE:
        polarity = 0.0
    else:
        mean = sum(tensor) / n
        polarity = max(-1.0, min(1.0, (mean - 0.5) * 2.0))
    return {
        "coherence": round(float(coherence), 6),
        "magnitude": round(float(magnitude), 6),
        "velocity": 0.0,    # stateless reader; Rust tracks prev_magnitudes
        "direction": 0.0,   # same — sign(Δmag) requires prev state
        "polarity": round(float(polarity), 6),
    }

# 45D inner spirit slot labels (per spirit_tensor.collect_spirit_45d).
INNER_SPIRIT_GROUPS = {
    "SAT":    slice(0, 15),
    "CHIT":   slice(15, 30),
    "ANANDA": slice(30, 45),
}

# 162D Trinity layout (per state_registry.py:606-609).
TRINITY_GROUPS = {
    "full_130dt":         slice(0, 130),
    "full_30d_topology":  slice(130, 160),
    "journey":            slice(160, 162),  # (curvature, density)
}


# ── Helper: read metadata + payload, return structured dict ───────────

def _payload_with_meta(
    reader: StateRegistryReader,
    name: str,
) -> tuple[np.ndarray | None, float | None, int | None]:
    """Returns (payload, age_seconds, seq) — None tuple on read failure."""
    payload = reader.read()
    if payload is None:
        return (None, None, None)
    meta = reader.read_meta()
    if meta is None:
        # Should not happen if read() succeeded, but defensive.
        return (payload, None, None)
    return (payload, meta.get("age_seconds"), meta.get("seq"))


# ── Bank ──────────────────────────────────────────────────────────────

class ShmReaderBank:
    """Aggregate owner of per-registry readers."""

    __slots__ = (
        "titan_id", "shm_root",
        "_trinity", "_neuromod", "_epoch", "_inner_spirit", "_pi_heartbeat",
        "_sphere_clocks", "_chi", "_titanvm", "_identity",
        "_topology_30d", "_hormonal",
        "_inner_body", "_inner_mind",
        "_outer_body", "_outer_mind", "_outer_spirit",
        "_spirit_supplemental", "_resonance_state", "_unified_spirit_metadata",
        "_resonance_metadata", "_filter_down_state",
        "_ns_program_urgencies_input",
        "_trajectory_state", "_cgn_beta_state",
        "_memory_state", "_social_graph_state", "_dream_state",
        "_metabolism_state", "_life_force_state", "_meditation_state",
        "_studio_state", "_expression_state", "_inner_perception_state",
        "_interface_advisor_state",
        "_assessment_state", "_agency_state", "_social_perception_state",
        "_timechain_state", "_reflex_state",
        "_output_verifier_state",
        "_body_state", "_mind_state", "_language_state",
        "_events_teacher_state",
        "_soul_state", "_cgn_engine_state",
        "_reasoning_state", "_meta_reasoning_state", "_meta_teacher_state",
        "_self_reflection_state", "_coding_explorer_state",
        "_experience_stats",
        "_guardian_state", "_llm_state", "_media_state", "_msl_state",
        "_consciousness_age",
        "_consciousness_state",
        "_network_state",
        "_inner_self_insight",
        "_prev_layer_magnitudes",
    )

    def __init__(self, titan_id: str | None = None) -> None:
        self.titan_id = resolve_titan_id(titan_id)
        self.shm_root: Path = resolve_shm_root(self.titan_id)
        # Lazy readers — attach on first read.
        self._trinity = StateRegistryReader(TRINITY_STATE, self.shm_root)
        self._neuromod = StateRegistryReader(NEUROMOD_STATE, self.shm_root)
        self._epoch = StateRegistryReader(EPOCH_COUNTER, self.shm_root)
        self._pi_heartbeat = StateRegistryReader(
            PI_HEARTBEAT_STATE, self.shm_root)
        self._inner_spirit = StateRegistryReader(INNER_SPIRIT_45D, self.shm_root)
        self._sphere_clocks = StateRegistryReader(SPHERE_CLOCKS_STATE, self.shm_root)
        self._chi = StateRegistryReader(CHI_STATE, self.shm_root)
        self._titanvm = StateRegistryReader(TITANVM_REGISTERS, self.shm_root)
        self._ns_program_urgencies_input = StateRegistryReader(
            NS_PROGRAM_URGENCIES_INPUT, self.shm_root)
        self._trajectory_state = StateRegistryReader(
            TRAJECTORY_STATE, self.shm_root)
        self._cgn_beta_state = StateRegistryReader(
            CGN_BETA_STATE, self.shm_root)
        self._inner_self_insight = StateRegistryReader(
            INNER_SELF_INSIGHT, self.shm_root)
        self._identity = StateRegistryReader(IDENTITY, self.shm_root)
        self._prev_layer_magnitudes: dict[str, float] = {}
        # chunk 8M.4 — additional cognitive_worker readers.
        self._topology_30d = StateRegistryReader(TOPOLOGY_30D, self.shm_root)
        self._hormonal = StateRegistryReader(HORMONAL_STATE, self.shm_root)
        self._inner_body = StateRegistryReader(INNER_BODY_5D, self.shm_root)
        self._inner_mind = StateRegistryReader(INNER_MIND_15D, self.shm_root)
        self._outer_body = StateRegistryReader(OUTER_BODY_5D, self.shm_root)
        self._outer_mind = StateRegistryReader(OUTER_MIND_15D, self.shm_root)
        self._outer_spirit = StateRegistryReader(OUTER_SPIRIT_45D, self.shm_root)
        self._spirit_supplemental = StateRegistryReader(
            SPIRIT_SUPPLEMENTAL_STATE_SPEC, self.shm_root)
        self._resonance_state = StateRegistryReader(
            RESONANCE_STATE_SPEC, self.shm_root)
        self._unified_spirit_metadata = StateRegistryReader(
            UNIFIED_SPIRIT_METADATA_SPEC, self.shm_root)
        self._resonance_metadata = StateRegistryReader(
            RESONANCE_METADATA_SPEC, self.shm_root)
        self._filter_down_state = StateRegistryReader(
            FILTER_DOWN_STATE_SPEC, self.shm_root)
        self._memory_state = StateRegistryReader(
            MEMORY_STATE_SPEC, self.shm_root)
        self._social_graph_state = StateRegistryReader(
            SOCIAL_GRAPH_STATE_SPEC, self.shm_root)
        self._dream_state = StateRegistryReader(
            DREAM_STATE_SPEC, self.shm_root)
        self._metabolism_state = StateRegistryReader(
            METABOLISM_STATE_SPEC, self.shm_root)
        self._life_force_state = StateRegistryReader(
            LIFE_FORCE_STATE_SPEC, self.shm_root)
        self._meditation_state = StateRegistryReader(
            MEDITATION_STATE_SPEC, self.shm_root)
        self._studio_state = StateRegistryReader(
            STUDIO_STATE_SPEC, self.shm_root)
        self._expression_state = StateRegistryReader(
            EXPRESSION_STATE_SPEC, self.shm_root)
        self._inner_perception_state = StateRegistryReader(
            INNER_PERCEPTION_STATE_SPEC, self.shm_root)
        self._interface_advisor_state = StateRegistryReader(
            INTERFACE_ADVISOR_STATE_SPEC, self.shm_root)
        self._assessment_state = StateRegistryReader(
            ASSESSMENT_STATE_SPEC, self.shm_root)
        self._agency_state = StateRegistryReader(
            AGENCY_STATE_SPEC, self.shm_root)
        self._social_perception_state = StateRegistryReader(
            SOCIAL_PERCEPTION_STATE_SPEC, self.shm_root)
        self._timechain_state = StateRegistryReader(
            TIMECHAIN_STATE_SPEC, self.shm_root)
        self._reflex_state = StateRegistryReader(
            REFLEX_STATE_SPEC, self.shm_root)
        self._output_verifier_state = StateRegistryReader(
            OUTPUT_VERIFIER_STATE_SPEC, self.shm_root)
        self._body_state = StateRegistryReader(
            BODY_STATE_SPEC, self.shm_root)
        self._mind_state = StateRegistryReader(
            MIND_STATE_SPEC, self.shm_root)
        self._language_state = StateRegistryReader(
            LANGUAGE_STATE_SPEC, self.shm_root)
        self._events_teacher_state = StateRegistryReader(
            EVENTS_TEACHER_STATE_SPEC, self.shm_root)
        self._soul_state = StateRegistryReader(
            SOUL_STATE_SPEC, self.shm_root)
        self._cgn_engine_state = StateRegistryReader(
            CGN_ENGINE_STATE_SPEC, self.shm_root)
        self._reasoning_state = StateRegistryReader(
            REASONING_STATE_SPEC, self.shm_root)
        self._meta_reasoning_state = StateRegistryReader(
            META_REASONING_STATE_SPEC, self.shm_root)
        self._meta_teacher_state = StateRegistryReader(
            META_TEACHER_STATE_SPEC, self.shm_root)
        self._self_reflection_state = StateRegistryReader(
            SELF_REFLECTION_STATE, self.shm_root)
        self._coding_explorer_state = StateRegistryReader(
            CODING_EXPLORER_STATE, self.shm_root)
        self._experience_stats = StateRegistryReader(
            EXPERIENCE_STATS_SPEC, self.shm_root)
        self._guardian_state = StateRegistryReader(
            GUARDIAN_STATE_SPEC, self.shm_root)
        self._llm_state = StateRegistryReader(
            LLM_STATE_SPEC, self.shm_root)
        self._media_state = StateRegistryReader(
            MEDIA_STATE_SPEC, self.shm_root)
        self._msl_state = StateRegistryReader(
            MSL_STATE_SPEC, self.shm_root)
        self._network_state = StateRegistryReader(
            NETWORK_STATE_SPEC, self.shm_root)
        self._consciousness_age = StateRegistryReader(
            CONSCIOUSNESS_AGE_SPEC, self.shm_root)
        self._consciousness_state = StateRegistryReader(
            CONSCIOUSNESS_STATE_SPEC, self.shm_root)
        logger.info(
            "[ShmReaderBank] initialized for titan_id=%s root=%s",
            self.titan_id, self.shm_root,
        )

    # -- Trinity (162D) ------------------------------------------------

    def read_trinity(self) -> dict[str, Any] | None:
        """Return Trinity state with subgroups + metadata, or None."""
        payload, age, seq = _payload_with_meta(self._trinity, "trinity_state")
        if payload is None:
            return None
        return {
            "full_130dt": payload[TRINITY_GROUPS["full_130dt"]].tolist(),
            "full_30d_topology": payload[TRINITY_GROUPS["full_30d_topology"]].tolist(),
            "journey": {
                "curvature": float(payload[160]),
                "density": float(payload[161]),
            },
            "age_seconds": age,
            "seq": seq,
        }

    # -- Neuromodulators (6) -------------------------------------------

    def read_neuromod(self) -> dict[str, Any] | None:
        """Return neuromodulator levels by name + metadata, or None."""
        payload, age, seq = _payload_with_meta(self._neuromod, "neuromod_state")
        if payload is None:
            return None
        return {
            "modulators": {
                name: {"level": float(payload[i][0])}
                for i, name in enumerate(NEUROMOD_NAMES)
            },
            "age_seconds": age,
            "seq": seq,
        }

    # -- Epoch counter -------------------------------------------------

    def read_pi_heartbeat(self) -> dict[str, Any] | None:
        """π-heartbeat state — Rust L0 owned by titan-kernel-rs. Returns {phase, pulse_count, age_seconds, seq} or None
        on SHM unavailability.
        """
        payload, age, seq = _payload_with_meta(self._pi_heartbeat, "pi_heartbeat")
        if payload is None:
            return None
        record = payload[0]
        return {
            "phase": float(record["phase"]),
            "pulse_count": int(record["pulse_count"]),
            "age_seconds": age,
            "seq": seq,
        }

    def read_epoch(self) -> dict[str, Any] | None:
        """Return current consciousness epoch counter + metadata, or None."""
        payload, age, seq = _payload_with_meta(self._epoch, "epoch_counter")
        if payload is None:
            return None
        return {
            "epoch": int(payload[0]),
            "age_seconds": age,
            "seq": seq,
        }

    # -- Inner Spirit 45D ---------------------------------------------

    def read_inner_spirit_45d(self) -> dict[str, Any] | None:
        """Return SAT/CHIT/ANANDA groups + metadata, or None."""
        payload, age, seq = _payload_with_meta(
            self._inner_spirit, "inner_spirit_45d")
        if payload is None:
            return None
        flat = payload.tolist() if hasattr(payload, "tolist") else list(payload)
        return {
            "values": [float(x) for x in flat],
            "SAT": payload[INNER_SPIRIT_GROUPS["SAT"]].tolist(),
            "CHIT": payload[INNER_SPIRIT_GROUPS["CHIT"]].tolist(),
            "ANANDA": payload[INNER_SPIRIT_GROUPS["ANANDA"]].tolist(),
            "age_seconds": age,
            "seq": seq,
        }

    # -- Sphere clocks (S4) -------------------------------------------

    def read_sphere_clocks(self) -> dict[str, Any] | None:
        """Return per-clock state by name + metadata, or None."""
        payload, age, seq = _payload_with_meta(
            self._sphere_clocks, "sphere_clocks")
        if payload is None:
            return None
        clocks = {}
        for i, name in enumerate(SPHERE_CLOCK_NAMES):
            row = payload[i]
            clocks[name] = {
                field: float(row[j])
                for j, field in enumerate(SPHERE_CLOCK_FIELDS)
            }
        return {
            "clocks": clocks,
            "age_seconds": age,
            "seq": seq,
        }

    # -- Chi state (S4) ------------------------------------------------

    def read_chi(self) -> dict[str, Any] | None:
        """Return chi circulation fields by name + metadata, or None."""
        payload, age, seq = _payload_with_meta(self._chi, "chi_state")
        if payload is None:
            return None
        return {
            **{name: float(payload[i]) for i, name in enumerate(CHI_FIELD_NAMES)},
            "age_seconds": age,
            "seq": seq,
        }

    # -- TitanVM registers (S4) ---------------------------------------

    def read_titanvm_registers(self) -> dict[str, Any] | None:
        """Return per-NS-program register state + metadata, or None."""
        payload, age, seq = _payload_with_meta(self._titanvm, "titanvm_registers")
        if payload is None:
            return None
        programs = {}
        for i, name in enumerate(NS_PROGRAM_NAMES):
            row = payload[i]
            programs[name] = {
                field: float(row[j])
                for j, field in enumerate(NS_PROGRAM_FIELDS)
            }
        return {
            "programs": programs,
            "age_seconds": age,
            "seq": seq,
        }

    def read_trajectory_state(self) -> dict[str, Any] | None:
        """Return [curvature, density] + metadata, or None."""
        payload, age, seq = _payload_with_meta(
            self._trajectory_state, "trajectory_state")
        if payload is None:
            return None
        return {
            "trajectory_2d": [float(payload[0]), float(payload[1])],
            "age_seconds": age,
            "seq": seq,
        }

    def read_cgn_beta_state(self) -> dict[str, Any] | None:
        """Return per-consumer reward_ema dict + metadata, or None."""
        payload, age, seq = _payload_with_meta(
            self._cgn_beta_state, "cgn_beta_state")
        if payload is None:
            return None
        # Lazy import to avoid circular deps at module level.
        from titan_hcl.logic.emot_bundle_protocol import CGN_CONSUMERS
        return {
            "values_by_consumer": {
                name: float(payload[i])
                for i, name in enumerate(CGN_CONSUMERS)
            },
            "age_seconds": age,
            "seq": seq,
        }

    def read_ns_program_urgencies_input(self) -> dict[str, Any] | None:
        """Return canonical per-NS-program urgency snapshot or None."""
        payload, age, seq = _payload_with_meta(
            self._ns_program_urgencies_input, "ns_program_urgencies_input")
        if payload is None:
            return None
        return {
            "urgencies_by_program": {
                name: float(payload[i])
                for i, name in enumerate(NS_PROGRAM_NAMES)
            },
            "age_seconds": age,
            "seq": seq,
        }

    # -- Identity (S4) -------------------------------------------------

    def read_identity(self) -> dict[str, Any] | None:
        """Return titan_id + maker_pubkey + kernel_instance_nonce, or None."""
        payload, age, seq = _payload_with_meta(self._identity, "identity")
        if payload is None:
            return None
        titan_id_bytes = bytes(payload[0:32]).rstrip(b"\x00")
        maker_pubkey_bytes = bytes(payload[32:64])
        nonce_bytes = bytes(payload[64:96])
        return {
            "titan_id": titan_id_bytes.decode("utf-8", errors="replace"),
            "maker_pubkey": maker_pubkey_bytes.hex() if any(maker_pubkey_bytes) else "",
            "kernel_instance_nonce": nonce_bytes.hex(),
            "age_seconds": age,
            "seq": seq,
        }

    # -- Topology 30D (chunk 8M.4) ------------------------------------

    def read_topology_30d(self) -> dict[str, Any] | None:
        """Return 30D space-topology vector + structured 6-LAYER view + meta."""
        payload, age, seq = _payload_with_meta(self._topology_30d, "topology_30d")
        if payload is None:
            return None
        flat = payload.tolist()
        # Derive per-LAYER observables from the 6 daemon tensor slots.
        # Each reader returns {"values": [floats]} or None.
        layer_specs = (
            ("inner_body", self.read_inner_body_5d),
            ("inner_mind", self.read_inner_mind_15d),
            ("inner_spirit", self.read_inner_spirit_45d),
            ("outer_body", self.read_outer_body_5d),
            ("outer_mind", self.read_outer_mind_15d),
            ("outer_spirit", self.read_outer_spirit_45d),
        )
        parts: dict[str, dict[str, float]] = {}
        for name, reader in layer_specs:
            tensor: list[float] = []
            try:
                src = reader() or {}
                src_vals = src.get("values")
                if isinstance(src_vals, list):
                    tensor = [float(v) for v in src_vals]
            except Exception:
                tensor = []
            obs = _derive_layer_observable(tensor)
            # Stateful velocity + direction (mirror Rust
            # TopologyEngine::prev_magnitudes per-tick tracking).
            n = len(tensor)
            if n > 0:
                mag_sq = sum(v * v for v in tensor)
                cur_mag = (mag_sq ** 0.5 / (n ** 0.5)) if n > 0 else 0.0
                cur_mag = max(0.0, min(1.0, cur_mag))
                prev = self._prev_layer_magnitudes.get(name)
                if prev is not None:
                    dm = cur_mag - prev
                    obs["velocity"] = round(min(1.0, abs(dm)), 6)
                    obs["direction"] = 1.0 if dm > 0 else (-1.0 if dm < 0 else 0.0)
                # Update cache for next tick.
                self._prev_layer_magnitudes[name] = cur_mag
            parts[name] = obs
        return {
            "values": flat,
            "parts": parts,
            "age_seconds": age,
            "seq": seq,
        }

    # -- Hormonal (11×4) (chunk 8M.4) ----------------------------------

    def read_hormonal(self) -> dict[str, Any] | None:
        """Return per-hormone 4-field state by name + metadata, or None."""
        payload, age, seq = _payload_with_meta(self._hormonal, "hormonal_state")
        if payload is None:
            return None
        hormones = {}
        for i, name in enumerate(HORMONE_NAMES):
            row = payload[i]
            hormones[name] = {
                field: float(row[j])
                for j, field in enumerate(HORMONE_FIELDS)
            }
        return {
            "hormones": hormones,
            "age_seconds": age,
            "seq": seq,
        }

    # -- Inner / Outer trinity tensors (5/15/45) (chunk 8M.4) ---------

    def read_inner_body_5d(self) -> dict[str, Any] | None:
        """5D inner-body tensor — written by titan-inner-body-rs."""
        payload, age, seq = _payload_with_meta(self._inner_body, "inner_body_5d")
        if payload is None:
            return None
        return {"values": payload.tolist(), "age_seconds": age, "seq": seq}

    def read_inner_mind_15d(self) -> dict[str, Any] | None:
        """15D inner-mind tensor — written by titan-inner-mind-rs."""
        payload, age, seq = _payload_with_meta(self._inner_mind, "inner_mind_15d")
        if payload is None:
            return None
        return {"values": payload.tolist(), "age_seconds": age, "seq": seq}

    def read_outer_body_5d(self) -> dict[str, Any] | None:
        """5D outer-body tensor — written by titan-outer-body-rs."""
        payload, age, seq = _payload_with_meta(self._outer_body, "outer_body_5d")
        if payload is None:
            return None
        return {"values": payload.tolist(), "age_seconds": age, "seq": seq}

    def read_outer_mind_15d(self) -> dict[str, Any] | None:
        """15D outer-mind tensor — written by titan-outer-mind-rs."""
        payload, age, seq = _payload_with_meta(self._outer_mind, "outer_mind_15d")
        if payload is None:
            return None
        return {"values": payload.tolist(), "age_seconds": age, "seq": seq}

    def read_outer_spirit_45d(self) -> dict[str, Any] | None:
        """45D outer-spirit tensor — written by titan-outer-spirit-rs."""
        payload, age, seq = _payload_with_meta(
            self._outer_spirit, "outer_spirit_45d")
        if payload is None:
            return None
        return {"values": payload.tolist(), "age_seconds": age, "seq": seq}


    def _read_msgpack_variable(
        self,
        reader: StateRegistryReader,
        slot_name: str,
    ) -> dict[str, Any] | None:
        """Read variable-size SHM slot, msgpack-decode, return dict."""
        try:
            raw = reader.read_variable()
        except Exception as e:
            logger.warning(
                "[ShmReaderBank] %s read_variable raised: %s",
                slot_name, e, exc_info=True)
            return None
        if raw is None:
            return None
        try:
            import msgpack
            decoded = msgpack.unpackb(raw, raw=False, strict_map_key=False)
        except Exception as e:
            logger.warning(
                "[ShmReaderBank] %s msgpack decode failed: %s",
                slot_name, e)
            return None
        if not isinstance(decoded, dict):
            logger.warning(
                "[ShmReaderBank] %s decoded to non-dict: %s",
                slot_name, type(decoded).__name__)
            return None
        return decoded

    def read_spirit_supplemental(self) -> dict[str, Any] | None:
        """Return full spirit_supplemental_state dict (4 sections: filter_down_status / meditation_health / coordinator /
        nervous_system + ts), or None if SHM unavailable.
        """
        return self._read_msgpack_variable(
            self._spirit_supplemental, "spirit_supplemental_state")

    def read_resonance_state(self) -> dict[str, Any] | None:
        """Return ResonanceDetector.get_stats() output from the LEGACY Python-wrapper slot ``resonance_state.bin``, or
        None if SHM unavailable. Producer: SpiritStatePublisher (retired). Prefer read_resonance_metadata (Rust-owned
        canonical slot) for new callers
        """
        return self._read_msgpack_variable(
            self._resonance_state, "resonance_state")

    def read_unified_spirit_metadata(self) -> dict[str, Any] | None:
        """Return UnifiedSpirit::get_stats() output (epoch_count, velocity, is_stale, tensor_magnitude, latest_epoch
        dict, etc.), or None if SHM unavailable.
        """
        return self._read_msgpack_variable(
            self._unified_spirit_metadata, "unified_spirit_metadata")

    def read_resonance_metadata(self) -> dict[str, Any] | None:
        """Return ResonanceDetector::get_stats() output (pairs, resonant_count, all_resonant, great_pulse_count,
        last_great_pulse_ts, config) from the Rust-owned canonical slot ``resonance_metadata.bin``, or None if SHM
        unavailable. Replaces the legacy Python-wrapper resonance_state.bin slot under l0_rust_enabled=true ( deletes
        the wrapper). Schema-parity preserved with the retired Python publisher (r4/r6 precision rounded so msgpack is
        byte-identical pre/post-flip).
        """
        return self._read_msgpack_variable(
            self._resonance_metadata, "resonance_metadata")

    def read_filter_down_state(self) -> dict[str, Any] | None:
        """Return FilterDownV5Engine::get_stats() output (version, input_dim, output_dim, buffer_size, total_train_steps,
        last_loss, publish_enabled, spirit_filter_strength, cold_start_floor, multipliers_mean, multipliers) from the
        Rust-owned canonical slot ``filter_down_state.bin``, or None if SHM unavailable.
        """
        return self._read_msgpack_variable(
            self._filter_down_state, "filter_down_state")


    def compose_trinity(self) -> dict[str, Any]:
        """Compose the Trinity snapshot dict from Rust L0+L1 canonical SHM slots. Output shape matches
        SpiritProxy.get_trinity() so callers can swap in place. Returns a populated dict even on cold-boot (missing
        slots → empty/default fields).
        """
        body_pl = self.read_inner_body_5d() or {}
        mind_pl = self.read_inner_mind_15d() or {}
        unified_spirit_pl = self.read_unified_spirit_metadata() or {}
        body_values = [float(v) for v in (body_pl.get("values") or [0.5] * 5)][:5]
        mind_values = [float(v) for v in (mind_pl.get("values") or [0.5] * 15)][:5]
        full_130dt = unified_spirit_pl.get("full_130dt") or []
        if isinstance(full_130dt, list) and len(full_130dt) >= 5:
            spirit_tensor = [float(v) for v in full_130dt[:5]]
        else:
            spirit_tensor = [0.5] * 5

        response: dict[str, Any] = {
            "spirit_tensor": spirit_tensor,
            "body_values": body_values,
            "mind_values": mind_values,
            "body_center_dist": 0.0,
            "mind_center_dist": 0.0,
        }

        latest_epoch = unified_spirit_pl.get("latest_epoch")
        if isinstance(latest_epoch, dict) and latest_epoch:
            response["consciousness"] = latest_epoch

        try:
            from titan_hcl.logic.middle_path import middle_path_loss
            response["middle_path_loss"] = round(
                middle_path_loss(body_values, mind_values, spirit_tensor), 4)
        except Exception as e:
            logger.warning(
                "[ShmReaderBank] middle_path_loss compute failed: %s",
                e, exc_info=True)

        hormonal_pl = self.read_hormonal()
        if hormonal_pl is not None:
            hormones = hormonal_pl.get("hormones") or {}
            response["hormone_levels"] = {
                name: float(payload.get("level", 0.0))
                for name, payload in hormones.items()
            }

        sphere_pl = self.read_sphere_clocks()
        if sphere_pl is not None:
            clocks = sphere_pl.get("clocks")
            if isinstance(clocks, dict) and clocks:
                response["sphere_clock"] = clocks
            else:
                response["sphere_clock"] = {
                    k: v for k, v in sphere_pl.items()
                    if k not in ("age_seconds", "seq", "clocks")
                }

        resonance_pl = self.read_resonance_metadata()
        if resonance_pl is not None:
            response["resonance"] = {
                k: v for k, v in resonance_pl.items()
                if k not in ("ts", "schema_version")
            }

        unified_strip = {
            k: v for k, v in unified_spirit_pl.items()
            if k not in ("ts", "schema_version")
        }
        if unified_strip:
            response["unified_spirit"] = unified_strip

        filter_down_pl = self.read_filter_down_state()
        if filter_down_pl is not None:
            response["filter_down"] = {
                k: v for k, v in filter_down_pl.items()
                if k not in ("ts", "schema_version")
            }

        return response

    def compose_v4_state(self) -> dict[str, Any]:
        """Compose the V4 Time-Awareness state dict from Rust L0+L1 canonical SHM slots. Output shape matches
        SpiritProxy.get_v4_state().
        """
        trinity = self.compose_trinity()
        return {
            "sphere_clock": trinity.get("sphere_clock", {}),
            "resonance": trinity.get("resonance", {}),
            "unified_spirit": trinity.get("unified_spirit", {}),
            "filter_down": trinity.get("filter_down", {}),
            "consciousness": trinity.get("consciousness", {}),
            "middle_path_loss": trinity.get("middle_path_loss"),
        }


    def read_memory_state(self) -> dict[str, Any] | None:
        """MemoryStatePublisher payload — persistent_count, mempool_size, learning_velocity, directive_alignment,
        effective_nodes_24h, high_quality_count, kg_node_count, kg_edge_count, topology_clusters_summary, ts.
        Producer: memory_worker.
        """
        return self._read_msgpack_variable(
            self._memory_state, "memory_state")

    def read_social_graph_state(self) -> dict[str, Any] | None:
        """SocialGraphStatePublisher payload — users, edges, donations, total_donated_sol, inspirations,
        engagement_ledger_today, schema_version, ts. Producer: social_graph_worker.
        """
        return self._read_msgpack_variable(
            self._social_graph_state, "social_graph_state")

    def read_dream_state(self) -> dict[str, Any] | None:
        """DreamStatePublisher payload — is_dreaming, state, recovery_pct, remaining_epochs, wake_transition, just_woke,
        wake_ts, dream_started_ts, last_transition_ts, ts. Producer: dream_state_worker.
        """
        return self._read_msgpack_variable(
            self._dream_state, "dream_state")

    def read_metabolism_state(self) -> dict[str, Any] | None:
        """MetabolismStatePublisher payload — tier, balance_pct, gates_enforced, last_gate_decision_reason, tier_info,
        last_tier_change_ts, social_gravity_score, ts. Producer: metabolism_worker.
        """
        return self._read_msgpack_variable(
            self._metabolism_state, "metabolism_state")

    def read_life_force_state(self) -> dict[str, Any] | None:
        """LifeForceStatePublisher payload — total, spirit/mind/body sub-states, circulation, weights, state,
        developmental_phase, contemplation, metabolic_drain, is_dreaming, ts. Producer: life_force_worker.
        """
        return self._read_msgpack_variable(
            self._life_force_state, "life_force_state")

    def read_meditation_state(self) -> dict[str, Any] | None:
        """MeditationStatePublisher payload — tracker, watchdog, last_alert, last_completion, schema_version, ts.
        Producer: meditation_worker.
        """
        return self._read_msgpack_variable(
            self._meditation_state, "meditation_state")

    def read_studio_state(self) -> dict[str, Any] | None:
        """StudioStatePublisher payload — meditation/epoch/eureka counts, last_render_ts, last_render_type, output_root,
        resolution, nft_composite_enabled, ts. Producer: studio_worker.
        """
        return self._read_msgpack_variable(
            self._studio_state, "studio_state")

    def read_expression_state(self) -> dict[str, Any] | None:
        """ExpressionStatePublisher payload — 6 composites (SPEAK/ART/ MUSIC/SOCIAL/KIN_SENSE/LONGING) + ledger + ts.
        Producer: expression_worker.
        """
        return self._read_msgpack_variable(
            self._expression_state, "expression_state")

    def read_inner_perception_state(self) -> dict[str, Any] | None:
        """InnerPerceptionStatePublisher payload — audio_state, visual_state, ambient_change, last_create_ts, ts.
        Producer: main plugin (parent- resident hardware sampler).
        """
        return self._read_msgpack_variable(
            self._inner_perception_state, "inner_perception_state")

    def read_interface_advisor_state(self) -> dict[str, Any] | None:
        """InterfaceAdvisorStatePublisher payload — rates, limits, window_s, rate_limit_count, schema_version, ts.
        Producer: interface_advisor_worker.
        """
        return self._read_msgpack_variable(
            self._interface_advisor_state, "interface_advisor_state")


    def read_assessment_state(self) -> dict[str, Any] | None:
        """AssessmentStatePublisher payload — average_score, total, recent, trend, score_variance, research_avg_score,
        ts. Producer: agency_worker (assessment co-located).
        """
        return self._read_msgpack_variable(
            self._assessment_state, "assessment_state")

    def read_agency_state(self) -> dict[str, Any] | None:
        """AgencyStatePublisher payload — total_actions, actions_this_hour, success_rate, llm_calls_this_hour,
        helper_statuses, last_action_ts, posture_history_digest, ts. Producer: agency_worker.
        """
        return self._read_msgpack_variable(
            self._agency_state, "agency_state")

    def read_social_perception_state(self) -> dict[str, Any] | None:
        """SocialPerceptionStatePublisher payload — sentiment_ema, interaction_rate, social_activity,
        last_interaction_ts, ts. Producer: spirit_worker (SpiritStatePublisher extension).
        """
        return self._read_msgpack_variable(
            self._social_perception_state, "social_perception_state")


    def read_timechain_state(self) -> dict[str, Any] | None:
        """TimechainStatePublisher payload — tx_latency_norm, block_delta_norm, recent_anchor_age_s, fork_summary,
        integrity_status, total_blocks, chi_spent_total, ts. Producer: timechain_worker.
        """
        return self._read_msgpack_variable(
            self._timechain_state, "timechain_state")

    def read_reflex_state(self) -> dict[str, Any] | None:
        """ReflexStatePublisher payload — per-reflex stats + ts. Producer: reflex_worker."""
        return self._read_msgpack_variable(
            self._reflex_state, "reflex_state")

    def read_output_verifier_state(self) -> dict[str, Any] | None:
        """OutputVerifierStatePublisher payload — verified_count, rejected_count, output_integrity
        (verified/(verified+rejected) — a verifier-owned metric, NOT the sovereignty score S), threats_24h,
        recent_rejections_digest, ts. Producer: output_verifier_worker.
        """
        return self._read_msgpack_variable(
            self._output_verifier_state, "output_verifier_state")


    def read_body_state(self) -> dict[str, Any] | None:
        """BodyStatePublisher payload — interoception, proprioception, somatosensation, entropy, thermal, sol_balance,
        sol_norm, block_delta_norm, anchor_fresh, body_health, body_details, ts. Producer: body_worker.
        """
        return self._read_msgpack_variable(
            self._body_state, "body_state")

    def read_mind_state(self) -> dict[str, Any] | None:
        """MindStatePublisher payload — mood_label, mood_valence, mood_intensity, current_reward, info_gain_ema,
        mood_history_digest, ts. Producer: mind_worker.
        """
        return self._read_msgpack_variable(
            self._mind_state, "mind_state")

    def read_language_state(self) -> dict[str, Any] | None:
        """LanguageStatePublisher payload — vocab_total, vocab_producible, vocab_contextual, avg_confidence,
        max_confidence, recent_words, teacher_sessions_last_hour, composition_level, teacher_compositions_since,
        teacher_last_fire_time, ts. Producer: language_worker.
        """
        return self._read_msgpack_variable(
            self._language_state, "language_state")

    def read_events_teacher_state(self) -> dict[str, Any] | None:
        """EventsTeacherStatePublisher payload — fingerprints_count, last_run_time, window_count, perception_buffer_size,
        follower_rotation_idx, mode_stats, felt_experiences, followers_tracked, windows_completed, ts. Producer:
        language_worker (events_teacher co-located).
        """
        return self._read_msgpack_variable(
            self._events_teacher_state, "events_teacher_state")


    def read_soul_state(self) -> dict[str, Any] | None:
        """SoulStatePublisher payload — maker_pubkey, nft_address, current_gen, active_directives, directives_count,
        last_directive_ts, soul_initialized, schema_version, ts. Producer: sovereignty_worker.
        """
        return self._read_msgpack_variable(self._soul_state, "soul_state")

    def read_cgn_engine_state(self) -> dict[str, Any] | None:
        """CGNEngineStatePublisher payload — engine-level CGN stats (sibling to cgn_live_weights.bin tensor +
        cgn_beta_state.bin per-consumer EMA). Producer: cgn_worker.
        """
        return self._read_msgpack_variable(
            self._cgn_engine_state, "cgn_engine_state")

    def read_reasoning_state(self) -> dict[str, Any] | None:
        """ReasoningStatePublisher payload — ReasoningEngine.get_stats() output. Producer: cognitive_worker."""
        return self._read_msgpack_variable(
            self._reasoning_state, "reasoning_state")

    def read_meta_reasoning_state(self) -> dict[str, Any] | None:
        """MetaReasoningStatePublisher payload — MetaReasoningEngine.get_audit() output. Producer: cognitive_worker."""
        return self._read_msgpack_variable(
            self._meta_reasoning_state, "meta_reasoning_state")

    def read_consciousness_age(self) -> dict[str, Any] | None:
        """ConsciousnessAgePublisher payload — lifetime consciousness epoch count (Titan's "main age" — fast self-
        observation tick counter from consciousness.db). Producer: cognitive_worker (Consciousness lives there).
        Schema: {age_epochs, schema_version, ts}.
        """
        return self._read_msgpack_variable(
            self._consciousness_age, "consciousness_age")

    def read_consciousness_state(self) -> dict[str, Any] | None:
        """Consciousness-loop latest-epoch state — consciousness_state.bin slot. Producer: cognitive_worker ( single-
        writer at cognitive_worker.py:3002). Schema: ``{epoch_count, epoch_id, density, curvature, dream_quality,
        fatigue, trajectory, trajectory_magnitude, ts}``.
        """
        return self._read_msgpack_variable(
            self._consciousness_state, "consciousness_state")

    def read_meta_teacher_state(self) -> dict[str, Any] | None:
        """MetaTeacherStatePublisher payload — MetaTeacherEngine.get_stats() output. Producer: cognitive_worker."""
        return self._read_msgpack_variable(
            self._meta_teacher_state, "meta_teacher_state")

    def read_self_reflection_state(self) -> dict[str, Any] | None:
        """SelfReasoningEngine.get_stats() snapshot — {titan_id, stats, last_dream_state, ts}. Producer:
        self_reflection_worker.
        """
        return self._read_msgpack_variable(
            self._self_reflection_state, "self_reflection_state")

    def read_coding_explorer_state(self) -> dict[str, Any] | None:
        """CodingExplorer.get_stats() snapshot — {titan_id, stats, sandbox_disabled, sandbox_last_status, ts}. Producer:
        self_reflection_worker. Backs /v6/cognition/coding-explorer.
        """
        return self._read_msgpack_variable(
            self._coding_explorer_state, "coding_explorer_state")

    def read_experience_stats(self) -> dict[str, Any] | None:
        """ExperienceStatsPublisher payload — total_records, undistilled, total_wisdom, by_domain{domain→{count,
        avg_score, success_rate}}, schema_version, ts. Producer: cognitive_worker (ExperienceOrchestrator). chunk 15.1
        — replaces frozen ExperienceMemory.get_stats.
        """
        return self._read_msgpack_variable(
            self._experience_stats, "experience_stats")

    def read_guardian_state(self) -> dict[str, Any] | None:
        """GuardianStatePublisher payload — per-module status (state, pid, rss_mb, uptime, layer, etc.). Producer:
        guardian (Python L1).
        """
        return self._read_msgpack_variable(
            self._guardian_state, "guardian_state")

    def read_llm_state(self) -> dict[str, Any] | None:
        """LLMStatePublisher payload — provider, model, completion counters, latency, token counts. Producer: llm_worker."""
        return self._read_msgpack_variable(self._llm_state, "llm_state")

    def read_media_state(self) -> dict[str, Any] | None:
        """MediaStatePublisher payload — render counts + last render type/ts. Producer: studio_worker."""
        return self._read_msgpack_variable(self._media_state, "media_state")

    def read_msl_state(self) -> dict[str, Any] | None:
        """MSLStatePublisher payload — Multisensory Synthesis Layer engine stats. Producer: cognitive_worker."""
        return self._read_msgpack_variable(self._msl_state, "msl_state")

    def read_network_state(self) -> dict[str, Any] | None:
        """NetworkStatePublisher payload — Solana balance + pubkey + RPC endpoint + cached account data. Producer:
        titan_HCL kernel monitor_tick loop.
        """
        return self._read_msgpack_variable(
            self._network_state, "network_state")

    def read_inner_self_insight(self) -> dict[str, Any] | None:
        """Return latest SelfReasoningEngine.introspect() output + metadata, or None if SHM unavailable (cold-start grace
        period).
        """
        return self._read_msgpack_variable(
            self._inner_self_insight, "inner_self_insight")

    # -- Diagnostic ----------------------------------------------------

    def availability_report(self) -> dict[str, bool]:
        """Per-registry attached/readable status — used by /v4/api-status."""
        report = {}
        for name, reader in [
            ("trinity", self._trinity),
            ("neuromod", self._neuromod),
            ("epoch", self._epoch),
            ("inner_spirit_45d", self._inner_spirit),
            ("sphere_clocks", self._sphere_clocks),
            ("chi", self._chi),
            ("titanvm_registers", self._titanvm),
            ("identity", self._identity),
            # chunk 8M.4 additions
            ("topology_30d", self._topology_30d),
            ("hormonal", self._hormonal),
            ("inner_body_5d", self._inner_body),
            ("inner_mind_15d", self._inner_mind),
            ("outer_body_5d", self._outer_body),
            ("outer_mind_15d", self._outer_mind),
            ("outer_spirit_45d", self._outer_spirit),
            ("spirit_supplemental", self._spirit_supplemental),
            ("resonance_state", self._resonance_state),
            ("unified_spirit_metadata", self._unified_spirit_metadata),
            ("resonance_metadata", self._resonance_metadata),
            ("filter_down_state", self._filter_down_state),
            ("ns_program_urgencies_input", self._ns_program_urgencies_input),
            ("trajectory_state", self._trajectory_state),
            ("cgn_beta_state", self._cgn_beta_state),
            ("memory_state", self._memory_state),
            ("social_graph_state", self._social_graph_state),
            ("dream_state", self._dream_state),
            ("metabolism_state", self._metabolism_state),
            ("life_force_state", self._life_force_state),
            ("meditation_state", self._meditation_state),
            ("studio_state", self._studio_state),
            ("expression_state", self._expression_state),
            ("interface_advisor_state", self._interface_advisor_state),
            ("assessment_state", self._assessment_state),
            ("agency_state", self._agency_state),
            ("social_perception_state", self._social_perception_state),
            ("timechain_state", self._timechain_state),
            ("reflex_state", self._reflex_state),
            ("output_verifier_state", self._output_verifier_state),
            ("body_state", self._body_state),
            ("mind_state", self._mind_state),
            ("language_state", self._language_state),
            ("events_teacher_state", self._events_teacher_state),
            ("soul_state", self._soul_state),
            ("cgn_engine_state", self._cgn_engine_state),
            ("reasoning_state", self._reasoning_state),
            ("meta_reasoning_state", self._meta_reasoning_state),
            ("meta_teacher_state", self._meta_teacher_state),
            ("guardian_state", self._guardian_state),
            ("llm_state", self._llm_state),
            ("media_state", self._media_state),
            ("msl_state", self._msl_state),
            ("network_state", self._network_state),
            ("inner_self_insight", self._inner_self_insight),
        ]:
            meta = reader.read_meta()
            report[name] = meta is not None
        return report
