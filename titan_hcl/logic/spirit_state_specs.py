"""spirit_state_specs — shared RegistrySpec definitions for the spirit SHM slots"""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    CONSCIOUSNESS_STATE_MAX_BYTES,
    CONSCIOUSNESS_STATE_SCHEMA_VERSION,
    FILTER_DOWN_STATE_MAX_BYTES,
    FILTER_DOWN_STATE_SCHEMA_VERSION,
    HORMONE_FIRES_MAX_BYTES,
    HORMONE_FIRES_SCHEMA_VERSION,
    IMPULSE_ENGINE_STATE_MAX_BYTES,
    IMPULSE_ENGINE_STATE_SCHEMA_VERSION,
    RESONANCE_METADATA_MAX_BYTES,
    RESONANCE_METADATA_SCHEMA_VERSION,
    RESONANCE_STATE_MAX_BYTES,
    RESONANCE_STATE_SCHEMA_VERSION,
    UNIFIED_SPIRIT_METADATA_MAX_BYTES,
    UNIFIED_SPIRIT_METADATA_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


SPIRIT_PROXY_LEGACY_HORMONE_NAMES = (
    "REFLEX", "FOCUS", "INTUITION", "IMPULSE", "METABOLISM",
    "CREATIVITY", "CURIOSITY", "EMPATHY", "REFLECTION",
    "INSPIRATION", "VIGILANCE",
)


# Slot basenames (canonical)

HORMONE_FIRES_SLOT = "hormone_fires"
IMPULSE_ENGINE_STATE_SLOT = "impulse_engine_state"
CONSCIOUSNESS_STATE_SLOT = "consciousness_state"
RESONANCE_STATE_SLOT = "resonance_state"
UNIFIED_SPIRIT_METADATA_SLOT = "unified_spirit_metadata"
RESONANCE_METADATA_SLOT = "resonance_metadata"
FILTER_DOWN_STATE_SLOT = "filter_down_state"


# RegistrySpec instances (frozen at module load)
# All slots use uint8 dtype + variable_size=True per the standard
# msgpack-payload pattern (matches sensor_cache_outer_*.bin + cgn_live_weights).

HORMONE_FIRES_SPEC = RegistrySpec(
    name=HORMONE_FIRES_SLOT,
    dtype=np.dtype("uint8"),
    shape=(HORMONE_FIRES_MAX_BYTES,),
    schema_version=HORMONE_FIRES_SCHEMA_VERSION,
    variable_size=True,
)

IMPULSE_ENGINE_STATE_SPEC = RegistrySpec(
    name=IMPULSE_ENGINE_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(IMPULSE_ENGINE_STATE_MAX_BYTES,),
    schema_version=IMPULSE_ENGINE_STATE_SCHEMA_VERSION,
    variable_size=True,
)

CONSCIOUSNESS_STATE_SPEC = RegistrySpec(
    name=CONSCIOUSNESS_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(CONSCIOUSNESS_STATE_MAX_BYTES,),
    schema_version=CONSCIOUSNESS_STATE_SCHEMA_VERSION,
    variable_size=True,
)

RESONANCE_STATE_SPEC = RegistrySpec(
    name=RESONANCE_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(RESONANCE_STATE_MAX_BYTES,),
    schema_version=RESONANCE_STATE_SCHEMA_VERSION,
    variable_size=True,
)

UNIFIED_SPIRIT_METADATA_SPEC = RegistrySpec(
    name=UNIFIED_SPIRIT_METADATA_SLOT,
    dtype=np.dtype("uint8"),
    shape=(UNIFIED_SPIRIT_METADATA_MAX_BYTES,),
    schema_version=UNIFIED_SPIRIT_METADATA_SCHEMA_VERSION,
    variable_size=True,
)

RESONANCE_METADATA_SPEC = RegistrySpec(
    name=RESONANCE_METADATA_SLOT,
    dtype=np.dtype("uint8"),
    shape=(RESONANCE_METADATA_MAX_BYTES,),
    schema_version=RESONANCE_METADATA_SCHEMA_VERSION,
    variable_size=True,
)

FILTER_DOWN_STATE_SPEC = RegistrySpec(
    name=FILTER_DOWN_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(FILTER_DOWN_STATE_MAX_BYTES,),
    schema_version=FILTER_DOWN_STATE_SCHEMA_VERSION,
    variable_size=True,
)


# Convenience aggregate (preserves insertion order for diagnostics)

ALL_SPIRIT_STATE_SPECS = (
    HORMONE_FIRES_SPEC,
    IMPULSE_ENGINE_STATE_SPEC,
    CONSCIOUSNESS_STATE_SPEC,
    RESONANCE_STATE_SPEC,
    UNIFIED_SPIRIT_METADATA_SPEC,
    RESONANCE_METADATA_SPEC,
    FILTER_DOWN_STATE_SPEC,
)
