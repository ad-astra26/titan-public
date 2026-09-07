"""cgn_engine_state_specs — shared RegistrySpec for cgn_engine_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    CGN_ENGINE_STATE_MAX_BYTES,
    CGN_ENGINE_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


CGN_ENGINE_STATE_SLOT = "cgn_engine_state"

CGN_ENGINE_STATE_SPEC = RegistrySpec(
    name=CGN_ENGINE_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(CGN_ENGINE_STATE_MAX_BYTES,),
    schema_version=CGN_ENGINE_STATE_SCHEMA_VERSION,
    variable_size=True,
)
