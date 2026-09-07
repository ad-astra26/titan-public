"""meta_reasoning_state_specs — shared RegistrySpec for meta_reasoning_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    META_REASONING_STATE_MAX_BYTES,
    META_REASONING_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


META_REASONING_STATE_SLOT = "meta_reasoning_state"

META_REASONING_STATE_SPEC = RegistrySpec(
    name=META_REASONING_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(META_REASONING_STATE_MAX_BYTES,),
    schema_version=META_REASONING_STATE_SCHEMA_VERSION,
    variable_size=True,
)
