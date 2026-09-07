"""memory_state_specs — shared RegistrySpec for memory_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    MEMORY_STATE_MAX_BYTES,
    MEMORY_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


MEMORY_STATE_SLOT = "memory_state"

MEMORY_STATE_SPEC = RegistrySpec(
    name=MEMORY_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(MEMORY_STATE_MAX_BYTES,),
    schema_version=MEMORY_STATE_SCHEMA_VERSION,
    variable_size=True,
)
