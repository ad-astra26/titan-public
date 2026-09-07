"""reasoning_state_specs — shared RegistrySpec for reasoning_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    REASONING_STATE_MAX_BYTES,
    REASONING_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


REASONING_STATE_SLOT = "reasoning_state"

REASONING_STATE_SPEC = RegistrySpec(
    name=REASONING_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(REASONING_STATE_MAX_BYTES,),
    schema_version=REASONING_STATE_SCHEMA_VERSION,
    variable_size=True,
)
