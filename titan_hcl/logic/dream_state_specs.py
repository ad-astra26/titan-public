"""dream_state_specs — shared RegistrySpec for dream_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    DREAM_STATE_MAX_BYTES,
    DREAM_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


DREAM_STATE_SLOT = "dream_state"

DREAM_STATE_SPEC = RegistrySpec(
    name=DREAM_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(DREAM_STATE_MAX_BYTES,),
    schema_version=DREAM_STATE_SCHEMA_VERSION,
    variable_size=True,
)
