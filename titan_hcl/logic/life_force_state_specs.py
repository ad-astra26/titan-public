"""life_force_state_specs — shared RegistrySpec for life_force_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    LIFE_FORCE_STATE_MAX_BYTES,
    LIFE_FORCE_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


LIFE_FORCE_STATE_SLOT = "life_force_state"

LIFE_FORCE_STATE_SPEC = RegistrySpec(
    name=LIFE_FORCE_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(LIFE_FORCE_STATE_MAX_BYTES,),
    schema_version=LIFE_FORCE_STATE_SCHEMA_VERSION,
    variable_size=True,
)
