"""msl_state_specs — shared RegistrySpec for msl_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    MSL_STATE_MAX_BYTES,
    MSL_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


MSL_STATE_SLOT = "msl_state"

MSL_STATE_SPEC = RegistrySpec(
    name=MSL_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(MSL_STATE_MAX_BYTES,),
    schema_version=MSL_STATE_SCHEMA_VERSION,
    variable_size=True,
)
