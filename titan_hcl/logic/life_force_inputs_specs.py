"""life_force_inputs_specs — shared RegistrySpec for life_force_inputs.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    LIFE_FORCE_INPUTS_MAX_BYTES,
    LIFE_FORCE_INPUTS_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


LIFE_FORCE_INPUTS_SLOT = "life_force_inputs"

LIFE_FORCE_INPUTS_SPEC = RegistrySpec(
    name=LIFE_FORCE_INPUTS_SLOT,
    dtype=np.dtype("uint8"),
    shape=(LIFE_FORCE_INPUTS_MAX_BYTES,),
    schema_version=LIFE_FORCE_INPUTS_SCHEMA_VERSION,
    variable_size=True,
)
