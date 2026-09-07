"""studio_state_specs — shared RegistrySpec for studio_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    STUDIO_STATE_MAX_BYTES,
    STUDIO_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


STUDIO_STATE_SLOT = "studio_state"

STUDIO_STATE_SPEC = RegistrySpec(
    name=STUDIO_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(STUDIO_STATE_MAX_BYTES,),
    schema_version=STUDIO_STATE_SCHEMA_VERSION,
    variable_size=True,
)
