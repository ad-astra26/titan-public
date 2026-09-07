"""metabolism_state_specs — shared RegistrySpec for metabolism_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    METABOLISM_STATE_MAX_BYTES,
    METABOLISM_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


METABOLISM_STATE_SLOT = "metabolism_state"

METABOLISM_STATE_SPEC = RegistrySpec(
    name=METABOLISM_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(METABOLISM_STATE_MAX_BYTES,),
    schema_version=METABOLISM_STATE_SCHEMA_VERSION,
    variable_size=True,
)
