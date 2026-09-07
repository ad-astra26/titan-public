"""soul_state_specs — shared RegistrySpec for soul_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    SOUL_STATE_MAX_BYTES,
    SOUL_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


SOUL_STATE_SLOT = "soul_state"

SOUL_STATE_SPEC = RegistrySpec(
    name=SOUL_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(SOUL_STATE_MAX_BYTES,),
    schema_version=SOUL_STATE_SCHEMA_VERSION,
    variable_size=True,
)
