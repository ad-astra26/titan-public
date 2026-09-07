"""meditation_state_specs — shared RegistrySpec for meditation_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    MEDITATION_STATE_MAX_BYTES,
    MEDITATION_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


MEDITATION_STATE_SLOT = "meditation_state"

MEDITATION_STATE_SPEC = RegistrySpec(
    name=MEDITATION_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(MEDITATION_STATE_MAX_BYTES,),
    schema_version=MEDITATION_STATE_SCHEMA_VERSION,
    variable_size=True,
)
