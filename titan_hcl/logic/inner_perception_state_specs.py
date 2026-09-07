"""inner_perception_state_specs — shared RegistrySpec for inner_perception_state.bin."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    INNER_PERCEPTION_STATE_MAX_BYTES,
    INNER_PERCEPTION_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


INNER_PERCEPTION_STATE_SLOT = "inner_perception_state"

INNER_PERCEPTION_STATE_SPEC = RegistrySpec(
    name=INNER_PERCEPTION_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(INNER_PERCEPTION_STATE_MAX_BYTES,),
    schema_version=INNER_PERCEPTION_STATE_SCHEMA_VERSION,
    variable_size=True,
)
