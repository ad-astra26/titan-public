"""media_state_specs — shared RegistrySpec for media_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    MEDIA_STATE_MAX_BYTES,
    MEDIA_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


MEDIA_STATE_SLOT = "media_state"

MEDIA_STATE_SPEC = RegistrySpec(
    name=MEDIA_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(MEDIA_STATE_MAX_BYTES,),
    schema_version=MEDIA_STATE_SCHEMA_VERSION,
    variable_size=True,
)
