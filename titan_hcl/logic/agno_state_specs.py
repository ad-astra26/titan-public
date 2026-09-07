"""agno_state_specs — shared RegistrySpec for agno_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    AGNO_STATE_MAX_BYTES,
    AGNO_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


AGNO_STATE_SLOT = "agno_state"

AGNO_STATE_SPEC = RegistrySpec(
    name=AGNO_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(AGNO_STATE_MAX_BYTES,),
    schema_version=AGNO_STATE_SCHEMA_VERSION,
    variable_size=True,
)
