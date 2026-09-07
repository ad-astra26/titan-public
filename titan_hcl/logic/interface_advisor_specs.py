"""interface_advisor_specs — shared RegistrySpec for interface_advisor_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    INTERFACE_ADVISOR_STATE_MAX_BYTES,
    INTERFACE_ADVISOR_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


INTERFACE_ADVISOR_STATE_SLOT = "interface_advisor_state"

INTERFACE_ADVISOR_STATE_SPEC = RegistrySpec(
    name=INTERFACE_ADVISOR_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(INTERFACE_ADVISOR_STATE_MAX_BYTES,),
    schema_version=INTERFACE_ADVISOR_STATE_SCHEMA_VERSION,
    variable_size=True,
)
