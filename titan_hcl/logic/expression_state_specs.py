"""expression_state_specs — shared RegistrySpec for expression_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    EXPRESSION_STATE_MAX_BYTES,
    EXPRESSION_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


EXPRESSION_STATE_SLOT = "expression_state"

EXPRESSION_STATE_SPEC = RegistrySpec(
    name=EXPRESSION_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(EXPRESSION_STATE_MAX_BYTES,),
    schema_version=EXPRESSION_STATE_SCHEMA_VERSION,
    variable_size=True,
)
