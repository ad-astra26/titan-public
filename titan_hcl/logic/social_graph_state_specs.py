"""social_graph_state_specs — shared RegistrySpec for social_graph_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    SOCIAL_GRAPH_STATE_MAX_BYTES,
    SOCIAL_GRAPH_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


SOCIAL_GRAPH_STATE_SLOT = "social_graph_state"

SOCIAL_GRAPH_STATE_SPEC = RegistrySpec(
    name=SOCIAL_GRAPH_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(SOCIAL_GRAPH_STATE_MAX_BYTES,),
    schema_version=SOCIAL_GRAPH_STATE_SCHEMA_VERSION,
    variable_size=True,
)
