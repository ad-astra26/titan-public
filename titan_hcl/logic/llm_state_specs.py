"""llm_state_specs — shared RegistrySpec for llm_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    LLM_STATE_MAX_BYTES,
    LLM_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


LLM_STATE_SLOT = "llm_state"

LLM_STATE_SPEC = RegistrySpec(
    name=LLM_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(LLM_STATE_MAX_BYTES,),
    schema_version=LLM_STATE_SCHEMA_VERSION,
    variable_size=True,
)
