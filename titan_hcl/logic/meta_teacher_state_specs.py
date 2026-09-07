"""meta_teacher_state_specs — shared RegistrySpec for meta_teacher_state.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    META_TEACHER_STATE_MAX_BYTES,
    META_TEACHER_STATE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


META_TEACHER_STATE_SLOT = "meta_teacher_state"

META_TEACHER_STATE_SPEC = RegistrySpec(
    name=META_TEACHER_STATE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(META_TEACHER_STATE_MAX_BYTES,),
    schema_version=META_TEACHER_STATE_SCHEMA_VERSION,
    variable_size=True,
)
