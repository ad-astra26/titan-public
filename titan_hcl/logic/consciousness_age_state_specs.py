"""consciousness_age_state_specs — shared RegistrySpec for consciousness_age.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    CONSCIOUSNESS_AGE_MAX_BYTES,
    CONSCIOUSNESS_AGE_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


CONSCIOUSNESS_AGE_SLOT = "consciousness_age"

CONSCIOUSNESS_AGE_SPEC = RegistrySpec(
    name=CONSCIOUSNESS_AGE_SLOT,
    dtype=np.dtype("uint8"),
    shape=(CONSCIOUSNESS_AGE_MAX_BYTES,),
    schema_version=CONSCIOUSNESS_AGE_SCHEMA_VERSION,
    variable_size=True,
)
