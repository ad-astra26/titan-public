"""experience_stats_specs — shared RegistrySpec for experience_stats.bin SHM slot."""
from __future__ import annotations

import numpy as np

from titan_hcl._phase_c_constants import (
    EXPERIENCE_STATS_MAX_BYTES,
    EXPERIENCE_STATS_SCHEMA_VERSION,
)
from titan_hcl.core.state_registry import RegistrySpec


EXPERIENCE_STATS_SLOT = "experience_stats"

EXPERIENCE_STATS_SPEC = RegistrySpec(
    name=EXPERIENCE_STATS_SLOT,
    dtype=np.dtype("uint8"),
    shape=(EXPERIENCE_STATS_MAX_BYTES,),
    schema_version=EXPERIENCE_STATS_SCHEMA_VERSION,
    variable_size=True,
)
