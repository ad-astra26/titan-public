"""titan_hcl.guardian_hcl.dep_activation — back-compat re-export shim."""
from titan_hcl.orchestrator.dep_activation import (  # noqa: F401
    OrchestratorDepActivationMixin,
)

# Back-compat alias for the pre-Phase-11 name.
GuardianDepActivationMixin = OrchestratorDepActivationMixin

__all__ = [
    "OrchestratorDepActivationMixin",
    "GuardianDepActivationMixin",
]
