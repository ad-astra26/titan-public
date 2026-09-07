"""titan_hcl.guardian_hcl.module_registry — back-compat re-export shim."""
from titan_hcl.orchestrator.module_registry import (  # noqa: F401
    ModuleInfo,
    ModuleSpec,
    ModuleState,
    ReloadState,
    _append_meta_cgn_emission_log,
)

__all__ = [
    "ModuleInfo",
    "ModuleSpec",
    "ModuleState",
    "ReloadState",
    "_append_meta_cgn_emission_log",
]
