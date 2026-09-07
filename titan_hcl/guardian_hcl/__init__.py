"""titan_hcl.guardian_hcl — back-compat layer."""
from titan_hcl.orchestrator import (
    DEFAULT_RSS_LIMIT_MB,
    HEARTBEAT_INTERVAL,
    HEARTBEAT_TIMEOUT,
    MAX_RESTARTS_IN_WINDOW,
    MAX_STARVED_CYCLES,
    MIN_CPU_DELTA_FOR_ALIVE,
    REENABLE_COOLDOWN_S,
    RESTART_BACKOFF_BASE,
    RESTART_WINDOW_SECONDS,
    SUSTAINED_UPTIME_RESET,
    Guardian,
    ModuleInfo,
    ModuleSpec,
    ModuleState,
    Orchestrator,
    OrchestratorDepActivationMixin,
    OrchestratorReloadMixin,
    ReloadState,
    _append_meta_cgn_emission_log,
    _module_wrapper,
)

# back-compat alias for the pre-rename mixin name.
GuardianDepActivationMixin = OrchestratorDepActivationMixin

__all__ = [
    "Guardian",
    "Orchestrator",
    "OrchestratorReloadMixin",
    "OrchestratorDepActivationMixin",
    "GuardianDepActivationMixin",  # back-compat alias
    "ModuleState",
    "ModuleSpec",
    "ModuleInfo",
    "ReloadState",
    "_module_wrapper",
    "_append_meta_cgn_emission_log",
    "DEFAULT_RSS_LIMIT_MB",
    "HEARTBEAT_INTERVAL",
    "HEARTBEAT_TIMEOUT",
    "MAX_RESTARTS_IN_WINDOW",
    "MAX_STARVED_CYCLES",
    "MIN_CPU_DELTA_FOR_ALIVE",
    "REENABLE_COOLDOWN_S",
    "RESTART_BACKOFF_BASE",
    "RESTART_WINDOW_SECONDS",
    "SUSTAINED_UPTIME_RESET",
]
