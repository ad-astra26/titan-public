"""titan_hcl.probes.agno — agno_worker probe (11N body)."""
from __future__ import annotations

import time
from typing import Any, Optional

from ..core.module_state import ProbeResult
from ..errors import ModuleError, ModuleErrorCode, Severity


def agno_worker_probe(bus_client: Optional[Any] = None) -> ProbeResult:
    """Probe agno_worker — Agent + OVG must both be initialized."""
    t0 = time.perf_counter()
    try:
        from titan_hcl.modules import agno_worker as _agno_mod
        agent_ready = bool(getattr(_agno_mod, "_AGENT_READY", False))
        ovg_ready = bool(getattr(_agno_mod, "_OVG_READY", False))
    except Exception as e:  # noqa: BLE001
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        err = ModuleError(
            module_name="agno_worker",
            subsystem="probe.import",
            error_code=str(ModuleErrorCode.PROBE_FAILED.value),
            severity=Severity.ERROR,
            message=f"probe could not import agno_worker module: {e}",
            detail=repr(e),
        )
        return ProbeResult.fail(error=err, latency_ms=elapsed_ms)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if agent_ready and ovg_ready:
        return ProbeResult.ok_(latency_ms=elapsed_ms)

    # Surface which sentinel is missing so /v6/errors makes the cause obvious.
    missing = []
    if not agent_ready:
        missing.append("_AGENT_READY")
    if not ovg_ready:
        missing.append("_OVG_READY")
    err = ModuleError(
        module_name="agno_worker",
        subsystem="probe.readiness",
        error_code=str(ModuleErrorCode.PROBE_FAILED.value),
        severity=Severity.WARN,
        message=f"agno_worker not ready: {', '.join(missing)} still False",
        detail=(
            "_AGENT_READY=True requires successful _init_worker_plugin_and_agent; "
            "_OVG_READY=True requires successful eager OVG warmup. "
            "Either failed at boot — check /v6/errors for the upstream FATAL."
        ),
        suggested_remediation=(
            "Inspect the agno_worker boot log for [AgnoWorker] Agent "
            "construction / OVG warmup error lines."),
    )
    return ProbeResult.fail(error=err, latency_ms=elapsed_ms)
