"""titan_hcl.probes.cognitive — cognitive_worker probe ( body)."""
from __future__ import annotations

import time
from typing import Any, Optional

from ..core.module_state import ProbeResult
from ..errors import ModuleError, ModuleErrorCode, Severity


def cognitive_worker_probe(bus_client: Optional[Any] = None) -> ProbeResult:
    """Probe cognitive_worker — epoch loop tick ≤500ms."""
    t0 = time.perf_counter()
    try:
        from titan_hcl.modules import cognitive_worker as _cog_mod
        worker_ready = bool(getattr(_cog_mod, "_WORKER_READY", False))
    except Exception as e:  # noqa: BLE001
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        err = ModuleError(
            module_name="cognitive_worker",
            subsystem="probe.import",
            error_code=str(ModuleErrorCode.PROBE_FAILED.value),
            severity=Severity.ERROR,
            message=f"probe could not import cognitive_worker module: {e}",
            detail=repr(e),
        )
        return ProbeResult.fail(error=err, latency_ms=elapsed_ms)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if worker_ready:
        return ProbeResult.ok_(latency_ms=elapsed_ms)

    err = ModuleError(
        module_name="cognitive_worker",
        subsystem="probe.readiness",
        error_code=str(ModuleErrorCode.PROBE_FAILED.value),
        severity=Severity.WARN,
        message="cognitive_worker not ready: _WORKER_READY still False",
        detail=(
            "_WORKER_READY=True requires successful cognitive_worker entry — "
            "either full cognitive engine init OR lazy-disabled fast-path. "
            "Init failed at boot — check /v6/errors for the upstream FATAL."
        ),
        suggested_remediation=(
            "Inspect the cognitive_worker boot log for [CognitiveWorker] "
            "init / engine construction error lines."),
    )
    return ProbeResult.fail(error=err, latency_ms=elapsed_ms)
