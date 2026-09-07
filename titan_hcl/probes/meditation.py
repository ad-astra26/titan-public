"""titan_hcl.probes.meditation — meditation_worker probe ( body)."""
from __future__ import annotations

import time
from typing import Any, Optional

from ..core.module_state import ProbeResult
from ..errors import ModuleError, ModuleErrorCode, Severity


def meditation_probe(bus_client: Optional[Any] = None) -> ProbeResult:
    """Probe meditation — in-flight cycle counter read ≤200ms."""
    t0 = time.perf_counter()
    try:
        from titan_hcl.modules import meditation_worker as _med_mod
        worker_ready = bool(getattr(_med_mod, "_WORKER_READY", False))
    except Exception as e:  # noqa: BLE001
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        err = ModuleError(
            module_name="meditation",
            subsystem="probe.import",
            error_code=str(ModuleErrorCode.PROBE_FAILED.value),
            severity=Severity.ERROR,
            message=f"probe could not import meditation_worker module: {e}",
            detail=repr(e),
        )
        return ProbeResult.fail(error=err, latency_ms=elapsed_ms)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if worker_ready:
        return ProbeResult.ok_(latency_ms=elapsed_ms)

    err = ModuleError(
        module_name="meditation",
        subsystem="probe.readiness",
        error_code=str(ModuleErrorCode.PROBE_FAILED.value),
        severity=Severity.WARN,
        message="meditation_worker not ready: _WORKER_READY still False",
        detail=(
            "_WORKER_READY=True requires successful meditation_worker boot — "
            "self_test pass + cycle counter init. "
            "One of those failed — check /v6/errors for the upstream FATAL."
        ),
        suggested_remediation=(
            "Inspect the meditation_worker boot log for [MeditationWorker] "
            "self_test / init error lines."),
    )
    return ProbeResult.fail(error=err, latency_ms=elapsed_ms)
