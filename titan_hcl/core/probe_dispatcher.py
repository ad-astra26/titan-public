"""titan_hcl/core/probe_dispatcher.py — probe bus-RPC infra."""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Callable, Optional

from ..bus import MODULE_PROBE_REQUEST, MODULE_PROBE_RESPONSE
from ..errors import ModuleError, ModuleErrorCode, Severity
from .module_state import ModuleStateWriter, ProbeResult

logger = logging.getLogger(__name__)


PROBE_TIMEOUT_S: float = 2.0


# ── Worker-side: handle MODULE_PROBE_REQUEST ─────────────────────────────────

def handle_module_probe_request(
    msg: dict,
    *,
    probe_fn: Optional[Callable[..., ProbeResult]],
    send_queue: Any,
    module_name: str,
    state_writer: ModuleStateWriter,
    bus_client: Any = None,
) -> ProbeResult:
    """Worker-side handler for an inbound MODULE_PROBE_REQUEST envelope."""
    probe_id = msg.get("rid") or (msg.get("payload") or {}).get("probe_id") or str(uuid.uuid4())

    # 1. Transition to PROBING in SHM (single-writer per slot).
    try:
        state_writer.write_state("probing")
    except Exception as e:
        logger.warning(
            "[handle_module_probe_request] %s: SHM write_state(probing) failed: %s",
            module_name, e,
        )

    # 2. Run the probe (or trivial-pass) with wall-time budget enforcement.
    t0 = time.perf_counter()
    result: ProbeResult
    if probe_fn is None:
        result = ProbeResult.ok_(latency_ms=(time.perf_counter() - t0) * 1000.0)
    else:
        try:
            raw = probe_fn(bus_client)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms > PROBE_TIMEOUT_S * 1000.0:
                # Over budget — treat as failed per ("Probes >2s log
                # a WARN + treated as failed").
                logger.warning(
                    "[handle_module_probe_request] %s: probe budget exceeded "
                    "(%.1fms > %.1fms)",
                    module_name, elapsed_ms, PROBE_TIMEOUT_S * 1000.0,
                )
                err = ModuleError(
                    module_name=module_name,
                    subsystem="probe",
                    error_code=str(ModuleErrorCode.PROBE_BUDGET_EXCEEDED.value),
                    severity=Severity.ERROR,
                    message=f"probe exceeded {PROBE_TIMEOUT_S}s budget ({elapsed_ms:.1f}ms)",
                    detail=f"probe_fn={getattr(probe_fn, '__name__', repr(probe_fn))}",
                )
                result = ProbeResult.fail(error=err, latency_ms=elapsed_ms)
            elif isinstance(raw, ProbeResult):
                # Caller already returned a ProbeResult — use as-is but ensure
                # latency reflects actual wall time (caller might have left at 0.0).
                if raw.latency_ms <= 0.0:
                    result = ProbeResult(
                        ok=raw.ok,
                        latency_ms=elapsed_ms,
                        error_envelope=raw.error_envelope,
                    )
                else:
                    result = raw
            else:
                # Probe returned something weird — treat as failed.
                err = ModuleError(
                    module_name=module_name,
                    subsystem="probe",
                    error_code=str(ModuleErrorCode.PROBE_FAILED.value),
                    severity=Severity.ERROR,
                    message=f"probe_fn returned {type(raw).__name__}, expected ProbeResult",
                    detail=f"probe_fn={getattr(probe_fn, '__name__', repr(probe_fn))} returned {raw!r}",
                )
                result = ProbeResult.fail(error=err, latency_ms=elapsed_ms)
        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err = ModuleError.from_exception(
                e,
                module_name=module_name,
                subsystem="probe",
                error_code=ModuleErrorCode.PROBE_FAILED,
                severity=Severity.ERROR,
            )
            result = ProbeResult.fail(error=err, latency_ms=elapsed_ms)

    # 3. Publish state to SHM atomically with last_probe_result + last_error.
    next_state = "running" if result.ok else "unhealthy"
    try:
        state_writer.write_state(
            next_state,
            last_probe_result=result,
            last_error=result.error_envelope,
        )
    except Exception as e:
        logger.warning(
            "[handle_module_probe_request] %s: SHM write_state(%s) failed: %s",
            module_name, next_state, e,
        )

    # 4. Send MODULE_PROBE_RESPONSE back on send_queue (correlation_id-routed).
    response_msg = {
        "type": MODULE_PROBE_RESPONSE,
        "src": module_name,
        "dst": "titan_hcl",
        "ts": time.time(),
        "rid": probe_id,
        "payload": {
            "probe_id": probe_id,
            "name": module_name,
            "result": result.as_wire_dict(),
        },
    }
    try:
        if hasattr(send_queue, "put_nowait"):
            send_queue.put_nowait(response_msg)
        elif hasattr(send_queue, "publish"):
            send_queue.publish(response_msg)
        else:
            logger.warning(
                "[handle_module_probe_request] %s: send_queue has neither put_nowait "
                "nor publish — MODULE_PROBE_RESPONSE dropped (rid=%s)",
                module_name, probe_id,
            )
    except Exception as e:
        logger.warning(
            "[handle_module_probe_request] %s: send MODULE_PROBE_RESPONSE "
            "(rid=%s) failed: %s",
            module_name, probe_id, e,
        )

    return result


# ── Orchestrator-side: dispatch MODULE_PROBE_REQUEST ──────────────────────────

class ProbeDispatcher:
    """titan_hcl-side probe dispatcher."""

    def __init__(self, bus: Any, *, src: str = "titan_hcl") -> None:
        self._bus = bus
        self._src = src

    async def dispatch_probe(
        self,
        module_name: str,
        *,
        timeout_s: float = PROBE_TIMEOUT_S,
        probe_id: Optional[str] = None,
    ) -> ProbeResult:
        """Dispatch a probe RPC to `module_name` and await the reply."""
        pid = probe_id or str(uuid.uuid4())
        request_payload = {
            "type": MODULE_PROBE_REQUEST,
            "src": self._src,
            "dst": module_name,
            "ts": time.time(),
            "rid": pid,
            "payload": {
                "name": module_name,
                "probe_id": pid,
            },
        }

        t0 = time.perf_counter()
        try:
            reply = await asyncio.wait_for(
                self._bus.request_async(
                    src=self._src,
                    dst=module_name,
                    payload=request_payload,
                    timeout=timeout_s,
                ),
                timeout=timeout_s + 0.5,  # outer guard against bus stalls
            )
        except asyncio.TimeoutError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err = ModuleError(
                module_name=module_name,
                subsystem="probe.dispatch",
                error_code=str(ModuleErrorCode.PROBE_TIMEOUT.value),
                severity=Severity.ERROR,
                message=f"probe RPC timed out after {timeout_s}s",
                detail=f"probe_id={pid}",
            )
            return ProbeResult.fail(error=err, latency_ms=elapsed_ms)
        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err = ModuleError.from_exception(
                e,
                module_name=module_name,
                subsystem="probe.dispatch",
                error_code=ModuleErrorCode.BUS_PUBLISH_FAILED,
                severity=Severity.ERROR,
            )
            return ProbeResult.fail(error=err, latency_ms=elapsed_ms)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(reply, dict):
            err = ModuleError(
                module_name=module_name,
                subsystem="probe.dispatch",
                error_code=str(ModuleErrorCode.PROBE_FAILED.value),
                severity=Severity.ERROR,
                message=f"probe RPC reply was {type(reply).__name__}, expected dict",
                detail=f"probe_id={pid}",
            )
            return ProbeResult.fail(error=err, latency_ms=elapsed_ms)

        payload = reply.get("payload") if isinstance(reply.get("payload"), dict) else reply
        result_d = (payload or {}).get("result")
        if not isinstance(result_d, dict):
            err = ModuleError(
                module_name=module_name,
                subsystem="probe.dispatch",
                error_code=str(ModuleErrorCode.PROBE_FAILED.value),
                severity=Severity.ERROR,
                message="probe RPC reply missing `result` dict",
                detail=f"probe_id={pid}, reply_keys={list(reply.keys())}",
            )
            return ProbeResult.fail(error=err, latency_ms=elapsed_ms)
        try:
            result = ProbeResult.from_wire_dict(result_d)
        except Exception as e:
            err = ModuleError.from_exception(
                e,
                module_name=module_name,
                subsystem="probe.dispatch",
                error_code=ModuleErrorCode.PROBE_FAILED,
                severity=Severity.ERROR,
                message="probe RPC reply could not be deserialized into ProbeResult",
            )
            return ProbeResult.fail(error=err, latency_ms=elapsed_ms)
        # If the worker omitted latency_ms, fill from dispatcher-side wall time.
        if result.latency_ms <= 0.0:
            result = ProbeResult(
                ok=result.ok,
                latency_ms=elapsed_ms,
                error_envelope=result.error_envelope,
            )
        return result
