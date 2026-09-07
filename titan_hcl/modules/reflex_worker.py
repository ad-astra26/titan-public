"""Reflex Worker — L3 Subprocess."""
from __future__ import annotations

import logging
import os
import sys
import time
from queue import Empty
from titan_hcl import bus
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev
from titan_hcl.params import get_params

logger = logging.getLogger("reflex")

_HEARTBEAT_INTERVAL_S = 30.0


from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)

_WORKER_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace


@with_error_envelope(module_name="reflex", subsystem="entry", severity=_phase11_sev.FATAL)
def reflex_worker_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """Main loop for the Reflex worker subprocess."""
    # reset module-level readiness flag.
    global _WORKER_READY, _BOOT_DEADLINE
    _WORKER_READY = False
    _BOOT_DEADLINE = boot_deadline_from_now()

    project_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    _state_writer = None
    try:
        from titan_hcl.core.module_state import (
            BootPriority, ModuleStateWriter,
        )
        _state_writer = ModuleStateWriter(
            module_name=name, layer="L3",
            boot_priority=BootPriority.OPTIONAL_POST_BOOT,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[ReflexWorker] Phase 11 ModuleStateWriter init failed "
            "(continuing — SHM slot will be absent): %s", _sw_err)

    full_config = config or {}
    from titan_hcl.core.state_registry import resolve_titan_id
    titan_id = (
        (get_params("info_banner") or {}).get("titan_id")
        or resolve_titan_id()
    )

    logger.info("[ReflexWorker] Booting — titan_id=%s", titan_id)

    try:
        from titan_hcl.logic.reflexes import ReflexCollector
        reflex_cfg = get_params("reflexes")
        # Stateless aggregator — no executors registered. Cooldowns are
        # synced from each request's payload (parent owns the truth).
        aggregator = ReflexCollector(reflex_cfg)
    except Exception as e:
        logger.error("[ReflexWorker] aggregator init failed: %s — exiting", e)
        return

    # ── — SHM slot transition starting → booted ─────
    # MODULE_READY bus emit DELETED per /.
    # REFLEX_READY broadcast retained — domain event for subscribers.
    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
            logger.info(
                "[ReflexWorker] SHM slot state=booted (awaiting MODULE_PROBE_REQUEST from titan_hcl)")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[ReflexWorker] Phase 11 write_state(booted) failed: %s",
                _swb_err)
    try:
        send_queue.put({
            "type": bus.REFLEX_READY, "src": name, "dst": "all",
            "payload": {"titan_id": titan_id, "ts": time.time()},
            "ts": time.time(),
        })
    except Exception:
        pass

    last_heartbeat = 0.0
    poll_interval_s = 0.2
    request_count = 0
    error_count = 0

    while True:
        now = time.time()
        if now - last_heartbeat >= _HEARTBEAT_INTERVAL_S:
            try:
                send_queue.put({
                    "type": bus.MODULE_HEARTBEAT, "src": name, "dst": "guardian",
                    "payload": {
                        "alive": True, "ts": now,
                        "request_count": request_count,
                        "error_count": error_count,
                    },
                    "ts": now,
                })
            except Exception:
                pass
            # SHM slot heartbeat sidecar (same cadence
            # as the legacy bus path so guardian_hcl's SHM-staleness
            # detector sees fresh data).
            if _state_writer is not None and shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE):
                try:
                    _state_writer.heartbeat()
                except Exception:  # noqa: BLE001 — never crash heartbeat
                    pass
            last_heartbeat = now

        try:
            msg = recv_queue.get(timeout=poll_interval_s)
        except Empty:
            continue
        except Exception:
            continue

        msg_type = msg.get("type")

        from titan_hcl.core import worker_swap_handler as _swap
        if _swap.maybe_dispatch_swap_msg(msg):
            continue

        # ── — MODULE_PROBE_REQUEST handler ─────────────
        if msg_type == "MODULE_PROBE_REQUEST":
            try:
                from titan_hcl.core.probe_dispatcher import (
                    handle_module_probe_request,
                )
                handle_module_probe_request(
                    msg, send_queue=send_queue, module_name=name,
                    state_writer=_state_writer, probe_fn=None,
                )
            except Exception as _probe_err:  # noqa: BLE001
                logger.warning(
                    "[ReflexWorker] MODULE_PROBE_REQUEST handler "
                    "failed: %s", _probe_err)
            continue

        if msg_type == bus.MODULE_SHUTDOWN:
            logger.info("[ReflexWorker] Shutdown received — exiting")
            return
        if msg_type != bus.QUERY:
            continue

        rid = msg.get("rid")
        src = msg.get("src", "unknown")
        payload = msg.get("payload") or {}
        action = payload.get("action")

        if action != "aggregate":
            response_payload = {"error": f"unknown action: {action}"}
        else:
            try:
                signals = payload.get("signals") or []
                stimulus_features = payload.get("stimulus_features") or {}
                focus_magnitude = float(payload.get("focus_magnitude", 0.0))
                cooldowns = payload.get("cooldowns") or {}

                # Sync cooldowns from caller (parent owns the truth).
                aggregator._cooldowns = dict(cooldowns)

                request_count += 1
                selected = aggregator._aggregate_inline(
                    signals, stimulus_features, focus_magnitude,
                )

                # Serialize: ReflexType → str.value
                selected_serial = [
                    {
                        "reflex_type": rt.value,
                        "combined_confidence": float(conf),
                        "signals": list(sigs or []),
                    }
                    for rt, conf, sigs in selected
                ]
                response_payload = {
                    "selected_serial": selected_serial,
                    "notices": [],
                }
            except Exception as e:
                error_count += 1
                logger.warning("[ReflexWorker] aggregate failed (req=%d): %s",
                               request_count, e)
                response_payload = {
                    "selected_serial": [],
                    "notices": [f"aggregate_error: {e}"],
                    "error": str(e),
                }

        try:
            send_queue.put({
                "type": bus.RESPONSE, "src": name, "dst": src, "rid": rid,
                "payload": response_payload, "ts": time.time(),
            })
        except Exception as e:
            logger.warning("[ReflexWorker] response send failed: %s", e)
