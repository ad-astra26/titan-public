""""""
from __future__ import annotations

import logging
import threading
import time
from queue import Empty
from typing import Optional

from titan_hcl._phase_c_constants import (
    INTERFACE_ADVISOR_RATE_REFRESH_CADENCE_S,
)
from titan_hcl.bus import (
    IMPULSE_RECEIVED,
    MODULE_HEARTBEAT,
    MODULE_PROBE_REQUEST,
    MODULE_SHUTDOWN,
    RATE_LIMIT,
    make_msg,
)
from titan_hcl.logic.interface_advisor_publisher import (
    InterfaceAdvisorStatePublisher,
)
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev

logger = logging.getLogger(__name__)


HEARTBEAT_INTERVAL_S = 30.0


from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)

_WORKER_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace


def _send(send_queue, msg_type: str, src: str, dst: str,
          payload: dict, rid: Optional[str] = None) -> None:
    """Non-blocking publish helper."""
    try:
        send_queue.put_nowait(make_msg(msg_type, src, dst, payload, rid=rid))
    except Exception as e:
        logger.warning(
            "[InterfaceAdvisorWorker] _send %s → %s failed: %s",
            msg_type, dst, e)


def _heartbeat_loop(send_queue, name: str,
                    stop_event: threading.Event,
                    state_writer: Optional[object] = None) -> None:
    """Daemon thread — MODULE_HEARTBEAT every 30s."""
    while not stop_event.is_set():
        _send(send_queue, MODULE_HEARTBEAT, name, "guardian", {})
        if state_writer is not None and shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE):
            try:
                state_writer.heartbeat()
            except Exception:  # noqa: BLE001 — never crash the heartbeat
                pass
        stop_event.wait(HEARTBEAT_INTERVAL_S)


def _decay_republish_needed(
        live_rates: dict, last_pub_rates: dict, pending_unpublished: bool) -> bool:
    """Decide whether the idle tick must republish the rate snapshot to SHM."""
    if pending_unpublished:
        return True
    # Normalize: a key with value 0 is equivalent to absent (both = "no rate").
    live_nz = {k: v for k, v in (live_rates or {}).items() if v}
    last_nz = {k: v for k, v in (last_pub_rates or {}).items() if v}
    return live_nz != last_nz


@with_error_envelope(module_name="interface_advisor", subsystem="entry", severity=_phase11_sev.FATAL)
def interface_advisor_worker_main(recv_queue, send_queue, name: str,
                                  config: dict) -> None:
    """L2 module entry — Guardian supervised."""
    global _WORKER_READY, _BOOT_DEADLINE
    _WORKER_READY = False
    _BOOT_DEADLINE = boot_deadline_from_now()

    from titan_hcl.core.state_registry import resolve_titan_id
    titan_id = resolve_titan_id(config.get("titan_id") if config else None)

    logger.info(
        "[InterfaceAdvisorWorker] booting — titan_id=%s name=%s",
        titan_id, name)

    _state_writer = None
    try:
        from titan_hcl.core.module_state import (
            BootPriority,
            ModuleStateWriter,
        )
        _state_writer = ModuleStateWriter(
            module_name=name,
            layer="L2",
            boot_priority=BootPriority.OPTIONAL_POST_BOOT,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[InterfaceAdvisorWorker] Phase 11 ModuleStateWriter init failed: %s",
            _sw_err)

    stop_event = threading.Event()
    hb_thread = threading.Thread(
        target=_heartbeat_loop,
        args=(send_queue, name, stop_event, _state_writer),
        daemon=True, name=f"interface-advisor-hb-{name}")
    hb_thread.start()

    publisher = InterfaceAdvisorStatePublisher(titan_id)

    # Cold-boot first SHM publish; readers can now mmap.
    publisher.publish()

    # ── — slot transition: starting → booted ──
    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[InterfaceAdvisorWorker] Phase 11 write_state(booted) failed: %s",
                _swb_err)

    logger.info(
        "[InterfaceAdvisorWorker] boot complete — Phase 11 SHM slot=booted "
        "(awaiting MODULE_PROBE_REQUEST); interface_advisor_state.bin "
        "initialized with cold defaults")

    # Counters for heartbeat observability.
    impulse_count = 0
    rate_limit_count = 0
    last_publish_ts = time.time()
    pending_unpublished = False  # set when a record was throttled-skip-published
    last_pub_rates: dict = {}    # last non-zero rate snapshot flushed to SHM
                                 # (drives the idle decay-flush; see
                                 # _decay_republish_needed)

    try:
        while True:
            try:
                msg = recv_queue.get(timeout=1.0)
            except Empty:
                now = time.time()
                if (now - last_publish_ts
                        >= INTERFACE_ADVISOR_RATE_REFRESH_CADENCE_S):
                    live_rates = publisher.advisor.get_stats().get(
                        "current_rates", {}) or {}
                    if _decay_republish_needed(
                            live_rates, last_pub_rates, pending_unpublished):
                        publisher.publish()
                        last_pub_rates = dict(live_rates)
                        last_publish_ts = now
                        pending_unpublished = False
                continue

            if msg is None:
                continue

            msg_type = msg.get("type") if isinstance(msg, dict) else None
            payload = msg.get("payload", {}) if isinstance(msg, dict) else {}
            if not isinstance(payload, dict):
                payload = {}

            # ── — MODULE_PROBE_REQUEST handler ──
            if msg_type == MODULE_PROBE_REQUEST and _state_writer is not None:
                try:
                    from titan_hcl.core.probe_dispatcher import (
                        handle_module_probe_request,
                    )
                    handle_module_probe_request(
                        msg,
                        probe_fn=None,
                        send_queue=send_queue,
                        module_name=name,
                        state_writer=_state_writer,
                    )
                except Exception as _probe_err:  # noqa: BLE001
                    logger.warning(
                        "[InterfaceAdvisorWorker] MODULE_PROBE_REQUEST handler "
                        "failed: %s", _probe_err)
                continue

            if msg_type == IMPULSE_RECEIVED:
                impulse_count += 1
                # Defensive payload extraction.
                advisor_msg_type = str(payload.get("msg_type", "")) or "IMPULSE"
                source = str(payload.get("source", "unknown"))

                # Record + republish (rate-throttled).
                now = time.time()
                if (now - last_publish_ts) >= INTERFACE_ADVISOR_RATE_REFRESH_CADENCE_S:
                    feedback = publisher.record_and_publish(
                        advisor_msg_type, source=source)
                    last_publish_ts = now
                    pending_unpublished = False
                else:
                    feedback = publisher.advisor.check(advisor_msg_type, source)
                    pending_unpublished = True

                if feedback is not None:
                    rate_limit_count += 1
                    _send(send_queue, RATE_LIMIT, name, source, feedback)
                    if rate_limit_count <= 5 or rate_limit_count % 50 == 0:
                        logger.info(
                            "[InterfaceAdvisorWorker] RATE_LIMIT emitted "
                            "(#%d) — msg_type=%s source=%s "
                            "current_rate=%d limit=%d",
                            rate_limit_count, advisor_msg_type, source,
                            feedback.get("current_rate"),
                            feedback.get("limit"))

            elif msg_type == MODULE_SHUTDOWN:
                logger.info(
                    "[InterfaceAdvisorWorker] MODULE_SHUTDOWN received — "
                    "exiting (impulses=%d rate_limits_emitted=%d)",
                    impulse_count, rate_limit_count)
                break

            # Periodic heartbeat log every 500 events for observability.
            if impulse_count > 0 and impulse_count % 500 == 0:
                stats = publisher.advisor.get_stats()
                logger.info(
                    "[InterfaceAdvisorWorker] heartbeat — impulses=%d "
                    "rate_limits=%d active_types=%d current_rates=%s",
                    impulse_count, rate_limit_count,
                    len(stats.get("current_rates", {})),
                    dict(stats.get("current_rates", {})))

    except KeyboardInterrupt:
        logger.info("[InterfaceAdvisorWorker] KeyboardInterrupt — exiting")
    except Exception as e:
        logger.error(
            "[InterfaceAdvisorWorker] unhandled exception in main loop: %s",
            e, exc_info=True)
        raise
    finally:
        stop_event.set()
        logger.info("[InterfaceAdvisorWorker] shutdown complete")
