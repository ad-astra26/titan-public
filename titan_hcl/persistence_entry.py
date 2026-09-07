"""Guardian entry function for the IMW daemon module."""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import threading
import time
from typing import Any
from titan_hcl.utils.silent_swallow import swallow_warn
from titan_hcl import bus
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev

logger = logging.getLogger(__name__)


@with_error_envelope(module_name="imw", subsystem="entry", severity=_phase11_sev.FATAL)
def imw_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """Main entry — runs until SIGTERM / SHUTDOWN message / crash."""
    # Defer heavy imports to inside child process (lazy import rule)
    from queue import Empty
    from titan_hcl.persistence.config import IMWConfig
    from titan_hcl.persistence.writer_service import IMWDaemon
    from titan_hcl.bus import MODULE_CRASHED, MODULE_HEARTBEAT, make_msg

    # Set process title so `ps aux` shows e.g. [imw_writer] / [observatory_writer]
    # instead of all writers blending into "python -u titan_hcl". Optional —
    # if setproctitle isn't installed, no-op (graceful fallback).
    try:
        import setproctitle as _spt
        _spt.setproctitle(f"titan-{name}")
    except ImportError:
        pass  # setproctitle is optional; ps clarity is nice-to-have, not required

    cfg = IMWConfig.from_dict(config)

    # Spin up asyncio loop in the main thread of this subprocess
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    stop_event = asyncio.Event()
    daemon = IMWDaemon(cfg)

    def _signal(_signum, _frame):
        loop.call_soon_threadsafe(stop_event.set)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _signal)
        except (ValueError, OSError) as _swallow_exc:
            swallow_warn('[persistence_entry] imw_main: signal.signal(sig, _signal)', _swallow_exc,
                         key='persistence_entry.imw_main.line65', throttle=100)

    import json as _json_mod
    import pathlib as _pathlib_mod
    METRICS_FILE = _pathlib_mod.Path(cfg.journal_dir) / f"{name}_metrics.json"

    def _heartbeat_thread():
        while not stop_event.is_set():
            try:
                snap = daemon.metrics_snapshot()
                send_queue.put(make_msg(MODULE_HEARTBEAT, name, "guardian", {
                    "ts": time.time(),
                    "metrics": snap,
                }))
                tmp = METRICS_FILE.with_suffix(".json.tmp")
                tmp.parent.mkdir(parents=True, exist_ok=True)
                with open(tmp, "w") as f:
                    _json_mod.dump(snap, f)
                os.replace(tmp, METRICS_FILE)
            except Exception as _swallow_exc:
                swallow_warn('[persistence_entry] _heartbeat_thread: snap = daemon.metrics_snapshot()', _swallow_exc,
                             key='persistence_entry._heartbeat_thread.line93', throttle=100)
            time.sleep(10.0)

    from titan_hcl.core.readiness_reporter import trivial_reporter as _b1_trivial
    _b1_reporter = _b1_trivial(
        worker_name=name, layer="L1", send_queue=send_queue,
        save_state_cb=lambda: [],
    )

    def _bus_watcher_thread():
        while not stop_event.is_set():
            try:
                msg = recv_queue.get(timeout=1.0)
            except Empty:
                continue
            except Exception:
                return
            if not isinstance(msg, dict):
                continue
            msg_type = msg.get("type", "")
            # dispatch — readiness query, hibernate, lifecycle events
            if _b1_reporter.handles(msg_type):
                _b1_reporter.handle(msg)
                if _b1_reporter.should_exit():
                    logger.info("[imw] B.1 hibernate complete — shutdown")
                    loop.call_soon_threadsafe(stop_event.set)
                    return
                continue
            if msg_type == bus.MODULE_SHUTDOWN:
                logger.info("[imw] shutdown from bus")
                loop.call_soon_threadsafe(stop_event.set)
                return

    threading.Thread(target=_heartbeat_thread, name="imw.heartbeat", daemon=True).start()
    threading.Thread(target=_bus_watcher_thread, name="imw.bus", daemon=True).start()

    async def _run():
        await daemon.start()
        # legacy MODULE_READY emit DELETED — readiness
        # is SHM-only via the per-module state slot + probe contract.
        try:
            while not stop_event.is_set():
                await asyncio.sleep(0.5)
        finally:
            await daemon.stop()

    try:
        loop.run_until_complete(_run())
    except Exception as e:
        logger.error("[imw] fatal: %s", e, exc_info=True)
        try:
            send_queue.put(make_msg(MODULE_CRASHED, name, "guardian",
                                       {"error": str(e)}))
        except Exception as _swallow_exc:
            swallow_warn("[persistence_entry] imw_main: send_queue.put(make_msg(MODULE_CRASHED, name, 'guardian',...", _swallow_exc,
                         key='persistence_entry.imw_main.line132', throttle=100)
        raise
    finally:
        loop.close()
