#!/usr/bin/env python3
"""guardian_hcl.py — Titan L1 supervisor peer process."""
import logging
import os
import signal
import sys
import threading

# Ensure project root is on path
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

try:
    import setproctitle as _spt
    _spt.setproctitle("guardian_hcl")
except ImportError:
    pass

# Native-crash visibility — dump a C+Python traceback to
# stderr→journal on a fatal native signal (SIGSEGV/SIGABRT/SIGBUS/SIGFPE);
# the @with_error_envelope cascade only catches Python exceptions, not signals.
try:
    import faulthandler as _faulthandler
    _faulthandler.enable()
except Exception:
    pass


def setup_logging() -> None:
    """Configure logging based on merged config plugin_log_level."""
    try:
        # read [openclaw] from the SHM slot
        # (config-as-state). SHM is live at B8 (daemon seeds at B3.5
        # before python spawn); SHM-absent → get_params bootstraps.
        from titan_hcl.params import get_params
        level_str = get_params("openclaw").get("plugin_log_level", "INFO")
    except Exception:
        level_str = "INFO"
    level = getattr(logging, level_str.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] [guardian_hcl] %(message)s",
        datefmt="%H:%M:%S",
    )


_pid_lock_fd = None  # Module-level for finally-release


def _acquire_pid_lock(titan_id: str) -> bool:
    """Prevent multiple guardian_hcl instances per Titan via fcntl.flock."""
    import fcntl
    global _pid_lock_fd

    pid_path = os.path.join(
        os.path.dirname(__file__), "..", "data",
        f"guardian_hcl_{titan_id}.pid",
    )
    pid_path = os.path.normpath(pid_path)
    os.makedirs(os.path.dirname(pid_path), exist_ok=True)

    try:
        fd = os.open(pid_path, os.O_RDWR | os.O_CREAT, 0o644)
        lock_fp = os.fdopen(fd, "r+")
        fcntl.flock(lock_fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_fp.seek(0)
        lock_fp.truncate()
        lock_fp.write(str(os.getpid()))
        lock_fp.flush()
        _pid_lock_fd = lock_fp
        return True
    except (IOError, OSError):
        old_pid = "?"
        try:
            with open(pid_path) as f:
                content = f.read().strip()
                if content:
                    old_pid = content
        except Exception:
            pass
        print(
            f"\n  *** ABORT: Another guardian_hcl is already running "
            f"(PID {old_pid}) ***\n  If stale, remove {pid_path} and retry.\n"
        )
        return False


def _release_pid_lock(titan_id: str) -> None:
    """Release PID lock and remove file on clean shutdown."""
    import fcntl
    global _pid_lock_fd

    if _pid_lock_fd is not None:
        try:
            fcntl.flock(_pid_lock_fd, fcntl.LOCK_UN)
            _pid_lock_fd.close()
        except Exception:
            pass
        _pid_lock_fd = None

    pid_path = os.path.join(
        os.path.dirname(__file__), "..", "data",
        f"guardian_hcl_{titan_id}.pid",
    )
    pid_path = os.path.normpath(pid_path)
    try:
        os.remove(pid_path)
    except FileNotFoundError:
        pass


def _publish_guardian_state(orchestrator, titan_id: str, stop_event: threading.Event) -> threading.Thread:
    """Publish guardian_state.bin SHM slot at 1 Hz."""
    pub = None
    try:
        from titan_hcl.logic.guardian_state_publisher import GuardianStatePublisher
        pub = GuardianStatePublisher(titan_id=titan_id)
        pub.publish(orchestrator)
        logging.getLogger(__name__).info(
            "[guardian_hcl] GuardianStatePublisher attached")
    except Exception as e:  # noqa: BLE001
        logging.getLogger(__name__).warning(
            "[guardian_hcl] GuardianStatePublisher init failed: %s — "
            "api_subprocess will read cold-boot stubs from guardian_state.bin", e)

    def _loop():
        while not stop_event.is_set():
            try:
                if pub is not None:
                    pub.publish(orchestrator)
            except Exception as e:  # noqa: BLE001
                logging.getLogger(__name__).debug(
                    "[guardian_hcl] state publish error: %s", e)
            stop_event.wait(timeout=1.0)

    t = threading.Thread(
        target=_loop, name="guardian-hcl-state-publish", daemon=True)
    t.start()
    return t


def run() -> int:
    setup_logging()
    logger = logging.getLogger(__name__)

    from titan_hcl.params import load_titan_params
    from titan_hcl.core.state_registry import resolve_titan_id

    config = load_titan_params()
    titan_id = resolve_titan_id()
    logger.info("[guardian_hcl] booting for titan_id=%s pid=%d", titan_id, os.getpid())

    # ── PID lock ─────────────────────────────────────────────────────
    if not _acquire_pid_lock(titan_id):
        return 1

    # ── Process group leader (kept for legacy SIGTERM forwarding) ────
    try:
        os.setpgrp()
    except OSError:
        pass

    stop_event = threading.Event()

    def _sigterm_handler(_signum, _frame):
        logger.info("[guardian_hcl] SIGTERM received — initiating shutdown")
        stop_event.set()

    signal.signal(signal.SIGTERM, _sigterm_handler)
    signal.signal(signal.SIGINT, _sigterm_handler)

    bus = None
    client = None
    orchestrator = None
    try:
        from titan_hcl.bus import (
            MODULE_HEARTBEAT, MODULE_READY, MODULE_SHUTDOWN, MODULE_CRASHED,
            MODULE_RELOAD_REQUEST, BUS_WORKER_ADOPT_REQUEST, BUS_PEER_DIED,
            MODULE_ERROR,
        )
        from scripts._titan_bus_client_helpers import (
            build_bus_and_client, start_inbound_dispatcher,
        )
        bus, client = build_bus_and_client(
            titan_id, config,
            subscriber_name="guardian",
            broadcast_topics=[
                MODULE_HEARTBEAT, MODULE_READY, MODULE_SHUTDOWN, MODULE_CRASHED,
                MODULE_RELOAD_REQUEST, BUS_WORKER_ADOPT_REQUEST, BUS_PEER_DIED,
                MODULE_ERROR,
            ],
            reply_only=False,
        )
        logger.info("[guardian_hcl] bus client connected (name=guardian)")

        from titan_hcl.orchestrator import Orchestrator
        from titan_hcl.supervisor import Supervisor
        orchestrator = Orchestrator(bus, config=config.get("guardian", {}))
        orchestrator._kernel_ref = None
        supervisor = Supervisor(bus, orchestrator, config=config.get("guardian", {}))
        logger.info(
            "[guardian_hcl] Orchestrator (metadata-only) + Supervisor constructed")

        # ── Module catalog (51 ModuleSpec registrations) ─────────────
        from titan_hcl.module_catalog import build_catalog
        build_catalog(bus, orchestrator, titan_id=titan_id)
        logger.info(
            "[guardian_hcl] module catalog built — %d modules registered "
            "(metadata only; titan_hcl owns spawn)",
            len(orchestrator._modules))

        # ── Background loops ─────────────────────────────────────────
        start_inbound_dispatcher(bus, client, stop_event)
        _publish_guardian_state(orchestrator, titan_id, stop_event)

        logger.info("[guardian_hcl] supervision loop entered (Supervisor-driven)")
        while not stop_event.is_set():
            try:
                supervisor.monitor_tick()
            except Exception as e:  # noqa: BLE001
                logger.error("[guardian_hcl] supervision tick error: %s", e, exc_info=True)
            stop_event.wait(timeout=1.0)

        logger.info("[guardian_hcl] supervision loop exited")
        return 0

    except Exception as e:  # noqa: BLE001
        logger.error("[guardian_hcl] fatal boot error: %s", e, exc_info=True)
        return 2

    finally:
        try:
            if orchestrator is not None:
                orchestrator._module_ready_publisher_stop.set()
                try:
                    orchestrator._restart_executor.shutdown(wait=False)
                except Exception:
                    pass
        except Exception:
            pass
        try:
            if client is not None:
                client.stop()
        except Exception:
            pass
        try:
            _release_pid_lock(titan_id)
        except Exception:
            pass


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
