"""Worker shutdown self-save — bus-INDEPENDENT graceful persistence on SIGTERM."""
from __future__ import annotations

import logging
import os
import signal
import threading
from typing import Callable, List, Tuple

logger = logging.getLogger(__name__)

# Process-global registry. Each worker process is single-threaded for these
# purposes (one entry_fn); registration happens at startup, execution at
# shutdown — no concurrent mutation in practice. A plain list + lock is ample.
_REGISTRY: List[Tuple[str, Callable[[], None]]] = []
_REGISTRY_LOCK = threading.Lock()
_SAVES_RAN = False  # run-once guard for run_shutdown_saves()


def register_shutdown_save(name: str, fn: Callable[[], None]) -> None:
    """Register a bus-INDEPENDENT, idempotent save/checkpoint callable."""
    with _REGISTRY_LOCK:
        _REGISTRY.append((name, fn))
    logger.info("[worker_shutdown] registered bus-independent save for '%s'", name)


def run_shutdown_saves() -> int:
    """Run every registered save callback once. Returns the count that ran."""
    global _SAVES_RAN
    with _REGISTRY_LOCK:
        if _SAVES_RAN:
            return 0
        _SAVES_RAN = True
        callbacks = list(_REGISTRY)
    ran = 0
    for name, fn in callbacks:
        try:
            fn()
            ran += 1
            logger.info("[worker_shutdown] bus-independent save complete for '%s'", name)
        except Exception as e:  # noqa: BLE001 — a failing saver must not block the rest
            logger.error(
                "[worker_shutdown] bus-independent save FAILED for '%s': %s",
                name, e, exc_info=True,
            )
    return ran


def _sigterm_to_keyboardinterrupt(_signum, _frame):
    """FLOOR SIGTERM handler: raise KeyboardInterrupt to unwind the worker loop."""
    raise KeyboardInterrupt("SIGTERM received (worker floor handler)")


def install_worker_sigterm_handler() -> bool:
    """Install the floor SIGTERM→KeyboardInterrupt handler for this worker."""
    try:
        signal.signal(signal.SIGTERM, _sigterm_to_keyboardinterrupt)
        return True
    except (ValueError, OSError) as e:
        # ValueError: not in main thread (shouldn't happen at worker entry).
        logger.debug("[worker_shutdown] SIGTERM handler install skipped (pid=%d): %s",
                     os.getpid(), e)
        return False
