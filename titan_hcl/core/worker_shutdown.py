"""Worker shutdown self-save — bus-INDEPENDENT graceful persistence on SIGTERM."""
from __future__ import annotations

import _thread
import contextlib
import logging
import os
import signal
import sys
import threading
import time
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
    stop_is_being_obeyed()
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


class StopRequested(KeyboardInterrupt):
    """Titan, or one of his workers, was asked to stop."""


AGAIN_AFTER_S = 0.05  # long enough for the callback that dropped the request to be over


def _ask_again() -> None:
    """Runs in a thread of its own: Python hands the signal to the main thread."""
    time.sleep(AGAIN_AFTER_S)
    logger.warning("[worker_shutdown] the stop request was dropped by a cleanup callback; asking again")
    os.kill(os.getpid(), signal.SIGTERM)


def _when_an_exception_is_dropped(dropped) -> None:
    """A signal handler runs between any two bytecodes, also inside a weakref callback or a ``__del__``, where Python
    prints an exception and drops it. If that was the request to stop, nobody heard it, so it is made again.
    Nothing else asks again: a stop that is under way must not be interrupted while it saves.
    """
    if isinstance(dropped.exc_value, StopRequested):
        # Not threading.Thread: its own bookkeeping may be what was interrupted (WeakSet._remove).
        _thread.start_new_thread(_ask_again, ())
        return
    sys.__unraisablehook__(dropped)


_being_obeyed = False


def stop_is_being_obeyed() -> None:
    """From here on this process saves and ends; asking it again to stop changes nothing."""
    global _being_obeyed
    _being_obeyed = True


_whole = 0              # how many `a_stop_waits` the main thread is in
_asked_meanwhile = False


@contextlib.contextmanager
def a_stop_waits():
    """What stands in here is done whole or not at all: a request to stop is obeyed when it is finished."""
    global _whole, _asked_meanwhile
    if threading.current_thread() is not threading.main_thread():  # the request reaches only the main thread
        yield
        return
    _whole += 1
    try:
        yield
    finally:
        _whole -= 1
        if _asked_meanwhile and not _whole:
            _asked_meanwhile = False
            if not _being_obeyed:
                raise StopRequested("SIGTERM received while something was finished")


def _request_stop(_signum, _frame):
    """Unwind whatever the main thread is doing, so the ``finally`` that saves runs. No I/O here."""
    global _asked_meanwhile
    if _being_obeyed:
        return
    if _whole:
        _asked_meanwhile = True
        return
    raise StopRequested("SIGTERM received")


def install_worker_sigterm_handler() -> bool:
    """SIGTERM stops this process in an orderly way, whatever it is doing in that instant."""
    try:
        signal.signal(signal.SIGTERM, _request_stop)
    except (ValueError, OSError) as e:
        # ValueError: not in main thread (shouldn't happen at worker entry).
        logger.warning("[worker_shutdown] SIGTERM handler not installed (pid=%d): %s", os.getpid(), e)
        return False
    sys.unraisablehook = _when_an_exception_is_dropped
    return True
