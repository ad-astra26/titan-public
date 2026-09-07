"""Every worker process is spawned by ONE process-lifetime thread."""
from __future__ import annotations

import logging
import os
import queue
import threading
from typing import Any, Callable, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

OWNER_THREAD_NAME = "titan-spawn-owner"

_lock = threading.Lock()
_owner: Optional[threading.Thread] = None
_work: "queue.Queue[tuple[Callable[[], Any], queue.Queue]]" = queue.Queue()


def _owner_loop() -> None:
    """Run submitted callables forever."""
    while True:
        fn, reply = _work.get()
        try:
            reply.put((fn(), None))
        except BaseException as exc:  # noqa: BLE001 — relayed to the caller
            reply.put((None, exc))


def _ensure_owner() -> threading.Thread:
    global _owner
    with _lock:
        if _owner is None or not _owner.is_alive():
            _owner = threading.Thread(
                target=_owner_loop, name=OWNER_THREAD_NAME, daemon=True)
            _owner.start()
            logger.debug("[spawn_owner] owner thread started (tid=%s)",
                         _owner.ident)
        return _owner


def run_on_owner(fn: Callable[[], T]) -> T:
    """Execute `fn` on the process-lifetime owner thread; return/raise as it does."""
    owner = _ensure_owner()
    if threading.current_thread() is owner:
        return fn()

    reply: "queue.Queue[tuple[Any, Optional[BaseException]]]" = queue.Queue(1)
    _work.put((fn, reply))
    result, exc = reply.get()
    if exc is not None:
        raise exc
    return result


def owner_thread_alive() -> bool:
    """True if the owner thread exists and is running. Diagnostics only."""
    return _owner is not None and _owner.is_alive()


def _reset_after_fork() -> None:
    """A forked child inherits no threads — drop the stale handle so the next `run_on_owner` lazily starts a fresh
    owner in this process.
    """
    global _owner
    _owner = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)
