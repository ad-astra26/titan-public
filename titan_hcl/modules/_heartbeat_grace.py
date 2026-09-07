"""Shared boot-grace heartbeat gate."""
from __future__ import annotations

import time
from typing import Optional

BOOT_HEARTBEAT_GRACE_S: float = 600.0


def boot_deadline_from_now() -> float:
    """A boot-grace deadline ``BOOT_HEARTBEAT_GRACE_S`` seconds from now (``time.monotonic()`` clock). Call where the
    worker sets ``_WORKER_READY = False`` (before the heartbeat thread starts) and store the result in the
    module's ``_BOOT_DEADLINE``; pass it to :func:`shm_heartbeat_allowed`. Keeps ``time`` + the constant out of
    every worker module.
    """
    return time.monotonic() + BOOT_HEARTBEAT_GRACE_S


def shm_heartbeat_allowed(worker_ready: bool,
                          boot_deadline: Optional[float]) -> bool:
    """Return True if the worker should emit its SHM heartbeat right now."""
    if worker_ready:
        return True
    return boot_deadline is not None and time.monotonic() < boot_deadline
