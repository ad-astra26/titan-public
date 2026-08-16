"""Shared boot-grace heartbeat gate (BUG-BOOT-HEARTBEAT-SUPPRESSION-FALSE-CRASH).

A worker's SHM heartbeat (``ModuleStateWriter.heartbeat()``) must keep its slot
fresh DURING boot, not just after readiness — otherwise a slow boot under a
guardian restart cascade emits no SHM heartbeat → the slot goes stale →
guardian's ``* → CRASHED`` proxy (SPEC §11.I.2 "dead via PID + last_heartbeat
staleness") false-fires ``shm_pid_dead`` and kills an alive-but-booting worker.
This was the ~3 h T1 mainnet synthesis outage + the 90 ``shm_pid_dead``/min
cascade (2026-06-04); synthesis_worker was the prototype fix.

``heartbeat()`` PRESERVES the slot state (§11.I.5), so emitting it during boot is
safe: the slot stays ``starting``/``booted`` and readiness stays probe-gated
(state → running only via the recv-loop ``MODULE_PROBE_REQUEST`` handler). Past
the boot-grace window a still-not-ready worker stops heartbeating, so a genuinely
stuck boot is still caught by EMPTY/CRASHED supervision — no hidden hang.

Uniform rollout contract (one shared decision instead of 30+ hand-copied gates):
each worker keeps its module-level ``_WORKER_READY`` flag and adds a sibling
``_BOOT_DEADLINE`` (a ``time.monotonic()`` timestamp) set to
``time.monotonic() + BOOT_HEARTBEAT_GRACE_S`` at the same point it sets
``_WORKER_READY = False`` (i.e. before the heartbeat thread starts), then gates
its SHM ``heartbeat()`` on ``shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE)``.
``_BOOT_DEADLINE=None`` degrades to the old readiness-only gate (a safe no-op).
"""
from __future__ import annotations

import time
from typing import Optional

# Max wall-clock a worker may emit its SHM heartbeat during boot before it must
# be READY. Generous enough for a heavy cold boot under a cascade, short enough
# that a genuinely stuck boot still falls into CRASHED supervision afterwards.
#
# 300.0 → 600.0 (2026-08-16). The original 300 s was set 2026-06-04 and never
# moved, while the datasets it has to load kept growing (8,592 engrams / 3,035
# items on T1 today). Boot had drifted to ~300 s — i.e. EXACTLY the grace — so
# the cascade was near-guaranteed on every restart. Measured on T1 2026-08-16:
#
#   16:44:14  titan-t1.service Started
#   16:47:07  "Phase A: 8/12 MANDATORY RUNNING"   (still booting at 3 min)
#   16:49:14  grace expires -> not-yet-READY workers STOP heartbeating
#   16:50:23  99 shm_pid_dead in one minute; EVERY module respawned at 16:50:23-24
#
# So every restart effectively booted twice, and the respawn wave then saturated
# an already swap-thrashing box. 600 s gives ~2x headroom over the observed boot
# while still catching a genuinely stuck boot inside ten minutes.
#
# ⚠️ This is a CEILING, not a fix for slow boot. If boot time approaches 600 s,
# raising this again is the wrong move — find why boot got slower.
BOOT_HEARTBEAT_GRACE_S: float = 600.0


def boot_deadline_from_now() -> float:
    """A boot-grace deadline ``BOOT_HEARTBEAT_GRACE_S`` seconds from now
    (``time.monotonic()`` clock). Call where the worker sets
    ``_WORKER_READY = False`` (before the heartbeat thread starts) and store the
    result in the module's ``_BOOT_DEADLINE``; pass it to
    :func:`shm_heartbeat_allowed`. Keeps ``time`` + the constant out of every
    worker module.
    """
    return time.monotonic() + BOOT_HEARTBEAT_GRACE_S


def shm_heartbeat_allowed(worker_ready: bool,
                          boot_deadline: Optional[float]) -> bool:
    """Return True if the worker should emit its SHM heartbeat right now.

    Emit once READY (steady state) OR during boot while still within the
    boot-grace window (``boot_deadline``, a ``time.monotonic()`` timestamp set
    when the heartbeat thread starts). ``boot_deadline=None`` → no grace
    (degrades to the old readiness-only gate; a safe no-op).
    """
    if worker_ready:
        return True
    return boot_deadline is not None and time.monotonic() < boot_deadline
