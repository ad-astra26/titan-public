"""Every worker process is spawned by ONE process-lifetime thread.

**The defect this closes — the Phase-B cascade (T1, 2026-08-21).**

`prctl(PR_SET_PDEATHSIG)` does not mean what almost everyone reads it to mean.
From ``prctl(2)``, BUGS:

    The "parent" in this case is considered to be the *thread* that created
    this process. In other words, the signal will be sent when that thread
    terminates ... rather than after all of the threads in the parent process
    terminate.

So a child armed with `PR_SET_PDEATHSIG` dies when **the thread that spawned
it** exits — even though its parent process is alive, healthy, and serving.

Titan spawns Phase A (MANDATORY) on the main thread, which never exits, so
those modules are safe by accident. Phase B (OPTIONAL_POST_BOOT) runs on a
*daemon thread* (`orchestrator/core.py`, thread ``orchestrator-phase-b``).
When `_run_phase_b` returned, that thread died and the kernel delivered
SIGTERM to all 33 modules it had spawned, simultaneously::

    10:01:45 [Orchestrator] Phase B complete in 352.1s — 32/35 OPTIONAL_POST_BOOT
                            modules RUNNING; publishing fleet_optional_ready
    10:01:45 [social_worker] Module 'social_worker' interrupted
    10:01:45 [meditation]    KeyboardInterrupt — exiting
    10:02:35 [Supervisor] Module 'reflex' [L3] fault=shm_pid_dead ... x33

Because each worker's floor handler converts SIGTERM to `KeyboardInterrupt`
(`core/worker_shutdown.py`), the deaths logged as clean, graceful exits — no
crash, no traceback — and the only visible symptom was the supervisor
correctly reporting 33 dead pids ~50s later. Three separate hypotheses were
raised against the *supervisor* before the real mechanism was traced; the
supervisor had been right every time.

**This restores the specced behaviour rather than changing it.** The SPEC has
always described process-scoped lifetime tying:

* INV-PROC-6 (`SPEC_restart_matrix.md`) — workers are "``PR_SET_PDEATHSIG``-armed
  to their parent"; the cascade is specified for ``kill -9 titan_hcl``.
* `SPEC_restart_matrix.md` §11.C(1) — "children automatically die **when parent
  dies**".
* `SPEC_titan_architecture.md` supervision table, row 7 — "**parent died**
  (PDEATHSIG)".
* `SPEC_titan_architecture.md` §18.4 — "PDEATHSIG ... fires only on kernel
  *exit*".

**Why an owner thread and not "keep the Phase-B thread alive".** Pinning that
one thread would fix this incident and leave the *class* wide open: any future
background spawn — a restart from a pool thread, an admin `restart-module`
handler, a new boot phase — reintroduces it, and the failure is invisible
(clean exits, correct-looking supervisor faults, ~50s of delay between cause
and symptom). Routing the single spawn chokepoint through a thread that lives
as long as the process makes the parent-thread and the parent-process the same
lifetime, so the specced semantics hold no matter who calls `start()`.

Deliberately synchronous: `run_on_owner` blocks and returns/raises exactly like
a direct call, so the orchestrator's existing `try/except` around the spawn
still sets `state=CRASHED` on failure. It changes *which thread* runs the
spawn, and nothing else.
"""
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
    """Run submitted callables forever.

    This loop has NO exit path on purpose. It is the whole mechanism: the
    thread must outlive every process it spawns, and it is a daemon thread so
    it never holds up interpreter shutdown.
    """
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
    """Execute `fn` on the process-lifetime owner thread; return/raise as it does.

    Use this for anything that creates a child process which arms
    `PR_SET_PDEATHSIG`. Calling it from the owner thread itself runs `fn`
    inline — a spawn triggered from within another spawn must not deadlock
    waiting on the thread it is already running on.
    """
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
    """A forked child inherits no threads — drop the stale handle so the next
    `run_on_owner` lazily starts a fresh owner in this process."""
    global _owner
    _owner = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)
