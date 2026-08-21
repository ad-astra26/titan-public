"""Falsifier: a worker must OUTLIVE the thread that happened to spawn it.

THE INCIDENT (T1, 2026-08-21 boot) — the "Phase-B cascade".

    10:01:45 [Orchestrator] Phase B complete in 352.1s — 32/35 OPTIONAL_POST_BOOT
                            modules RUNNING; publishing fleet_optional_ready
    10:01:45 [social_worker]         Module 'social_worker' interrupted
    10:01:45 [meditation]            KeyboardInterrupt — exiting
    10:01:46 ... 33 modules log "process exiting" ...
    10:02:35 [Supervisor] Module 'reflex' [L3] fault=shm_pid_dead
                          (shm_state=running pid=168373 hb_age=53.7s) — requesting restart
    ... x33, ONE sweep, exactly one fault each ...

Three hypotheses were raised and all three were DISPROVED (heartbeat-timeout
starvation; boot-grace expiry; unknown-registry-pid). The supervisor was right
the whole time: those pids really were dead. What killed them:

  1. Phase B runs on a *daemon thread* (`orchestrator/core.py`, thread
     "orchestrator-phase-b") — Phase A runs on the main thread.
  2. That thread calls `proc.start()` for all 33 OPTIONAL_POST_BOOT modules,
     so the Linux `real_parent` of each child is *that thread*.
  3. Each child arms `prctl(PR_SET_PDEATHSIG, SIGTERM)`
     (`core/worker_lifecycle.py`).
  4. **PR_SET_PDEATHSIG fires when the parent THREAD exits — not when the
     parent PROCESS exits.** (prctl(2) BUGS: "the parent ... is the thread
     that created this process".)
  5. `_run_phase_b` returns → the thread dies → the kernel delivers SIGTERM to
     all 33 children at once → their floor handler
     (`core/worker_shutdown.py`) converts it to KeyboardInterrupt → clean
     "interrupted"/"process exiting" exits with no crash log.

This directly violates the specced semantics, which are process-scoped:
  * INV-PROC-6 (`SPEC_restart_matrix.md`): workers are "PR_SET_PDEATHSIG-armed
    to their parent"; the cascade is described for `kill -9 titan_hcl`.
  * `SPEC_restart_matrix.md` §11.C(1): "children automatically die when parent
    dies".
  * `SPEC_titan_architecture.md` supervision table row 7: "parent died
    (PDEATHSIG)".
The parent never died. The SPEC is right; the code was wrong.
"""
from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import signal
import sys
import threading
import time

import pytest


# ---------------------------------------------------------------- mechanism --
def _pdeathsig_child(ready_path: str = "") -> None:
    """A minimal stand-in for a worker: arm PDEATHSIG, convert SIGTERM the way
    `worker_shutdown` does, and exit 17 so the parent can tell what killed it.

    Touches `ready_path` AFTER arming, so the spawner can wait on a fact rather
    than sleep a guessed interval. The original version slept 1.5s and flaked on
    a loaded box: if the thread exits before the child reaches prctl(), no
    signal is ever armed and the test reports the opposite of the truth.
    """
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0)

    def _floor(_signum, _frame):
        sys.exit(17)

    signal.signal(signal.SIGTERM, _floor)
    if ready_path:
        open(ready_path, "w").close()
    time.sleep(30)


def _await_ready(path, timeout_s: float = 30.0) -> None:
    """Block until the child has ARMED PDEATHSIG. The whole experiment is
    invalid if the parent thread exits first."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.05)
    raise AssertionError(f"child never armed PDEATHSIG within {timeout_s}s")


def test_pdeathsig_fires_when_the_spawning_THREAD_exits(tmp_path):
    """THE MECHANISM, reproduced from first principles.

    This is the Linux semantic the whole incident rests on. It is asserted
    directly (rather than cited from a man page) so that if a future kernel or
    libc ever changed it, this test — not a 3am production cascade — is what
    tells us.
    """
    ctx = mp.get_context("spawn")
    ready = tmp_path / "armed"
    box: dict[str, mp.process.BaseProcess] = {}

    def spawner() -> None:
        p = ctx.Process(target=_pdeathsig_child, args=(str(ready),))
        p.start()
        box["p"] = p
        _await_ready(ready)      # armed — not "probably armed by now"

    t = threading.Thread(target=spawner, name="transient-spawner", daemon=True)
    t.start()
    t.join()                      # the THREAD exits; this PROCESS lives on

    p = box["p"]
    p.join(timeout=8)
    try:
        assert p.exitcode == 17, (
            f"expected the child to be SIGTERM'd by PDEATHSIG on thread exit "
            f"(exitcode 17), got exitcode={p.exitcode} alive={p.is_alive()}. "
            "If this now passes-through alive, PR_SET_PDEATHSIG has become "
            "process-scoped and the Phase-B cascade class is gone.")
    finally:
        if p.is_alive():
            p.kill()
            p.join(timeout=5)


# ------------------------------------------------------------------ the fix --
def test_spawn_owner_thread_outlives_every_caller(tmp_path):
    """The fix's core property: the spawning thread must never be transient.

    `spawn_owner.run_on_owner()` executes the spawn on a single, process-
    lifetime thread, so the child's `real_parent` is a thread that only dies
    when the process does — which is exactly what INV-PROC-6 specifies.
    """
    from titan_hcl.core.spawn_owner import owner_thread_alive, run_on_owner

    ctx = mp.get_context("spawn")
    ready = tmp_path / "armed"
    box: dict[str, mp.process.BaseProcess] = {}

    def spawner() -> None:
        def _do() -> mp.process.BaseProcess:
            p = ctx.Process(target=_pdeathsig_child, args=(str(ready),))
            p.start()
            return p

        box["p"] = run_on_owner(_do)
        _await_ready(ready)

    t = threading.Thread(target=spawner, name="transient-spawner", daemon=True)
    t.start()
    t.join()                      # the caller thread is gone...

    p = box["p"]
    try:
        p.join(timeout=4)         # ...the child must NOT have been signalled
        assert p.is_alive(), (
            f"the child died (exitcode={p.exitcode}) after the CALLING thread "
            "exited — run_on_owner did not move the spawn onto the owner "
            "thread, so PDEATHSIG is still armed against a transient thread. "
            "This is the Phase-B cascade, reintroduced.")
        assert owner_thread_alive()
    finally:
        p.kill()
        p.join(timeout=5)


def test_run_on_owner_propagates_the_return_value_and_exceptions():
    """It is a transparent call-shim: spawn failures must still reach the
    orchestrator's `except Exception` (which sets state=CRASHED), not vanish
    on a background thread."""
    from titan_hcl.core.spawn_owner import run_on_owner

    assert run_on_owner(lambda: 42) == 42

    class _Boom(RuntimeError):
        pass

    def _raise():
        raise _Boom("spawn failed")

    with pytest.raises(_Boom, match="spawn failed"):
        run_on_owner(_raise)


def test_run_on_owner_is_reentrant_from_the_owner_itself():
    """Deadlock guard: if code already running ON the owner thread calls
    run_on_owner (a restart triggered from within a spawn), it must execute
    inline rather than block forever waiting for itself."""
    from titan_hcl.core.spawn_owner import run_on_owner

    def _outer():
        return run_on_owner(lambda: "inner-ok")

    assert run_on_owner(_outer) == "inner-ok"


# --------------------------------------------------------------- the wiring --
def test_orchestrator_spawn_site_routes_through_the_owner():
    """WIRING TEST (RULE 2) — the PRODUCT must use it.

    Everything above can pass while `orchestrator/core.py` still calls
    `proc.start()` inline on whatever thread it happens to be on. This asserts
    the single spawn chokepoint routes through the owner; delete that routing
    and this goes RED.
    """
    import pathlib
    import re

    src = (pathlib.Path(__file__).resolve().parents[1]
           / "titan_hcl" / "orchestrator" / "core.py").read_text()

    assert "spawn_owner" in src, (
        "orchestrator/core.py no longer imports spawn_owner — worker spawns "
        "are back on an arbitrary caller thread (Phase-B cascade class)")

    bare = [m.start() for m in re.finditer(r"^\s*proc\.start\(\)\s*$",
                                           src, re.M)]
    assert not bare, (
        f"found {len(bare)} bare `proc.start()` call(s) in orchestrator/core.py "
        "— every worker spawn must go through run_on_owner() so PDEATHSIG is "
        "armed against the process-lifetime owner thread, not the caller")


def test_phase_b_thread_is_still_the_shape_that_motivated_this():
    """Documents WHY the fix is needed where it is.

    If Phase B ever stops running on a transient thread this test should be
    updated deliberately — not silently, because the fix would then look like
    dead code to a future reader and be a candidate for deletion.
    """
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[1]
           / "titan_hcl" / "orchestrator" / "core.py").read_text()
    assert 'name="orchestrator-phase-b"' in src, (
        "the Phase-B daemon thread is gone — re-check whether run_on_owner is "
        "still load-bearing before removing it (other transient spawn callers "
        "may still exist: restart_async's executor, admin restart-module)")
