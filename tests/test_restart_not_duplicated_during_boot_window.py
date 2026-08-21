"""Falsifier: one restart request must not become two restarts.

THE INCIDENT (T1, 2026-08-21). A single admin `restart-module/backup?spawn=true`
produced TWO restarts:

    14:57:29 [Guardian]   Stopping module 'backup' (reason: restart:admin API request)
    14:58:06 [Guardian]   Started  module 'backup' (pid=429227)
    14:58:06 [Supervisor] Module 'backup' fault=shm_pid_dead
                          (shm_state=running pid=413596 hb_age=14.7s) — requesting restart
    14:58:07 [Guardian]   Stopping module 'backup' (reason: restart:shm_pid_dead)
    14:58:37 [Guardian]   Started  module 'backup' (pid=430066)

WHY THE EXISTING GUARDS ALL MISS IT. Three suppressions already exist and none
covers this window:

  * `info.reload_in_flight` (orchestrator/core.py) is set around stop→start and
    cleared in a `finally` **when `start()` returns** — i.e. the instant the new
    process is spawned, not when it is up. The fault fired in that same second.
  * `_restarts_in_flight` clears on the same boundary.
  * The supervisor's stale-slot guard skips only on a pid MISMATCH
    (`spid != _expected_pid`). Here both held 413596: the SHM slot still had the
    old pid because the new worker had not written its slot yet, and the
    supervisor's `info.pid` still had the old pid because it updates only on a
    `MODULE_READY` bus event. **Both stale, therefore equal, therefore policed.**
    The guard is blind exactly when it is needed.

And `reload_in_flight` cannot be the fix: the Supervisor runs in `guardian_hcl`
against its OWN metadata-only Orchestrator (`scripts/guardian_hcl.py:282`), the
flag lives on `titan_hcl`'s ModuleInfo, and it is never published on the bus. It
can only ever work in a single-process test — which is precisely what
`test_v3_core.py` does (`Supervisor(g.bus, g)`, one object). A test that builds
both from the same object can never catch this.

THE FIX, where the information actually is: `titan_hcl` knows it just spawned
the process. A module still in STARTING has a boot in flight, so a restart
request for it is a duplicate. Bounded by the probe-wait timeout so a genuinely
stuck boot stays restartable — fail closed.

WHY IT MATTERS BEYOND ONE EXTRA RESTART: the budget is `max_restarts=5/600s`,
after which the module is DISABLED. At two restarts per request an operator has
**2 real restarts, not 5** — on the mechanism the deploy ladder recommends as
the *light* option.
"""
from __future__ import annotations

import time

import pytest

from titan_hcl.bus import DivineBus
from titan_hcl.orchestrator import ModuleSpec, ModuleState, Orchestrator


def _dummy_entry(*_a, **_kw) -> None:
    pass


def _orch() -> Orchestrator:
    o = Orchestrator(DivineBus(), config={
        "boot_stagger_delay_s": 0.0,
        "probe_wait_timeout_s": 30.0,
        "phase_11_pipeline_enabled": True,
    })
    o.register(ModuleSpec(name="m", entry_fn=_dummy_entry, layer="L2"))
    return o


def _no_real_spawn(o: Orchestrator) -> list:
    """Record restart() calls instead of spawning a real process."""
    calls: list = []
    o.restart = lambda name, reason="requested": (calls.append((name, reason)) or True)
    return calls


def test_restart_request_is_dropped_while_the_new_process_is_still_booting():
    """THE FALSIFIER — the exact production sequence, at the decision point."""
    o = _orch()
    calls = _no_real_spawn(o)
    info = o._modules["m"]

    # State immediately after start() returns: spawned, not yet RUNNING.
    info.state = ModuleState.STARTING
    info.start_time = time.time()
    info.pid = 429227

    fut = o.restart_async("m", reason="shm_pid_dead")

    assert fut is None, (
        "a restart was accepted while the module's freshly-spawned process was "
        "still booting — this is the spurious second restart of 2026-08-21, and "
        "it costs a second of the 5/600s budget before DISABLED")
    time.sleep(0.2)
    assert calls == [], f"restart() ran anyway: {calls}"


def test_the_suppression_is_bounded_so_a_stuck_boot_stays_restartable():
    """FAIL CLOSED. A module wedged in STARTING forever must NOT become
    permanently unrestartable — that would trade a flap for a hang."""
    o = _orch()
    calls = _no_real_spawn(o)
    info = o._modules["m"]
    info.state = ModuleState.STARTING
    info.start_time = time.time() - 3600.0        # boot began an hour ago
    info.pid = 429227

    fut = o.restart_async("m", reason="shm_pid_dead")
    assert fut is not None, (
        "a module stuck in STARTING for an hour was refused a restart — the "
        "suppression must be bounded by the probe-wait timeout")
    fut.result(timeout=10)
    assert calls, "restart() never ran for the stuck module"


@pytest.mark.parametrize("state", [ModuleState.RUNNING, ModuleState.CRASHED])
def test_a_module_that_is_not_mid_boot_is_still_restartable(state):
    """COUNTERWEIGHT — over-suppressing is worse than the bug. A real fault on
    a RUNNING or CRASHED module must still restart it."""
    o = _orch()
    calls = _no_real_spawn(o)
    info = o._modules["m"]
    info.state = state
    info.start_time = time.time()                 # recent, but not STARTING
    info.pid = 429227

    fut = o.restart_async("m", reason="shm_pid_dead")
    assert fut is not None, f"a {state} module was refused a restart"
    fut.result(timeout=10)
    assert calls, f"restart() never ran for a {state} module"


def test_the_existing_suppressions_still_hold():
    """Don't regress the two guards that were already there."""
    o = _orch()
    _no_real_spawn(o)
    info = o._modules["m"]
    info.state = ModuleState.RUNNING
    info.reload_in_flight = True
    assert o.restart_async("m", reason="x") is None
    info.reload_in_flight = False

    o._restarts_in_flight.add("m")
    assert o.restart_async("m", reason="x") is None
    o._restarts_in_flight.discard("m")


def test_the_product_routes_restart_requests_through_restart_async():
    """WIRING TEST (RULE 2) — the suppression is in `restart_async`, so it is
    worthless if MODULE_RESTART_REQUEST reaches `restart()` directly."""
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "scripts" / "titan_hcl.py").read_text()
    assert "restart_async(" in src, (
        "scripts/titan_hcl.py no longer calls restart_async — the "
        "MODULE_RESTART_REQUEST path bypasses every duplicate-suppression guard")
