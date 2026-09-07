"""Falsifier: one restart request must not become two restarts."""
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
        "a restart was accepted while the module's freshly-spawned process was still booting")
    time.sleep(0.2)
    assert calls == [], f"restart() ran anyway: {calls}"


def test_the_suppression_is_bounded_so_a_stuck_boot_stays_restartable():
    """FAIL CLOSED. A module wedged in STARTING forever must NOT become permanently unrestartable — that would trade
    a flap for a hang.
    """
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
    """COUNTERWEIGHT — over-suppressing is worse than the bug. A real fault on a RUNNING or CRASHED module must still
    restart it.
    """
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
    """WIRING TEST (RULE 2) — the suppression is in `restart_async`, so it is worthless if MODULE_RESTART_REQUEST
    reaches `restart()` directly.
    """
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "scripts" / "titan_hcl.py").read_text()
    assert "restart_async(" in src, (
        "scripts/titan_hcl.py no longer calls restart_async — the "
        "MODULE_RESTART_REQUEST path bypasses every duplicate-suppression guard")
