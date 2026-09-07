"""Unit tests for per-module hot-reload"""
from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import MagicMock

import pytest

from titan_hcl import bus
from titan_hcl.bus import (
    BUS_WORKER_ADOPT_REQUEST,
    DivineBus,
    MODULE_RELOAD_ACK,
    MODULE_RELOAD_REQUEST,
    make_msg,
)
from titan_hcl.supervisor import Supervisor
from titan_hcl.guardian_hcl import (
    Guardian,
    ModuleInfo,
    ModuleSpec,
    ModuleState,
    ReloadState,
)


def _spec(name: str) -> ModuleSpec:
    return ModuleSpec(
        name=name, layer="L3", entry_fn=lambda *a, **kw: None,
        autostart=False, restart_on_crash=True,
    )


def _make_guardian_with_running_module(name: str = "fake_worker"):
    """Build a Guardian + registered module in artificial RUNNING state (no real subprocess). Returns (guardian,
    info).
    """
    g = Guardian(DivineBus())
    g.register(_spec(name))
    info = g._modules[name]
    info.state = ModuleState.RUNNING
    info.pid = 99999  # synthetic
    info.process = MagicMock()
    info.process.is_alive.return_value = True
    info.last_heartbeat = time.time()
    return g, info


# ── Validation (Step 1) — async public API ───────────────────────────────


def test_reload_unknown_module_returns_failed():
    g = Guardian(DivineBus())
    result = asyncio.run(g.reload_module("does_not_exist"))
    assert result["status"] == "failed"
    assert result["reason"] == "unknown_module"
    assert result["module_name"] == "does_not_exist"
    assert "swap_id" in result
    assert isinstance(result["total_elapsed_ms"], int)
    g.stop_all()


def test_reload_not_running_returns_failed():
    g = Guardian(DivineBus())
    g.register(_spec("not_yet_started"))
    # state is STOPPED by default
    result = asyncio.run(g.reload_module("not_yet_started"))
    assert result["status"] == "failed"
    assert result["reason"].startswith("not_running:state=")
    g.stop_all()


def test_reload_in_flight_returns_failed_with_reload_in_flight_reason():
    g, info = _make_guardian_with_running_module()
    # Simulate an in-flight reload already registered
    g._reloads_in_flight["fake_worker"] = ReloadState(
        swap_id="existing", module_name="fake_worker",
        old_pid=99999, new_module_path=None, started_ts=time.time(),
    )
    info.reload_in_flight = True

    result = asyncio.run(g.reload_module("fake_worker"))
    assert result["status"] == "failed"
    assert result["reason"] == "reload_in_flight"
    g.stop_all()


def test_reload_signature_matches_rfp_phase_b_44():
    """signature: async def reload_module(self, module_name, new_module_path=None, timeout_s=30.0) -> dict."""
    import inspect
    sig = inspect.signature(Guardian.reload_module)
    params = list(sig.parameters.keys())
    assert params == ["self", "module_name", "new_module_path", "timeout_s"]
    assert sig.parameters["new_module_path"].default is None
    assert sig.parameters["timeout_s"].default == 30.0
    assert asyncio.iscoroutinefunction(Guardian.reload_module)




def test_restart_async_returns_none_during_reload_in_flight():
    """restart_async is skipped when info.reload_in_flight."""
    g, info = _make_guardian_with_running_module()
    info.reload_in_flight = True
    # Mock restart to fail loud if called
    g.restart = MagicMock(side_effect=AssertionError("restart called!"))

    fut = g.restart_async("fake_worker", reason="heartbeat_timeout")
    assert fut is None
    g.restart.assert_not_called()
    g.stop_all()


def test_restart_async_works_when_reload_not_in_flight():
    """Sanity baseline — without reload_in_flight, restart_async works."""
    g, info = _make_guardian_with_running_module()
    g.restart = MagicMock(return_value=True)

    fut = g.restart_async("fake_worker", reason="test")
    assert fut is not None
    fut.result(timeout=2.0)
    g.stop_all()


def test_monitor_tick_skips_dead_process_restart_during_reload():
    """monitor_tick MUST skip restart paths while reload_in_flight=True even if process appears dead."""
    g, info = _make_guardian_with_running_module()
    info.reload_in_flight = True
    info.process.is_alive.return_value = False  # process "died"

    # Mock restart_async to detect any unwanted invocation
    g.restart_async = MagicMock()

    Supervisor(g.bus, g).monitor_tick()
    g.restart_async.assert_not_called(), (
        "monitor_tick must NOT issue restart for reload-in-flight module"
    )
    g.stop_all()


def test_monitor_tick_skips_heartbeat_timeout_restart_during_reload():
    g, info = _make_guardian_with_running_module()
    info.reload_in_flight = True
    # Make heartbeat ancient — would normally trigger restart
    info.last_heartbeat = time.time() - 999.0
    g.restart_async = MagicMock()

    Supervisor(g.bus, g).monitor_tick()
    g.restart_async.assert_not_called()
    g.stop_all()


def test_monitor_tick_skips_stale_old_pid_slot():
    """monitor_tick MUST NOT restart when the SHM slot holds a STALE old (dead) pid that ≠ info.pid (the expected
    current pid).
    """
    import os
    from titan_hcl.core.module_state import BootPriority, ModuleStateEntry
    g, info = _make_guardian_with_running_module()
    info.pid = os.getpid()  # the CURRENT expected process is THIS (alive) pid

    class _FakeBank:
        def read(self, _n):
            return ModuleStateEntry(
                name="fake_worker", layer="L2",
                boot_priority=BootPriority.MANDATORY,
                state="running", pid=999999)  # STALE old dead pid (≠ info.pid)
    g._module_state_reader_bank = _FakeBank()

    sup = Supervisor(g.bus, g)
    sup.publish_module_restart_request = MagicMock()
    sup.monitor_tick()
    sup.publish_module_restart_request.assert_not_called(), (
        "stale old-pid slot must NOT trigger a restart (else restart-module flaps)")
    g.stop_all()


def test_monitor_tick_restarts_dead_current_pid():
    """Inverse — a genuinely dead CURRENT pid (slot pid == info.pid) MUST still fault → restart. The stale-slot guard
    must not mask real deaths.
    """
    from titan_hcl.core.module_state import BootPriority, ModuleStateEntry
    g, info = _make_guardian_with_running_module()
    info.pid = 999999  # the expected current process is dead

    class _FakeBank:
        def read(self, _n):
            return ModuleStateEntry(
                name="fake_worker", layer="L2",
                boot_priority=BootPriority.MANDATORY,
                state="running", pid=999999)  # slot == info.pid AND dead → fault
    g._module_state_reader_bank = _FakeBank()

    sup = Supervisor(g.bus, g)
    sup.publish_module_restart_request = MagicMock()
    sup.monitor_tick()
    sup.publish_module_restart_request.assert_called_once()
    g.stop_all()


# ── Message routing into in-flight reload queues ─────────────────────────


def test_reload_completion_detects_running_via_shm_slot():
    """reload completion reads the NEW worker's `module_<name>_state.bin` SHM slot for state=running — the
    MODULE_READY bus broadcast (and the `ready_q` it used to feed) were DELETED. `_wait_for_module_running` drives
    probe-new + mirrors RUNNING into ModuleInfo.
    """
    g, info = _make_guardian_with_running_module()
    info.state = ModuleState.STARTING  # post-Step-7 atomic-swap state
    info.ready_time = 0.0

    class _RunningEntry:
        state = "running"

    class _FakeReaderBank:
        def read(self, name):
            return _RunningEntry()

    # Inject a fake SHM reader bank reporting the NEW slot as running
    # (bypasses /dev/shm provisioning in the unit fixture).
    g._module_state_reader_bank = _FakeReaderBank()

    assert g._wait_for_module_running("fake_worker", timeout_s=1.0) is True
    # SHM truth is mirrored into the in-process ModuleInfo with no bus event.
    assert info.state == ModuleState.RUNNING
    assert info.ready_time > 0.0
    g.stop_all()


def test_adoption_request_routed_to_in_flight_adoption_queue_when_pid_matches():
    g, info = _make_guardian_with_running_module()
    rs = ReloadState(
        swap_id="sw1", module_name="fake_worker",
        old_pid=99999, new_module_path=None, started_ts=time.time(),
    )
    rs.new_pid = 88888
    g._reloads_in_flight["fake_worker"] = rs
    info.reload_in_flight = True

    g.bus.publish(make_msg(
        BUS_WORKER_ADOPT_REQUEST, "fake_worker", "guardian", {
            "name": "fake_worker", "pid": 88888,
            "start_method": "spawn", "boot_ts": time.time(),
        },
        rid="req-1",
    ))
    g._process_guardian_messages()

    msg = rs.adoption_q.get(timeout=1.0)
    assert msg["type"] == BUS_WORKER_ADOPT_REQUEST
    assert msg["payload"]["pid"] == 88888
    g.stop_all()


def test_adoption_request_routes_by_name_when_pid_mismatches():
    """Defensive pid validation now lives in the orchestrator's adoption_q drain loop (step 4 of
    _reload_module_sync).
    """
    g, info = _make_guardian_with_running_module()
    rs = ReloadState(
        swap_id="sw1", module_name="fake_worker",
        old_pid=99999, new_module_path=None, started_ts=time.time(),
    )
    rs.new_pid = 88888
    g._reloads_in_flight["fake_worker"] = rs

    # adopt_worker MUST NOT be called when name matches an in-flight reload
    g.adopt_worker = MagicMock(side_effect=AssertionError("must not run"))

    g.bus.publish(make_msg(
        BUS_WORKER_ADOPT_REQUEST, "fake_worker", "guardian", {
            "name": "fake_worker", "pid": 77777,  # pid mismatch — still routed
            "start_method": "spawn", "boot_ts": time.time(),
        },
        rid="req-2",
    ))
    g._process_guardian_messages()

    g.adopt_worker.assert_not_called()
    routed = rs.adoption_q.get(timeout=1.0)
    assert routed["payload"]["pid"] == 77777, (
        "frame routed verbatim — orchestrator validates pid on pickup"
    )
    g.stop_all()


def test_adoption_request_falls_through_when_name_not_in_flight():
    """When a worker by the same name is NOT in reload-in-flight, BUS_WORKER_ADOPT_REQUEST falls through to the
    cross-kernel adopt_worker() path ( shadow-swap behavior, unchanged).
    """
    g, info = _make_guardian_with_running_module()
    # NOTE: no entry in _reloads_in_flight for "fake_worker"
    g.adopt_worker = MagicMock(return_value=False)

    g.bus.publish(make_msg(
        BUS_WORKER_ADOPT_REQUEST, "fake_worker", "guardian", {
            "name": "fake_worker", "pid": 77777,
            "start_method": "spawn", "boot_ts": time.time(),
        },
        rid="req-3",
    ))
    g._process_guardian_messages()

    g.adopt_worker.assert_called_once_with("fake_worker", 77777)
    g.stop_all()


# ── _dispatch_reload_request from MODULE_RELOAD_REQUEST ──────────────────


def test_dispatch_reload_request_malformed_writes_failed_status():
    """a malformed MODULE_RELOAD_REQUEST writes a `failed` status to reload_status.bin SHM (no spawn) and publishes
    NO bus ACK.
    """
    from titan_hcl.core.reload_status import ReloadStatusReader
    from titan_hcl.core.state_registry import resolve_titan_id

    g = Guardian(DivineBus())
    # No dst="all" MODULE_RELOAD_ACK must ever be published (deleted path).
    ack_q = g.bus.subscribe("test_observer", types=[MODULE_RELOAD_ACK])

    g._dispatch_reload_request(make_msg(
        MODULE_RELOAD_REQUEST, "maker_cli", "guardian", {
            # missing module_name → malformed
            "swap_id": "abc-123",
        }
    ))

    # The malformed branch writes synchronously (no executor submit).
    reader = ReloadStatusReader(titan_id=resolve_titan_id())
    entry = reader.read_swap("", "abc-123")  # module_name normalizes to ""
    reader.close()
    assert entry is not None, "expected a reload_status entry for malformed dispatch"
    assert entry.status == "failed"
    assert entry.reason == "malformed_request"

    # Assert the deleted bus path is truly gone.
    bus_acks = []
    for _ in range(3):
        bus_acks.extend(g.bus.drain(ack_q, max_msgs=10))
        time.sleep(0.02)
    assert not any(m.get("type") == MODULE_RELOAD_ACK for m in bus_acks), (
        "MODULE_RELOAD_ACK must NOT be published — reload status is SHM-only"
    )
    g.stop_all()


# ── reload status SHM entry shape (replaces the bus ACK) ─────


def test_write_reload_status_shm_entry_shape_and_no_bus_ack():
    """_write_reload_status writes a entry to reload_status.bin SHM (new_pid/old_pid) and publishes NO bus ACK."""
    from titan_hcl.core.reload_status import ReloadStatusReader
    from titan_hcl.core.state_registry import resolve_titan_id

    g = Guardian(DivineBus())
    observer = g.bus.subscribe("observer", types=[MODULE_RELOAD_ACK])
    started = time.time()
    g._write_reload_status(
        swap_id="abc-999",
        module_name="m",
        status="spawning",
        reason=None,
        started_ts=started,
    )

    reader = ReloadStatusReader(titan_id=resolve_titan_id())
    entry = reader.read_swap("m", "abc-999")
    reader.close()
    assert entry is not None
    assert entry.swap_id == "abc-999"
    assert entry.module_name == "m"
    assert entry.status == "spawning"
    assert entry.reason is None
    assert isinstance(entry.total_elapsed_ms, int)
    assert entry.total_elapsed_ms >= 0
    assert not entry.is_terminal  # spawning is intermediate, not terminal

    # The deleted dst="all" bus broadcast must NOT fire.
    msgs = []
    for _ in range(3):
        msgs.extend(g.bus.drain(observer, max_msgs=10))
        time.sleep(0.02)
    assert not any(m.get("type") == MODULE_RELOAD_ACK for m in msgs), (
        "MODULE_RELOAD_ACK must NOT be published — reload status is SHM-only"
    )
    g.stop_all()


def test_reload_result_helper_matches_ack_shape():
    """The dict returned by reload_module() mirrors the ACK payload."""
    started = time.time() - 0.5
    result = Guardian._reload_result(
        "swap-1", "modA", "rolled_back", "adoption:timeout", started
    )
    assert result == {
        "swap_id": "swap-1",
        "module_name": "modA",
        "status": "rolled_back",
        "reason": "adoption:timeout",
        "total_elapsed_ms": result["total_elapsed_ms"],
        "ts": result["ts"],
    }
    assert result["total_elapsed_ms"] >= 500  # 0.5s elapsed


# ── Reload constants exposed correctly ───────────────────────────────────


def test_reload_constants_loaded_from_phase_c_constants():
    from titan_hcl._phase_c_constants import (
        ADOPTION_TIMEOUT_S,
        MODULE_RELOAD_DEFAULT_TIMEOUT_S,
        MODULE_RELOAD_HAPPY_PATH_S,
    )
    assert MODULE_RELOAD_HAPPY_PATH_S == 10.0
    assert MODULE_RELOAD_DEFAULT_TIMEOUT_S == 30.0
    assert ADOPTION_TIMEOUT_S == 30.0


def test_module_reload_constants_in_bus():
    assert bus.MODULE_RELOAD_REQUEST == "MODULE_RELOAD_REQUEST"
    assert bus.MODULE_RELOAD_ACK == "MODULE_RELOAD_ACK"


def test_module_reload_ack_in_boot_buffered_types():
    """foresight: MODULE_RELOAD_ACK must be pre-listed in BOOT_BUFFERED_TYPES so an initiator subscription transient
    lapse doesn't lose the terminal status.
    """
    from titan_hcl.core.bus_socket import BOOT_BUFFERED_TYPES
    assert "MODULE_RELOAD_ACK" in BOOT_BUFFERED_TYPES


# ── Phase 2B routing-DOWN — ───────────────────────


def test_reload_step6_module_shutdown_includes_target_pid_and_swap_id():
    """Guardian's Step 6 MODULE_SHUTDOWN publish must carry payload.target_pid=old_pid + payload.swap_id=reload
    swap_id. This is the routing-key field that the worker-side bus recv filter checks.
    """
    from titan_hcl.guardian_hcl import Guardian
    import inspect
    src = inspect.getsource(Guardian._reload_module_sync)
    # The Step 6 publish must include both fields explicitly.
    assert '"target_pid": old_pid' in src, (
        "guardian._reload_module_sync Step 6 must set target_pid=old_pid in the MODULE_SHUTDOWN payload")
    assert '"swap_id": swap_id' in src, (
        "guardian._reload_module_sync Step 6 must set swap_id in the MODULE_SHUTDOWN payload")
    assert '"reason": "reload"' in src, (
        'guardian._reload_module_sync Step 6 reason must be "reload"')


def test_reload_step8_finalizes_state_running_after_module_ready():
    """Companion to — Guardian._reload_module_sync Step 8 must explicitly set info.state = ModuleState.RUNNING after
    the SHM `state=running` wait (`_wait_for_module_running`) returns True.
    """
    from titan_hcl.guardian_hcl import Guardian
    import inspect
    src = inspect.getsource(Guardian._reload_module_sync)
    assert "state finalized RUNNING" in src, (
        "guardian._reload_module_sync Step 8 must finalize info.state = ModuleState.RUNNING after successful "
        "ready_q.get to defend against the Step 7 atomic-swap-overwrites-RUNNING race")
    assert "info.state = ModuleState.RUNNING" in src, (
        "guardian._reload_module_sync must contain explicit state=RUNNING "
        "assignment in Step 8 post-ready path")


def test_dual_pid_name_aliased_subscription_only_target_receives_shutdown():
    """Integration test for — the bug scenario in production."""
    import os
    import unittest.mock as _mock
    from titan_hcl import bus as _bus
    from titan_hcl.core.bus_socket import BusSocketClient

    # Two clients sharing the same name (simulating the reload's dual-
    # pid window: NEW + OLD both subscribed as "knowledge").
    old_client = BusSocketClient(
        titan_id="testT", authkey=b"k" * 32, name="knowledge")
    new_client = BusSocketClient(
        titan_id="testT", authkey=b"k" * 32, name="knowledge")

    fake_old_pid = os.getpid()
    fake_new_pid = os.getpid() + 1

    # Guardian Step 6 publish: target_pid=old_pid.
    shutdown_frame = {
        "type": _bus.MODULE_SHUTDOWN,
        "src": "guardian",
        "dst": "knowledge",
        "payload": {
            "reason": "reload",
            "target_pid": fake_old_pid,
            "swap_id": "swap-integration-test",
        },
    }

    # OLD pid client → os.getpid() == target_pid → frame delivered.
    old_client._handle_inbound(shutdown_frame)
    with old_client._inbound_lock:
        old_types = [m.get("type") for m in old_client._inbound]
    assert old_types == [_bus.MODULE_SHUTDOWN], (
        "OLD pid client must RECEIVE the MODULE_SHUTDOWN intended for it")

    # NEW pid client → simulate fake_new_pid via os.getpid patch → drop.
    with _mock.patch("titan_hcl.core.bus_socket.os.getpid",
                     return_value=fake_new_pid):
        new_client._handle_inbound(shutdown_frame)
    with new_client._inbound_lock:
        new_types = [m.get("type") for m in new_client._inbound]
    assert new_types == [], (
        "NEW pid client must DROP the MODULE_SHUTDOWN intended for OLD (prevents the dual-pid fanout crash-loop)")


# ── — pid-validated SHM readiness ──────


def test_wait_for_reload_running_requires_matching_pid():
    """`_wait_for_reload_running` gates on `state=="running" AND pid==new_pid`. OLD's lingering SIGKILLed last-write
    (state="running", pid=old_pid) in the shared name-keyed slot must NOT satisfy it (the pid-blind bug the
    handoff flagged); only NEW's own running transition does. Replaces the retired bus ADOPTION handshake for
    reload.
    """
    from titan_hcl.guardian_hcl import Guardian
    from titan_hcl.core.module_state import BootPriority, ModuleStateEntry

    g = Guardian(DivineBus())
    OLD_PID, NEW_PID = 111111, 222222

    class _FakeBank:
        entry = None

        def read(self, _name):
            return self.entry

    bank = _FakeBank()
    # Bypass _ensure_module_state_reader_bank (it returns this cached attr).
    g._module_state_reader_bank = bank

    def _entry(state, pid):
        return ModuleStateEntry(
            name="m", layer="L2", boot_priority=BootPriority.MANDATORY,
            state=state, pid=pid)

    # OLD's lingering "running" (old pid) must NOT pass → bounded wait → False.
    bank.entry = _entry("running", OLD_PID)
    assert g._wait_for_reload_running("m", NEW_PID, timeout_s=0.4) is False, (
        "OLD's stale running (pid mismatch) must not satisfy reload readiness")

    # NEW "running" with the matching pid → True.
    bank.entry = _entry("running", NEW_PID)
    assert g._wait_for_reload_running("m", NEW_PID, timeout_s=1.0) is True

    # NEW present but only "booted" (not yet running) → bounded wait → False.
    bank.entry = _entry("booted", NEW_PID)
    assert g._wait_for_reload_running("m", NEW_PID, timeout_s=0.4) is False

    g.stop_all()


def test_reload_module_sync_has_no_adoption_handshake():
    """the reload 7-step no longer drains rs.adoption_q nor emits a BUS_WORKER_ADOPT_ACK (the handshake is retired
    for reload — it mis-routed in the peer-spawn split). The primitives stay live for kernel-swap (asserted by
    test_guardian_adopt_worker / b2_1 e2e).
    """
    from titan_hcl.guardian_hcl import Guardian
    import inspect
    src = inspect.getsource(Guardian._reload_module_sync)
    assert "adoption_q.get(" not in src, (
        "reload 7-step must NOT drain rs.adoption_q (adoption retired for reload)")
    assert "BUS_WORKER_ADOPT_ACK" not in src, (
        "reload 7-step must NOT emit BUS_WORKER_ADOPT_ACK (adoption retired)")
    assert "_wait_for_reload_running" in src, (
        "reload 7-step must use the pid-validated _wait_for_reload_running")


def test_reload_validation_trusts_shm_slot_when_info_state_lags():
    """when the orchestrator's in-process info.state LAGS at STARTING (e.g. boot/reload readiness timed out under
    load) but the worker's OWN SHM slot shows running for the registered LIVE pid, step-1 validation syncs from
    the slot and proceeds — instead of bailing not_running.
    """
    import os
    from titan_hcl.core.module_state import BootPriority, ModuleStateEntry

    g = Guardian(DivineBus())
    g.register(_spec("lagmod"))
    info = g._modules["lagmod"]
    info.state = ModuleState.STARTING       # stale in-process mirror
    info.pid = os.getpid()                   # a genuinely-alive pid
    info.process = MagicMock()

    class _Bank:  # SHM slot (canonical truth) shows running for that pid
        def read(self, n):
            return ModuleStateEntry(
                name=n, layer="L3", boot_priority=BootPriority.MANDATORY,
                state="running", pid=os.getpid())
    g._module_state_reader_bank = _Bank()

    # Stop before a real spawn — we only exercise step-1 validation here.
    g._spawn_for_reload = MagicMock(return_value="test_blocked_after_validation")

    res = asyncio.run(g.reload_module("lagmod", timeout_s=2.0))
    assert "not_running" not in (res.get("reason") or ""), (
        f"validation must trust the SHM slot when info.state lags: {res}")
    assert info.state == ModuleState.RUNNING, "info.state must sync to RUNNING"
    g.stop_all()
