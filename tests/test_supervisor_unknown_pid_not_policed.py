""""""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from titan_hcl.bus import DivineBus
from titan_hcl.guardian_hcl import Guardian, ModuleSpec, ModuleState
from titan_hcl.supervisor import Supervisor

DEAD_PID = 2_147_400_000  # certainly not a live pid


def _spec(name):
    return ModuleSpec(name=name, layer="L2", entry_fn=lambda *a, **k: None,
                      autostart=True, restart_on_crash=True)


def _guardian(name="fake_worker", *, expected_pid: int):
    g = Guardian(DivineBus())
    g.register(_spec(name))
    info = g._modules[name]
    info.state = ModuleState.RUNNING
    info.pid = expected_pid
    info.process = MagicMock()
    info.process.is_alive.return_value = True
    info.last_heartbeat = time.time()
    return g, info


def _sup_with_slot(g, name, *, slot_pid, state="running", hb=None):
    """Supervisor whose SHM bank returns one synthetic slot."""
    entry = SimpleNamespace(state=state, pid=slot_pid,
                            last_heartbeat=hb if hb is not None else time.time())
    bank = MagicMock()
    bank.read.return_value = entry
    g._ensure_module_state_reader_bank = MagicMock(return_value=bank)
    return Supervisor(g.bus, g)


def test_the_harness_actually_reads_a_slot():
    """Guard the guard: prove the injected bank is USED."""
    g, _info = _guardian(expected_pid=0)
    sup = _sup_with_slot(g, "fake_worker", slot_pid=DEAD_PID)
    sup.monitor_tick()
    assert g._ensure_module_state_reader_bank.called, "bank never consulted"
    g.stop_all()


def test_unknown_expected_pid_does_not_fire_shm_pid_dead():
    """THE FALSIFIER — a stale slot pid must not kill a live module."""
    g, _info = _guardian(expected_pid=0)          # registry pid UNKNOWN
    sup = _sup_with_slot(g, "fake_worker", slot_pid=DEAD_PID)
    sup.publish_module_restart_request = MagicMock()
    sup.monitor_tick()
    sup.publish_module_restart_request.assert_not_called()
    g.stop_all()


def test_known_expected_pid_that_is_dead_STILL_fires():
    """The counterweight — the guard must not silence a real death."""
    g, _info = _guardian(expected_pid=DEAD_PID)   # registry AGREES with slot
    sup = _sup_with_slot(g, "fake_worker", slot_pid=DEAD_PID)
    sup.publish_module_restart_request = MagicMock()
    sup.monitor_tick()
    assert sup.publish_module_restart_request.called, (
        "a module whose EXPECTED pid is genuinely dead must still be restarted "
        "— the unknown-pid skip must not become a blanket exemption")
    g.stop_all()


def test_unknown_pid_module_is_still_policed_by_slot_state():
    """Liveness is not lost: an explicitly crashed slot still restarts."""
    g, _info = _guardian(expected_pid=0)
    sup = _sup_with_slot(g, "fake_worker", slot_pid=DEAD_PID, state="crashed")
    sup.publish_module_restart_request = MagicMock()
    sup.monitor_tick()
    assert sup.publish_module_restart_request.called, (
        "skipping pid-policing must not stop the crashed/unhealthy slot states "
        "from policing the module")
    g.stop_all()
