"""graceful orchestrated stop."""
from __future__ import annotations

from unittest.mock import MagicMock

from titan_hcl.bus import DivineBus
from titan_hcl.guardian_hcl import Guardian, ModuleSpec, ModuleState


def _spec(name: str) -> ModuleSpec:
    return ModuleSpec(
        name=name, layer="L2", entry_fn=lambda *a, **kw: None,
        autostart=False, restart_on_crash=True,
    )


def test_stop_all_returns_stopped_count():
    """stop_all() returns the number of live modules it stopped (fed into the KERNEL_SHUTDOWN_COMPLETE marker),
    counting only RUNNING/STARTING/UNHEALTHY.
    """
    g = Guardian(DivineBus())
    for n in ("a", "b", "c"):
        g.register(_spec(n))
        g._modules[n].state = ModuleState.RUNNING
    g.register(_spec("idle"))
    g._modules["idle"].state = ModuleState.STOPPED  # not live → not counted
    g.stop = MagicMock(return_value=None)

    stopped = g.stop_all(reason="unit_test")

    assert stopped == 3, f"expected 3 live modules stopped, got {stopped}"
    assert g.stop.call_count == 3
