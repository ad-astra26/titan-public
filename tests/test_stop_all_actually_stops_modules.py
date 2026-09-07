"""`stop_all()` must actually stop modules — it published a sentinel nobody consumed."""
import importlib.util
import logging
import pathlib
import sys
import threading
import time

import pytest

from titan_hcl.bus import DivineBus
from titan_hcl.guardian_hcl_client import GuardianHCLClient
from titan_hcl.orchestrator import Orchestrator

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_entry_script():
    """Load scripts/titan_hcl.py under a distinct name so it cannot shadow the package."""
    path = _ROOT / "scripts" / "titan_hcl.py"
    spec = importlib.util.spec_from_file_location("titan_hcl_entry_script", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["titan_hcl_entry_script"] = mod
    spec.loader.exec_module(mod)
    return mod


class _RecordingOrchestrator:
    """Records which lifecycle call the dispatcher actually made."""

    def __init__(self):
        self.stop_calls = []
        self.stop_all_calls = []

    def stop(self, name, reason="requested", **kw):
        self.stop_calls.append((name, reason))

    def stop_all(self, reason="shutdown", **kw):
        self.stop_all_calls.append(reason)
        return 42


@pytest.fixture
def wired():
    script = _load_entry_script()
    bus = DivineBus(maxsize=1000)
    orch = _RecordingOrchestrator()
    stop_event = threading.Event()
    thread = script._start_lifecycle_subscriber(bus, orch, stop_event)
    client = GuardianHCLClient(bus)
    yield bus, orch, client
    stop_event.set()
    client.shutdown()
    thread.join(timeout=2.0)


def _settle(pred, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_stop_all_reaches_the_orchestrators_stop_all(wired):
    """THE CLAIM. The disk-emergency shutdown must actually drain modules."""
    bus, orch, client = wired
    client.stop_all(reason="disk_emergency: 0.12GB free")

    assert _settle(lambda: orch.stop_all_calls), (
        "stop_all() published a sentinel that reached NOTHING — the disk-EMERGENCY "
        "shutdown, the kernel shutdown path and the post-shadow-swap stop are all no-ops"
    )
    assert "disk_emergency" in orch.stop_all_calls[0]


def test_the_all_sentinel_is_never_passed_to_single_module_stop(wired):
    """The specific silent failure: stop('__all__') looks up a module that cannot exist."""
    bus, orch, client = wired
    client.stop_all(reason="shutdown")
    _settle(lambda: orch.stop_all_calls)
    assert not any(name == "__all__" for name, _ in orch.stop_calls), (
        "'__all__' was routed to single-module stop(), which silently returns for an "
        "unknown module name"
    )


def test_single_module_stop_still_routes_normally(wired):
    """The fix must not swallow ordinary stops."""
    bus, orch, client = wired
    client.stop("memory", reason="rebalance")
    assert _settle(lambda: orch.stop_calls)
    assert orch.stop_calls[0] == ("memory", "rebalance")
    assert not orch.stop_all_calls


def test_stop_on_an_unknown_module_is_LOUD(caplog):
    """The shape fix — what makes this CLASS impossible to reintroduce."""
    orch = Orchestrator(DivineBus(), config={}, subscribe_guardian=False)
    with caplog.at_level(logging.WARNING):
        orch.stop("a_module_that_does_not_exist")
    assert any(
        "a_module_that_does_not_exist" in r.getMessage() for r in caplog.records
    ), "stop() returned silently for an unknown module name — the original defect's shape"


def test_stop_on_a_known_but_idle_module_stays_quiet(caplog):
    """The other direction, so the warning cannot become noise that gets muted."""
    from titan_hcl.orchestrator import ModuleSpec
    orch = Orchestrator(DivineBus(), config={}, subscribe_guardian=False)
    orch.register(ModuleSpec("idle_mod", lambda *a, **k: None, autostart=False))
    with caplog.at_level(logging.WARNING):
        orch.stop("idle_mod")
    assert not any("idle_mod" in r.getMessage() for r in caplog.records), (
        "a registered-but-idle module must not warn, or the signal becomes noise"
    )
