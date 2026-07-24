"""Falsifiers for the 2026-07-24 meditation-supervision self-heal (PLAN_meditation_supervision_selfheal).

Claim A — the steady-state probe poller reconciles a stale STARTING/BOOTED/PROBING registry
entry UP to RUNNING when the module's live SHM slot reports `running` with a live pid, so
`is_running(dep)` can never be a false-negative while the dep process is alive.

Claim B — a respawn blocked on a critical dependency for longer than `_dep_block_escalate_s`
fires a Maker alert + SUPERVISION_DEPENDENCY_BLOCKED_ESCALATED exactly once per block episode.

Incident these prevent: meditation worker dead 73h behind a `memory` dep stuck at STARTING while
memory was alive — `is_running("memory")` false-negative blocked the respawn silently for 70h.
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

from titan_hcl import bus
from titan_hcl.bus import DivineBus
from titan_hcl.guardian_hcl import (
    Guardian,
    ModuleSpec,
    ModuleState,
)
from titan_hcl.supervision import (
    Dependency,
    DependencyAction,
    DependencyKind,
    DependencySeverity,
)


def _spec(name, *, dependencies=None):
    return ModuleSpec(
        name=name,
        layer="L3",
        entry_fn=lambda *a, **kw: None,
        autostart=False,
        restart_on_crash=False,
        dependencies=dependencies or [],
    )


def _capture(g, types):
    captured = []
    original = g.bus.publish

    def spy(msg, *a, **kw):
        if isinstance(msg, dict) and msg.get("type") in types:
            captured.append(msg)
        return original(msg, *a, **kw)

    g.bus.publish = spy  # type: ignore[method-assign]
    return captured


class _FakeBank:
    """Stand-in for the SHM ModuleStateReaderBank — returns a fixed slot entry."""

    def __init__(self, entries):
        self._entries = entries

    def read(self, name):
        return self._entries.get(name)


# ── Claim A ──────────────────────────────────────────────────────────────

def test_poll_tick_reconciles_stuck_starting_to_running():
    """A module stuck at STARTING but whose live SHM slot says running+alive is
    promoted to RUNNING by one poll tick → is_running() stops lying."""
    g = Guardian(DivineBus())
    g.register(_spec("memory"))
    info = g._modules["memory"]
    info.state = ModuleState.STARTING
    # Precondition: the exact false-negative that blocked meditation for 70h.
    assert g.is_running("memory") is False

    bank = _FakeBank({
        "memory": SimpleNamespace(
            state="running", pid=os.getpid(), last_heartbeat=time.time()),
    })
    g._probe_poll_tick(bank)

    assert info.state == ModuleState.RUNNING
    assert g.is_running("memory") is True
    g.stop_all()


def test_poll_tick_does_not_promote_on_dead_pid():
    """Guard: a slot claiming running but with a DEAD pid is NOT promoted
    (the supervisor's shm_pid_dead path owns that case)."""
    g = Guardian(DivineBus())
    g.register(_spec("memory"))
    info = g._modules["memory"]
    info.state = ModuleState.STARTING

    dead_pid = 2 ** 22  # astronomically unlikely to be live
    bank = _FakeBank({
        "memory": SimpleNamespace(
            state="running", pid=dead_pid, last_heartbeat=time.time()),
    })
    g._probe_poll_tick(bank)

    assert info.state == ModuleState.STARTING  # unchanged
    g.stop_all()


def test_poll_tick_does_not_touch_disabled_or_stopped():
    """Reconciler only heals pre-ready states; DISABLED/STOPPED are intentional."""
    g = Guardian(DivineBus())
    g.register(_spec("memory"))
    info = g._modules["memory"]
    info.state = ModuleState.DISABLED
    bank = _FakeBank({
        "memory": SimpleNamespace(
            state="running", pid=os.getpid(), last_heartbeat=time.time()),
    })
    g._probe_poll_tick(bank)
    assert info.state == ModuleState.DISABLED
    g.stop_all()


# ── Claim B ──────────────────────────────────────────────────────────────

def test_long_dep_block_escalates_once(monkeypatch):
    """A critical-dep block older than the escalation threshold fires a Maker
    alert + escalation event exactly once per episode — not silently forever."""
    g = Guardian(DivineBus())
    g.register(_spec("meditation", dependencies=[
        Dependency(
            name="memory",
            kind=DependencyKind.MODULE,
            severity=DependencySeverity.CRITICAL,
            action=DependencyAction.ENSURE_RUNNING,
            check=lambda: False,  # dep genuinely unavailable
        ),
    ]))
    info = g._modules["meditation"]
    # Simulate a block that has already outlasted the escalation threshold.
    info.blocked_dependency = "memory"
    info.blocked_since = time.time() - (g._dep_block_escalate_s + 60.0)

    alerts = []
    monkeypatch.setattr(
        "titan_hcl.utils.maker_alert.send_maker_alert",
        lambda text, alert_key=None, **kw: alerts.append((text, alert_key)),
        raising=False)
    events = _capture(g, (bus.SUPERVISION_DEPENDENCY_BLOCKED_ESCALATED,))

    assert g.restart("meditation") is False
    assert len(alerts) == 1, "should alert the Maker once when block outlasts threshold"
    assert len(events) == 1

    # Second attempt within the SAME episode must not re-alert (no spam).
    assert g.restart("meditation") is False
    assert len(alerts) == 1
    assert len(events) == 1
    g.stop_all()


def test_short_dep_block_does_not_escalate(monkeypatch):
    """A freshly-blocked dep (under threshold) alerts nobody — no false alarm."""
    g = Guardian(DivineBus())
    g.register(_spec("meditation", dependencies=[
        Dependency(
            name="memory",
            kind=DependencyKind.MODULE,
            severity=DependencySeverity.CRITICAL,
            action=DependencyAction.ENSURE_RUNNING,
            check=lambda: False,
        ),
    ]))
    alerts = []
    monkeypatch.setattr(
        "titan_hcl.utils.maker_alert.send_maker_alert",
        lambda text, alert_key=None, **kw: alerts.append((text, alert_key)),
        raising=False)
    events = _capture(g, (bus.SUPERVISION_DEPENDENCY_BLOCKED_ESCALATED,))

    # First restart: block starts now → age ~0 → below threshold.
    assert g.restart("meditation") is False
    assert alerts == []
    assert events == []
    g.stop_all()
