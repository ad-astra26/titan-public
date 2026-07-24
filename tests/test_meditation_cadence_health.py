"""Falsifiers for claim C (PLAN_meditation_supervision_selfheal) — close the
meditation-monitoring blind spot.

The overdue-watchdog lives INSIDE the meditation worker, so a dead/DISABLED
worker = dead watchdog = no alert (why the Maker heard 73h late). Two parts:

C1 — HEALTH_HEAL_FAILED must reach the Maker. It was emitted to the bus but NO
     subscriber turned it into a Maker alert — a P1 escalation into the void.
     `_record_heal_outcome` now calls send_maker_alert on escalation.

C2 — a worker-INDEPENDENT meditation-cadence health plugin reads the meditation
     SHM slot's last_ts (via MeditationStateReader) and returns DOWN + heal when
     staleness exceeds the ceiling — regardless of whether the worker is alive.
"""
from __future__ import annotations

import queue
import time

from titan_hcl import bus
from titan_hcl.health import HealthCheckPlugin, HealthResult
from titan_hcl.health.meditation_cadence import MeditationCadenceHealthCheck
from titan_hcl.health import (
    HEALTH_HEAL_CONSECUTIVE_FAILURE_THRESHOLD,
)
from titan_hcl.modules.health_monitor_worker import (
    _PluginRuntime,
    _record_heal_outcome,
)


def _runtime():
    class _P(HealthCheckPlugin):
        name = "meditation_cadence"
        applies_on = "all"
        owning_worker = "meditation"

        def check(self):
            return []

    return _PluginRuntime(_P(), time.time())


# ── C1 — escalation reaches the Maker ────────────────────────────────

def test_heal_failed_escalation_alerts_the_maker(monkeypatch):
    alerts = []
    monkeypatch.setattr(
        "titan_hcl.utils.maker_alert.send_maker_alert",
        lambda text, alert_key=None, **kw: alerts.append((text, alert_key)),
        raising=False)
    rt = _runtime()
    sq = queue.Queue()
    for _ in range(HEALTH_HEAL_CONSECUTIVE_FAILURE_THRESHOLD):
        _record_heal_outcome(
            rt, action="force_meditation_cycle", result="failed",
            reason="no HEAL_RESULT", send_queue=sq, name="health_monitor")
    # The P1 escalation must have reached the Maker (not just the bus void).
    assert len(alerts) >= 1
    assert any("meditation_cadence" in a[0] for a in alerts)


def test_heal_failed_does_not_alert_before_threshold(monkeypatch):
    alerts = []
    monkeypatch.setattr(
        "titan_hcl.utils.maker_alert.send_maker_alert",
        lambda text, alert_key=None, **kw: alerts.append((text, alert_key)),
        raising=False)
    rt = _runtime()
    sq = queue.Queue()
    # One failure — below the consecutive threshold → no Maker alert.
    _record_heal_outcome(
        rt, action="act", result="failed", reason="err",
        send_queue=sq, name="health_monitor")
    assert alerts == []


# ── C2 — worker-independent cadence plugin ───────────────────────────

class _FakeReader:
    def __init__(self, tracker):
        self._t = tracker

    def get_tracker(self):
        return self._t


def _plugin(tracker, *, max_stale_hours=18.0):
    p = MeditationCadenceHealthCheck({"max_stale_hours": max_stale_hours})
    p._reader = _FakeReader(tracker)  # inject; bypass SHM attach
    return p


def test_plugin_down_when_meditation_overdue():
    now = time.time()
    p = _plugin({"last_ts": now - 20 * 3600, "count": 6163,
                 "in_meditation": False}, max_stale_hours=18.0)
    results = p.check()
    assert len(results) == 1
    r = results[0]
    assert r.status == "DOWN"
    assert r.heal_recommended is True
    assert r.details["stale_hours"] >= 18.0
    # heal() yields the force action → HEAL_REQUEST(dst=meditation).
    action, details = p.heal(r)
    assert action == "force_meditation_cycle"


def test_plugin_ok_when_recent():
    now = time.time()
    p = _plugin({"last_ts": now - 1.5 * 3600, "count": 6163,
                 "in_meditation": False}, max_stale_hours=18.0)
    r = p.check()[0]
    assert r.status == "OK"
    assert r.heal_recommended is False


def test_plugin_no_baseline_is_not_down():
    """A Titan that has never meditated (last_ts=0/count=0) must NOT alarm —
    mirrors the in-worker watchdog's skip-if-no-baseline."""
    p = _plugin({"last_ts": 0.0, "count": 0, "in_meditation": False})
    r = p.check()[0]
    assert r.status != "DOWN"
    assert r.heal_recommended is False


def test_plugin_degraded_when_slot_unreadable():
    p = _plugin(None)  # reader returns no tracker
    r = p.check()[0]
    assert r.status == "DEGRADED"
    assert r.heal_recommended is False


def test_plugin_contract_attrs():
    p = MeditationCadenceHealthCheck({})
    assert p.name == "meditation_cadence"
    assert p.applies_on == "all"
    assert p.owning_worker == "meditation"
