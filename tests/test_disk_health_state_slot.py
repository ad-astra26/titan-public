"""Disk state must reach an operator surface — and must never lie when it can't.

Before D-SPEC-175 the disk had no operator surface at all: `/health` carried no `disk` block,
`DiskHealthMonitor.snapshot()` had no consumer in any language, and the four DISK_* bus events
were published and subscribed by nothing. A Titan could sit in CRITICAL with nothing able to say
so — which is how 2026-09-05 became an outage that surprised everyone.

The fix is a SHM slot (G18: state readout is SHM, not bus events; G19: the api is a subprocess
and may not reach kernel state by RPC), mirroring `titan_hcl_state.bin` and its locked D1:
*"NO bus broadcast accompanies the write — the transition IS the SHM write itself."*
"""
import time
from unittest.mock import MagicMock

import pytest

from titan_hcl.core.disk_health import DiskHealthMonitor, DiskState
from titan_hcl.core.disk_health_state import (
    DiskHealthStateEntry, DiskHealthStateReader, DiskHealthStateWriter,
)

_TID = "TESTDISK"
_GB = 1024 ** 3


@pytest.fixture
def slot():
    w = DiskHealthStateWriter(titan_id=_TID)
    r = DiskHealthStateReader(titan_id=_TID)
    yield w, r
    w.close(); r.close()


def test_state_survives_the_roundtrip_through_real_shm(slot):
    """THE CLAIM: what the kernel writes, the api can read."""
    w, r = slot
    w.update(state="critical", free_bytes=1900 * 1024 * 1024, total_bytes=154 * _GB,
             path="/x", reserve_armed=True, reserve_bytes=5 * _GB, reserve_path="/r.bin")
    e = r.read()
    assert e is not None, "the slot was written and read back as nothing"
    assert e.state == "critical"
    assert e.reserve_armed is True
    assert e.reserve_bytes == 5 * _GB


def test_last_transition_latches_only_on_a_REAL_change(slot):
    """It must answer 'how long has it been like this', not 'when did we last look'."""
    w, _ = slot
    first = w.update(state="warning", free_bytes=4 * _GB)
    t0 = first.last_transition_at
    assert t0 > 0
    time.sleep(0.02)
    same = w.update(state="warning", free_bytes=3 * _GB)   # same state, new reading
    assert same.last_transition_at == t0, (
        "last_transition_at moved on a poll that did not change state — the field then "
        "measures polling, not the disk")
    time.sleep(0.02)
    moved = w.update(state="critical", free_bytes=1 * _GB)
    assert moved.last_transition_at > t0


def test_the_api_reports_STALE_rather_than_a_comfortable_last_value():
    """The load-bearing negative: a dead publisher must not read as a healthy disk."""
    from titan_hcl.api import dashboard
    fake = MagicMock()
    fake.read.return_value = DiskHealthStateEntry(
        state="healthy", free_bytes=99 * _GB,
        written_at=time.time() - 3600)          # an hour old
    dashboard._DISK_STATE_READER = fake
    try:
        out = dashboard._disk_health_summary()
    finally:
        dashboard._DISK_STATE_READER = None
    assert out["state"] == "stale", (
        f"a one-hour-old slot reported {out.get('state')!r} — a frozen publisher and a "
        f"healthy disk must never look the same")
    assert out.get("last_state") == "healthy"   # the value is still shown, just not AS the state


def test_the_api_says_so_when_the_slot_is_absent():
    from titan_hcl.api import dashboard
    fake = MagicMock(); fake.read.return_value = None
    dashboard._DISK_STATE_READER = fake
    try:
        out = dashboard._disk_health_summary()
    finally:
        dashboard._DISK_STATE_READER = None
    assert out["state"] == "unknown" and out["reason"] == "slot_absent"


def test_the_retired_bus_events_are_GONE():
    """D-SPEC-175. Re-adding them would recreate a producer with no consumer."""
    import titan_hcl.bus as bus
    for name in ("DISK_WARNING", "DISK_CRITICAL", "DISK_EMERGENCY", "DISK_RECOVERED"):
        assert not hasattr(bus, name), (
            f"{name} is back in the bus catalog. It was retired because nothing in any "
            f"language subscribed it; disk state is SHM (G18). If an edge-triggered "
            f"REACTION is genuinely needed, add the event WITH its consumer in one commit.")


def test_the_monitor_publishes_on_every_poll_not_only_on_change(monkeypatch):
    """A slot that only writes on change cannot express its own staleness.

    ⚠️ Drives `_poll_once` — the PRODUCT path — not `_publish_state` directly. The first
    version of this test called the helper twice itself and therefore passed against a
    monitor that only published on transitions: it was testing its own two calls. Same
    stub shape caught twice in one day; the sabotage is what found it both times.
    """
    import shutil as _sh
    from collections import namedtuple
    U = namedtuple("U", "total used free")
    monkeypatch.setattr(_sh, "disk_usage",
                        lambda _p: U(total=100 * _GB, used=0, free=9 * _GB))
    m = DiskHealthMonitor(path="/tmp", state_writer=MagicMock(),
                          shutdown_fn=MagicMock())
    m._poll_once()          # HEALTHY
    m._poll_once()          # HEALTHY again — no transition
    assert m._state_writer.update.call_count == 2, (
        f"two polls produced {m._state_writer.update.call_count} slot write(s) — if the "
        f"monitor only writes on CHANGE, `written_at` ages while it is perfectly alive "
        f"and the api reports a false `stale`")
