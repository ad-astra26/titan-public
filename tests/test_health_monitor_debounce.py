"""Falsifier: one slow probe must NOT be reported as "T1 is DOWN".

Observed on T1, 2026-08-21 — two alert pairs inside ~1 hour:

    07:04  🔴 T1 is DOWN  (service active but /health not responding)
    07:05  ✅ T1 recovered
    08:16  🔴 T1 is DOWN
    08:17  ✅ T1 recovered

Titan had in fact been up CONTINUOUSLY for 4.5 days across both — the service
never restarted — and `/health` measures 7ms mean / 14ms max against a 3.0s
probe timeout (~200x headroom). The probe is a SINGLE request, and the alert
fired on any state change, so one slow sample produced a false outage.

It also cannot be attributed: the probe runs in the separate `titan_console`
process, so a stall on the MONITOR's side is indistinguishable from a stall on
Titan's. Confirming across consecutive polls is what makes this a liveness
check instead of a latency sample.
"""
import pytest

from titan_console import alerts as A


class _Ctx:
    service_unit = "titan-t1.service"
    titan_id = "T1"


@pytest.fixture
def mon(monkeypatch):
    """A monitor whose probe result and sender we drive directly."""
    sent = []
    m = A.HealthMonitor(_Ctx(), interval_s=0.01,
                        sender=lambda tok, chat, text: sent.append(text) or True)
    m.sent = sent
    monkeypatch.setattr(A, "resolve_telegram_creds", lambda ctx: ("tok", "chat"))
    monkeypatch.setattr(A, "format_alert", lambda ctx, st: "ALERT")
    return m


def _probe(monkeypatch, up):
    monkeypatch.setattr(A, "titan_status",
                        lambda ctx, **k: {"up": up, "why_down": None if up else "slow"})


def test_default_requires_multiple_failures():
    assert A.HealthMonitor(_Ctx()).down_after >= 2, (
        "a single failed probe must not be enough to declare an outage")


def test_one_slow_probe_does_not_alert(mon, monkeypatch):
    """THE FALSIFIER — this is the exact 2026-08-21 false alarm."""
    _probe(monkeypatch, True)
    mon.check_once()                      # establish UP
    _probe(monkeypatch, False)
    r = mon.check_once()                  # one blip
    assert r["transition"] is None, r
    assert mon.sent == [], (
        f"a single slow probe produced an alert: {mon.sent} — this is the false "
        "'T1 is DOWN' that fired twice while Titan was up for 4.5 days")


def test_a_blip_then_recovery_never_alerts(mon, monkeypatch):
    _probe(monkeypatch, True); mon.check_once()
    _probe(monkeypatch, False); mon.check_once()
    _probe(monkeypatch, True); mon.check_once()
    assert mon.sent == [], mon.sent


def test_sustained_failure_DOES_alert(mon, monkeypatch):
    """The guard must not silence a real outage."""
    _probe(monkeypatch, True); mon.check_once()
    _probe(monkeypatch, False)
    for _ in range(mon.down_after):
        r = mon.check_once()
    assert r["transition"] == "down", r
    assert mon.sent, "a sustained outage MUST still alert"


def test_recovery_is_immediate(mon, monkeypatch):
    """Slow to cry down, fast to say recovered."""
    _probe(monkeypatch, True); mon.check_once()
    _probe(monkeypatch, False)
    for _ in range(mon.down_after):
        mon.check_once()
    mon.sent.clear()
    _probe(monkeypatch, True)
    r = mon.check_once()
    assert r["transition"] == "up", r
    assert mon.sent, "recovery must alert on the FIRST success"


def test_failure_counter_resets_between_episodes(mon, monkeypatch):
    """Two isolated blips must not add up to an outage."""
    _probe(monkeypatch, True); mon.check_once()
    for _ in range(max(1, mon.down_after - 1)):
        _probe(monkeypatch, False); mon.check_once()
        _probe(monkeypatch, True); mon.check_once()
    assert mon.sent == [], mon.sent
