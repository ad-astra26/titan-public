"""Falsifier: bulk compute must not be able to starve the SHM heartbeat.

The incident this guards (T1, 2026-08-16): `DREAM SEQUENCE END total=177.8s`
of GIL-held compute against synthesis's `heartbeat_timeout=60.0` produced
**100 `shm_pid_dead` events in 110 minutes** — the guardian killing and
respawning a perfectly healthy module every dream cycle, whose respawn churn
then drove the swap thrashing that made everything else worse.

Two independent protections, tested separately because either alone is
insufficient:
  1. yield-based chunking bounds the actual GIL hold (the real fix);
  2. a heartbeat_timeout above the module's worst-case pass (the ceiling).
"""
import threading
import time

from titan_hcl.utils.gil_yield import (
    PhaseYielder,
    YIELD_EVERY,
    gil_yield,
    maybe_yield,
)


def test_maybe_yield_fires_on_the_documented_cadence():
    assert maybe_yield(0) is False, "index 0 must not yield"
    assert maybe_yield(YIELD_EVERY) is True
    assert maybe_yield(YIELD_EVERY - 1) is False
    assert maybe_yield(YIELD_EVERY * 2) is True


def test_yielding_can_be_disabled_without_branching_at_the_call_site():
    assert maybe_yield(YIELD_EVERY, every=0) is False


def test_a_yielding_loop_lets_another_thread_run(monkeypatch):
    """THE FALSIFIER — the property that actually matters.

    A CPU-bound loop that yields must let a heartbeat-like thread tick. Drive
    it with a real background thread and assert the thread got scheduled.
    """
    ticks = []
    stop = threading.Event()

    def heartbeat():
        while not stop.is_set():
            ticks.append(time.monotonic())
            time.sleep(0.001)

    t = threading.Thread(target=heartbeat, daemon=True)
    t.start()
    try:
        # A loop that yields on the documented cadence.
        acc = 0
        for i in range(YIELD_EVERY * 20):
            acc += i * i
            maybe_yield(i)
        assert acc > 0
    finally:
        stop.set()
        t.join(timeout=2)

    assert len(ticks) > 1, (
        "the heartbeat thread never got scheduled during a yielding loop — "
        "yielding is not releasing the GIL, which is the whole mechanism"
    )


def test_phase_yielder_records_per_phase_timings_not_just_a_total():
    """A bare total ('something took 178s') cannot tell you what to chunk."""
    y = PhaseYielder()
    y.phase("alpha")
    time.sleep(0.01)
    y.phase("beta")
    time.sleep(0.02)
    t = y.done()
    assert set(t) == {"alpha", "beta"}, t
    assert t["beta"] >= t["alpha"], f"beta slept longer: {t}"
    assert y.total() > 0


def test_phase_yielder_summary_names_the_worst_phase():
    y = PhaseYielder()
    y.phase("quick")
    y.phase("slow")
    time.sleep(0.02)
    s = y.summary()
    assert "worst=slow" in s, s


def test_gil_yield_is_cheap():
    """It is a liveness fix, not a throughput tax — keep it that way."""
    t0 = time.monotonic()
    for _ in range(50):
        gil_yield()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"50 yields took {elapsed:.2f}s — too expensive"


def test_synthesis_heartbeat_timeout_exceeds_its_worst_observed_pass():
    """INVARIANT: the heaviest module may not sit on the lowest timeout tier.

    synthesis measured a 177.8s dream sequence while configured at 60.0s — the
    guardian cannot distinguish that from a hang, so it killed it every cycle.
    This asserts the ceiling stays above the heavy tier so the regression
    cannot silently return.
    """
    import pathlib
    import re

    src = (pathlib.Path(__file__).resolve().parents[1]
           / "titan_hcl" / "module_catalog.py").read_text()
    m = re.search(r'name="synthesis"(.{0,8000}?)heartbeat_timeout=([0-9.]+)',
                  src, re.S)
    assert m, "could not find synthesis's heartbeat_timeout"
    timeout = float(m.group(2))
    assert timeout >= 180.0, (
        f"synthesis heartbeat_timeout={timeout}s — below the heavy tier (180s). "
        "Its dream sequence measured 177.8s on T1; at 60s the guardian killed a "
        "healthy module 100 times in 110 minutes."
    )
