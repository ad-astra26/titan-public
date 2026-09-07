""""""

from __future__ import annotations

import os
import time

from titan_hcl.guardian_hcl import (
    MAX_STARVED_CYCLES,
    MIN_CPU_DELTA_FOR_ALIVE,
    Guardian,
)


def test_get_cpu_time_seconds_grows_under_load():
    """A busy loop in this very process should show CPU-time growth."""
    pid = os.getpid()
    t0 = Guardian._get_cpu_time_seconds(pid)
    assert t0 > 0.0, "Process has consumed some CPU since boot"
    # Burn ~100ms of CPU time
    end = time.time() + 0.1
    n = 0
    while time.time() < end:
        n += 1
    t1 = Guardian._get_cpu_time_seconds(pid)
    delta = t1 - t0
    # At minimum we should see ~50ms of growth — slack lets the test pass
    # under heavy host load. The point is that it's nonzero + monotonic.
    assert delta >= 0.05, f"expected ≥50ms CPU growth, got {delta * 1000:.0f}ms"


def test_get_cpu_time_seconds_returns_zero_for_dead_pid():
    """Reading /proc/<dead-pid>/stat should fail gracefully and return 0.0."""
    # PID 999999 is almost certainly not in use; if by mischance it is,
    # this test will spuriously fail — but the failure surfaces the helper's
    # error path either way, which is the goal.
    assert Guardian._get_cpu_time_seconds(999999) == 0.0


def test_get_cpu_time_seconds_handles_zero_pid():
    """PID 0 isn't a real process — should return 0.0 cleanly."""
    assert Guardian._get_cpu_time_seconds(0) == 0.0


def test_constants_have_sensible_defaults():
    """MIN_CPU_DELTA_FOR_ALIVE and MAX_STARVED_CYCLES bounds."""
    assert MIN_CPU_DELTA_FOR_ALIVE >= 0.5, "Threshold should require real CPU work"
    assert MIN_CPU_DELTA_FOR_ALIVE <= 5.0, "Threshold shouldn't gate normal modules"
    assert 1 <= MAX_STARVED_CYCLES <= 10, "Grace window should be bounded"
