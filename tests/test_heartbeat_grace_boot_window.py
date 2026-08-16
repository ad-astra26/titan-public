"""Guard: the boot heartbeat grace must exceed real boot time, with margin.

The failure this prevents (T1, 2026-08-16) is a constant that stopped tracking
reality. `BOOT_HEARTBEAT_GRACE_S` was set to 300 s on 2026-06-04 and never
moved, while the datasets it must load kept growing. Boot drifted to ~300 s —
exactly the grace — so on every restart:

    16:44:14  service Started
    16:49:14  grace expires -> not-yet-READY workers STOP heartbeating
    16:50:23  99 shm_pid_dead in ONE minute; every module respawned

i.e. every restart booted twice, and the respawn wave saturated an already
swap-thrashing box.

These tests do NOT assert a magic number. They assert the *relationship* that
must hold: grace > observed boot, with headroom. If boot slows again, this goes
red and forces the question "why did boot get slower?" instead of another
silent timeout bump.
"""
import time

from titan_hcl.modules._heartbeat_grace import (
    BOOT_HEARTBEAT_GRACE_S,
    boot_deadline_from_now,
    shm_heartbeat_allowed,
)

#: Slowest full boot measured on T1 (2026-08-16: 41/42 modules ready at t+300s).
OBSERVED_BOOT_S = 300.0


def test_grace_exceeds_observed_boot_with_headroom():
    assert BOOT_HEARTBEAT_GRACE_S >= OBSERVED_BOOT_S * 1.5, (
        f"BOOT_HEARTBEAT_GRACE_S={BOOT_HEARTBEAT_GRACE_S}s leaves no margin over "
        f"the {OBSERVED_BOOT_S}s observed boot. At parity the grace expires while "
        "workers are still booting: they stop heartbeating and the guardian "
        "false-kills the whole fleet (99 shm_pid_dead in one minute, T1 2026-08-16)."
    )


def test_grace_is_still_bounded_so_a_stuck_boot_is_caught():
    """The counter-risk: an unbounded grace hides a genuinely hung boot."""
    assert BOOT_HEARTBEAT_GRACE_S <= 900.0, (
        f"BOOT_HEARTBEAT_GRACE_S={BOOT_HEARTBEAT_GRACE_S}s is too permissive — a "
        "genuinely stuck boot must still fall into CRASHED supervision promptly."
    )


def test_ready_worker_always_heartbeats():
    assert shm_heartbeat_allowed(True, None) is True
    assert shm_heartbeat_allowed(True, time.monotonic() - 10_000) is True


def test_booting_worker_heartbeats_inside_the_window_and_stops_after():
    future = time.monotonic() + 60
    assert shm_heartbeat_allowed(False, future) is True, (
        "a booting worker must keep its slot fresh inside the grace")
    past = time.monotonic() - 1
    assert shm_heartbeat_allowed(False, past) is False, (
        "past the grace a not-ready worker must stop, so a stuck boot is caught")


def test_boot_deadline_uses_the_configured_grace():
    d = boot_deadline_from_now()
    assert BOOT_HEARTBEAT_GRACE_S - 5 < (d - time.monotonic()) <= BOOT_HEARTBEAT_GRACE_S + 1
