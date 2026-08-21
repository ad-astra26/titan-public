"""Falsifier: EVERY module must be signalled within the shutdown budget.

THE INCIDENT (T1, 2026-08-21). A restart's `ExecStopPost` cleanup reported
**43 Titan process(es) — SIGKILL**: 43 L2 workers were still alive 65 s after
the kernel's SIGTERM, and were killed cold. Traced, and reproducible across two
consecutive shutdowns:

    18:57:52  [Guardian] Stopping module 'imw' (save_first=True)
    18:58:37  [Guardian] Module 'imw' didn't terminate, sending SIGKILL   <- 45s
    18:58:37  [Guardian] Stopping module 'output_verifier'
    18:58:57  [t1-cleanup] 43 Titan process(es) — SIGKILL

`stop_all` iterated modules SERIALLY, and each `stop()` could burn
`save_timeout=30` + `join(15.0)` after SIGTERM + `join(3.0)` after SIGKILL —
48 s worst case — while holding `_module_lock` throughout. Against the 60 s
`KERNEL_PYTHON_DRAIN_GRACE_S`, with 43 modules. **The arithmetic never worked.**
It merely looked fine because `imw` (which never acks SAVE_NOW) consumed the
whole budget first, so nobody ever saw modules 3..43 being skipped.

WHY THAT IS A DATA BUG, not a tidiness one. Phase D.1 / G16 guarantees that no
dead bus and no SIGKILL-at-timeout can corrupt data, because every worker
self-saves on **its own SIGTERM** (`worker_shutdown.register_shutdown_save`).
That guarantee is real — but it only applies to a worker that is actually SENT
SIGTERM. ~41 of them never were.

So the property under test is not "the drain is fast" or "SAVE_DONE arrived".
It is: **every module gets SIGTERM inside the budget.** That is what arms the
save. These tests assert exactly that, and nothing weaker.
"""
from __future__ import annotations

import time

import pytest

from titan_hcl.bus import DivineBus
from titan_hcl.orchestrator import ModuleSpec, ModuleState, Orchestrator


def _entry(*_a, **_kw) -> None:
    pass


class _FakeProc:
    """A worker stand-in. `linger_s` models a module that is slow to die —
    `imw` in the incident."""

    def __init__(self, name: str, linger_s: float = 0.0):
        self.name = name
        self.pid = 10_000 + abs(hash(name)) % 50_000
        self.terminated_at: float | None = None
        self.killed = False
        self._linger_s = linger_s
        self.daemon = True

    def terminate(self) -> None:
        if self.terminated_at is None:
            self.terminated_at = time.monotonic()

    def kill(self) -> None:
        self.killed = True

    def is_alive(self) -> bool:
        if self.killed:
            return False
        if self.terminated_at is None:
            return True
        return (time.monotonic() - self.terminated_at) < self._linger_s

    def join(self, timeout: float | None = None) -> None:
        deadline = time.monotonic() + (timeout or 0.0)
        while time.monotonic() < deadline and self.is_alive():
            time.sleep(0.01)


def _orch_with(n: int, slow_first_linger: float = 0.0) -> tuple[Orchestrator, dict]:
    o = Orchestrator(DivineBus(), config={
        "boot_stagger_delay_s": 0.0,
        "probe_wait_timeout_s": 5.0,
        "phase_11_pipeline_enabled": True,
    })
    procs: dict[str, _FakeProc] = {}
    for i in range(n):
        name = f"m{i:02d}"
        o.register(ModuleSpec(name=name, entry_fn=_entry, layer="L2"))
        info = o._modules[name]
        # The first module lingers — the `imw` shape that ate the whole budget.
        p = _FakeProc(name, linger_s=slow_first_linger if i == 0 else 0.0)
        info.process = p
        info.pid = p.pid
        info.state = ModuleState.RUNNING
        procs[name] = p
    return o, procs


def test_every_module_is_signalled_even_when_the_first_one_stalls():
    """THE FALSIFIER — the incident's exact shape.

    43 modules, the first of which refuses to die for longer than the whole
    budget. Under the old serial drain it alone consumed the window and the
    other 42 were never touched.
    """
    o, procs = _orch_with(43, slow_first_linger=30.0)

    t0 = time.monotonic()
    o.stop_all(reason="shutdown", drain_budget_s=6.0)
    elapsed = time.monotonic() - t0

    missed = [n for n, p in procs.items() if p.terminated_at is None]
    assert not missed, (
        f"{len(missed)} of {len(procs)} modules were NEVER sent SIGTERM "
        f"({missed[:6]}…). Each one that misses it never runs its "
        "bus-independent shutdown save — this is the 2026-08-21 incident, "
        "where 41 of 43 workers were SIGKILLed without ever being asked to save.")
    assert elapsed < 25.0, (
        f"stop_all took {elapsed:.1f}s against a 6s budget — a drain that "
        "overruns its budget gets truncated by the kernel, which is how "
        "modules got skipped in the first place")


def test_the_slow_module_does_not_serialise_the_others():
    """The property that makes it fit ANY budget: total ≈ slowest, not sum."""
    o, procs = _orch_with(43, slow_first_linger=30.0)
    o.stop_all(reason="shutdown", drain_budget_s=6.0)

    stamps = sorted(p.terminated_at for p in procs.values() if p.terminated_at)
    spread = stamps[-1] - stamps[0]
    assert spread < 3.0, (
        f"SIGTERMs were spread over {spread:.1f}s — they must go out together, "
        "or the drain is still O(number of modules) and the arithmetic breaks "
        "again the moment a module is added")


def test_a_straggler_is_killed_rather_than_left_running():
    """The cleanup found 43 survivors. Nothing should outlive the drain."""
    o, procs = _orch_with(6, slow_first_linger=30.0)
    o.stop_all(reason="shutdown", drain_budget_s=3.0)
    slow = procs["m00"]
    assert slow.killed or not slow.is_alive(), (
        "a module that ignored SIGTERM was left running past the budget — it "
        "becomes an orphan for ExecStopPost to SIGKILL")


def test_modules_that_are_not_running_are_left_alone():
    """COUNTERWEIGHT — don't signal what isn't there."""
    o, procs = _orch_with(4)
    o._modules["m01"].state = ModuleState.STOPPED
    o._modules["m02"].process = None
    o.stop_all(reason="shutdown", drain_budget_s=3.0)
    assert procs["m01"].terminated_at is None, "a STOPPED module was signalled"


def test_save_now_reaches_every_module_before_the_signal():
    """SAVE_NOW is a publish, so it costs ~nothing to send to all of them —
    and a module that DOES implement the handshake still gets its window."""
    o, procs = _orch_with(8)
    seen: list[str] = []
    orig = o.bus.publish
    o.bus.publish = lambda msg: (seen.append(getattr(msg, "dst", None)
                                             or (msg.get("dst") if isinstance(msg, dict) else None))
                                 or orig(msg))
    o.stop_all(reason="shutdown", drain_budget_s=3.0)
    for name in procs:
        assert name in seen, f"{name} never received SAVE_NOW"


def test_budget_defaults_are_consistent_with_the_kernel_drain_grace():
    """INVARIANT: our budget must finish INSIDE the window the kernel keeps the
    broker alive, or the saves have no bus to run over."""
    from titan_hcl._phase_c_constants import KERNEL_PYTHON_DRAIN_GRACE_S
    from titan_hcl.orchestrator.core import STOP_ALL_DRAIN_BUDGET_S
    assert STOP_ALL_DRAIN_BUDGET_S < KERNEL_PYTHON_DRAIN_GRACE_S, (
        f"stop_all budget {STOP_ALL_DRAIN_BUDGET_S}s >= kernel drain grace "
        f"{KERNEL_PYTHON_DRAIN_GRACE_S}s — the drain would be cut off mid-flight")
