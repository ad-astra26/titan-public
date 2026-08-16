"""Bounded GIL holds for bulk in-process compute — one decision, not per-site copies.

**Why this exists.** A worker's SHM heartbeat is written by a *thread*. Threads
share one GIL, so putting bulk compute "on its own daemon thread" does NOT stop
it starving the heartbeat — a point the codebase has now learned three times:

* 2026-06-10 — a ~1500-item pass held the GIL ~50s → heartbeat starved →
  guardian `heartbeat_timeout` crash-loop.
* 2026-06-15 — the spine export held the GIL ~10s → false `shm_pid_dead` →
  5-in-600s flap → module terminated (`engram_store.py` yield precedent).
* 2026-08-16 — `DREAM SEQUENCE END total=177.8s` on T1, against a 60s
  `heartbeat_timeout`. 100 `shm_pid_dead` events in 110 minutes: healthy
  modules killed and respawned, whose churn then drove swap thrashing.

`time.sleep()` RELEASES the GIL, giving the heartbeat thread a window to tick.
Yielding every N iterations bounds the worst-case GIL hold to roughly one
chunk's work regardless of dataset size or box load — which is the property
that matters, because the datasets keep growing.

**This is a liveness fix, not a throughput fix.** The sleep is deliberately tiny
(~0.5 ms per chunk): at the default cadence a 100k-item pass spends well under a
second yielding in total, in exchange for never being mistaken for dead.

Reference precedent: `titan_hcl/synthesis/engram_store.py`
(`_EXPORT_YIELD_EVERY=256`, `_EXPORT_YIELD_S=0.0005`) — the constants here match
it so behaviour is uniform, and new call sites stop re-deriving them.
See `feedback_no_bulk_cpu_on_worker_thread_gil_starves_heartbeat`.
"""
from __future__ import annotations

import time

#: Iterations between GIL yields. Matches `engram_store._EXPORT_YIELD_EVERY`.
YIELD_EVERY: int = 256

#: Sleep per yield. Long enough to guarantee a GIL-release window, short enough
#: that the aggregate cost stays negligible. Matches `_EXPORT_YIELD_S`.
YIELD_S: float = 0.0005


def gil_yield() -> None:
    """Release the GIL once, unconditionally.

    Use between coarse phases (each of which may itself be long) so the
    heartbeat thread gets a window even when the phases are opaque calls into
    C extensions we cannot chunk from the outside.
    """
    time.sleep(YIELD_S)


def maybe_yield(index: int, *, every: int = YIELD_EVERY,
                sleep_s: float = YIELD_S) -> bool:
    """Yield the GIL every `every` iterations. Returns True if it yielded.

    Drop into any bulk loop::

        for i, row in enumerate(rows):
            ...
            maybe_yield(i)

    `every <= 0` disables yielding (returns False) so a caller can switch it off
    from config without branching at the call site.
    """
    if every <= 0 or index <= 0:
        return False
    if index % every:
        return False
    time.sleep(sleep_s)
    return True


class PhaseYielder:
    """Yield between named phases and record where the time actually went.

    A long sequence of coarse steps (the synthesis dream sequence being the
    motivating case) cannot be chunked from outside, but it CAN yield between
    steps — and the per-phase timings are what tell a future session which step
    to chunk internally. Without them the only datum is a useless total.

    Usage::

        y = PhaseYielder()
        y.phase("consolidation"); consolidation_pass.run()
        y.phase("fork_gc");       fork_gc.sweep()
        logger.info("phases=%s", y.summary())
    """

    def __init__(self) -> None:
        self._t0 = time.monotonic()
        self._last = self._t0
        self._name: str | None = None
        self.timings: dict[str, float] = {}

    def phase(self, name: str) -> None:
        """Close the previous phase, yield the GIL, and open `name`."""
        now = time.monotonic()
        if self._name is not None:
            self.timings[self._name] = round(now - self._last, 3)
        gil_yield()
        self._name = name
        self._last = time.monotonic()

    def done(self) -> dict[str, float]:
        """Close the final phase and return the per-phase timings."""
        if self._name is not None:
            self.timings[self._name] = round(time.monotonic() - self._last, 3)
            self._name = None
        return self.timings

    def total(self) -> float:
        return time.monotonic() - self._t0

    def summary(self) -> str:
        t = self.done()
        worst = max(t, key=t.get) if t else "-"
        return (f"total={self.total():.1f}s phases={t} "
                f"worst={worst}({t.get(worst, 0)}s)")
