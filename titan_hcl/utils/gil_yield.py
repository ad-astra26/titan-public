"""Bounded GIL holds for bulk in-process compute — one decision, not per-site copies."""
from __future__ import annotations

import time

#: Iterations between GIL yields. Matches `engram_store._EXPORT_YIELD_EVERY`.
YIELD_EVERY: int = 256

#: Sleep per yield. Long enough to guarantee a GIL-release window, short enough
#: that the aggregate cost stays negligible. Matches `_EXPORT_YIELD_S`.
YIELD_S: float = 0.0005


def gil_yield() -> None:
    """Release the GIL once, unconditionally."""
    time.sleep(YIELD_S)


def maybe_yield(index: int, *, every: int = YIELD_EVERY,
                sleep_s: float = YIELD_S) -> bool:
    """Yield the GIL every `every` iterations. Returns True if it yielded."""
    if every <= 0 or index <= 0:
        return False
    if index % every:
        return False
    time.sleep(sleep_s)
    return True


class PhaseYielder:
    """Yield between named phases and record where the time actually went."""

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
