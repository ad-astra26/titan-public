"""A periodic gate whose CHECK performs the ADVANCE — so it cannot be read without being written."""
from __future__ import annotations


class PeriodicGate:
    """Fires at most once per `interval` seconds."""

    __slots__ = ("interval", "_last")

    def __init__(self, interval: float, *, fire_immediately: bool = True) -> None:
        if interval <= 0:
            raise ValueError("interval must be positive — a zero-interval gate is not a gate")
        self.interval = float(interval)
        self._last: float | None = None if fire_immediately else 0.0

    def due(self, now: float) -> bool:
        """True at most once per interval — and saying True is what advances the gate."""
        if self._last is None or now - self._last >= self.interval:
            self._last = now
            return True
        return False

    def peek(self, now: float) -> bool:
        """Would `due()` fire? Does NOT advance."""
        return self._last is None or now - self._last >= self.interval

    def reset(self, now: float) -> None:
        """Re-base to `now` without firing — for a consumer that did the work by another route."""
        self._last = now
