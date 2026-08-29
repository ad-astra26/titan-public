"""A periodic gate whose CHECK performs the ADVANCE — so it cannot be read without being written.

🚨 **Why this type exists.** On 2026-08-29, `language_worker`'s WORD_ASSOCIATION discovery — commented
*"every 10 min"* — fired **9,042 times in six hours**, every one on the identical word pair, flooding
the meta-reasoning service until 7,244 requests came back `rate_limited`.

The cause was two lines that are each correct in isolation:

    if (now - _consolidation_last_check >= _consolidation_interval ...):
        _consolidation_last_check = now                    # the consolidation block: reads + WRITES

    if (now - _consolidation_last_check >= _consolidation_interval * 0.5 ...):
        ...                                                # WORD_ASSOCIATION: reads, never writes

A borrowed timer is close to invisible in review, because nothing about either half looks wrong; the
defect lives in the *relationship*, and the relationship is not written down anywhere. Fixing the one
call site would have left the shape available everywhere else in the file.

So the advance is not something a caller can forget: asking `due()` is what costs the interval.
Read-without-write becomes unrepresentable rather than merely discouraged.

Deliberately NOT thread-safe and deliberately not wall-clock-owning: `now` is passed in, so a worker
that already has a `now` for its tick uses the same one, and tests do not need to sleep or patch a
clock. A gate that forces `time.time()` internally is a gate whose tests are slow, and slow tests get
deleted.
"""
from __future__ import annotations


class PeriodicGate:
    """Fires at most once per `interval` seconds.

    A fresh gate fires on its first check: startup work should not have to wait out a full cycle
    before it happens once.

    After a long stall it fires ONCE and re-bases to `now` rather than banking up the missed
    intervals — a catch-up burst from a recovering worker is how you overwhelm the very service the
    worker was stalled on.
    """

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
        """Would `due()` fire? Does NOT advance.

        For logging a gate's state without consuming it. Named to be conspicuous at the call site:
        if you find yourself acting on `peek()`, you have re-created the bug this class exists to
        prevent.
        """
        return self._last is None or now - self._last >= self.interval

    def reset(self, now: float) -> None:
        """Re-base to `now` without firing — for a consumer that did the work by another route."""
        self._last = now
