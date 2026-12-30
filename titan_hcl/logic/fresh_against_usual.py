""""""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Optional

USUAL_GAP_FROM_S = 3 * 86400.0     # his usual gap: from what happened in three days
USUAL_TRACE_FROM_S = 86400.0       # his usual trace: its mean over one day
FIRST_GAP_S = 1800.0               # as long as it has happened too few times to have a usual gap
FEW = 6


class FreshAgainstUsual:
    """The moments at which one kind of thing happened, and how strongly he feels them now."""

    def __init__(self, before=()):
        self._moments: deque[float] = deque(sorted(float(t) for t in before))
        self._lock = threading.Lock()

    def happened(self, ts: Optional[float] = None) -> None:
        with self._lock:
            self._moments.append(time.time() if ts is None else float(ts))

    def felt_share(self, now: Optional[float] = None) -> float:
        now = time.time() if now is None else now
        with self._lock:
            while self._moments and self._moments[0] < now - USUAL_GAP_FROM_S:
                self._moments.popleft()
            moments = [t for t in self._moments if t <= now]
        if not moments:
            return 0.0
        fades = ((now - moments[0]) / len(moments) if len(moments) >= FEW else 0.0) or FIRST_GAP_S
        trace = sum(math.exp((t - now) / fades) for t in moments)
        # The mean of the same trace over the last day, one by one (the integral of its fading).
        day = now - USUAL_TRACE_FROM_S
        usual = sum(math.exp(min(0.0, t - day) / fades) - math.exp((t - now) / fades) for t in moments) * fades / USUAL_TRACE_FROM_S
        return trace / (trace + usual) if trace > 0.0 else 0.0
