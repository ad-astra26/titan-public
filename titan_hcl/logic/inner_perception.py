"""titan_hcl/logic/inner_perception.py — perception producers."""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from typing import Optional

logger = logging.getLogger(__name__)

_CREATES_WINDOW_S = 3600.0

# AmbientChangeMonitor window: 60 samples × 1Hz tick = 60s rolling window
# per inner_smell ("rolling stddev... over 60s").
_AMBIENT_SAMPLES = 60
_AMBIENT_TICK_S = 1.0


class _CreateTracker:
    """Rolling timestamp deque + count-in-window helper."""

    __slots__ = ("_timestamps", "_max_keep", "_lock")

    def __init__(self, max_keep: int = 200):
        self._timestamps: deque[float] = deque(maxlen=max_keep)
        self._max_keep = max_keep
        self._lock = threading.Lock()

    def record(self, ts: Optional[float] = None) -> None:
        with self._lock:
            self._timestamps.append(time.time() if ts is None else ts)

    def count_in_last(self, window_s: float = _CREATES_WINDOW_S) -> int:
        cutoff = time.time() - window_s
        with self._lock:
            return sum(1 for t in self._timestamps if t >= cutoff)


class AudioPerception:
    """Audio/music create tracker for inner_mind[5] inner_hearing."""

    def __init__(self):
        self._tracker = _CreateTracker()

    def record_create(self, ts: Optional[float] = None) -> None:
        self._tracker.record(ts)

    def get_state(self, window_s: float = _CREATES_WINDOW_S) -> dict:
        return {"creates_recent": self._tracker.count_in_last(window_s)}


class VisualPerception:
    """Art-create tracker for inner_mind[7] inner_sight."""

    def __init__(self):
        self._tracker = _CreateTracker()

    def record_create(self, ts: Optional[float] = None) -> None:
        self._tracker.record(ts)

    def get_state(self, window_s: float = _CREATES_WINDOW_S) -> dict:
        return {"creates_recent": self._tracker.count_in_last(window_s)}


class AmbientChangeMonitor:
    """1 Hz sampler + 60 s rolling stddev for inner_mind[9] inner_smell."""

    def __init__(self, sampler):
        """sampler: callable() → (cpu_thermal_float, circadian_float)."""
        self._sampler = sampler
        self._history: deque[float] = deque(maxlen=_AMBIENT_SAMPLES)
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="ambient-change-monitor")
        self._thread.start()
        logger.info("[AmbientChangeMonitor] sampler started "
                    "(samples=%d, tick=%.1fs)", _AMBIENT_SAMPLES, _AMBIENT_TICK_S)

    def stop(self) -> None:
        self._stop_evt.set()

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                cpu, circ = self._sampler()
                with self._lock:
                    self._history.append(float(cpu) + float(circ))
            except Exception as e:
                logger.debug("[AmbientChangeMonitor] sample error: %s", e)
            self._stop_evt.wait(_AMBIENT_TICK_S)

    def get_value(self) -> float:
        """Rolling stddev clipped to [0, 1]. Cold-start (n<5) → 0.0."""
        with self._lock:
            n = len(self._history)
            if n < 5:
                return 0.0
            mean = sum(self._history) / n
            var = sum((v - mean) ** 2 for v in self._history) / n
        return min(1.0, math.sqrt(var) * 4.0)


class InnerPerceptionState:
    """Aggregates AudioPerception + VisualPerception + AmbientChangeMonitor plus _last_create_ts. One owner per
    plugin instance.
    """

    def __init__(self, ambient_sampler):
        self.audio = AudioPerception()
        self.visual = VisualPerception()
        self.ambient = AmbientChangeMonitor(ambient_sampler)
        self._last_create_ts: float = 0.0

    def start(self) -> None:
        self.ambient.start()

    def stop(self) -> None:
        self.ambient.stop()

    def notify_create(self, type_: str, ts: Optional[float] = None) -> None:
        """Hook called from every observatory_db.record_expressive site."""
        now = time.time() if ts is None else ts
        self._last_create_ts = now
        t = (type_ or "").lower()
        if t in ("audio", "music"):
            self.audio.record_create(now)
        elif t == "art":
            self.visual.record_create(now)

    def get_stats(self) -> dict:
        """Plugin-side snapshot consumed by mind_worker via OUTER_SOURCES_SNAPSHOT."""
        return {
            "audio_state": self.audio.get_state(),
            "visual_state": self.visual.get_state(),
            "ambient_change": self.ambient.get_value(),
            "last_create_ts": self._last_create_ts,
        }
