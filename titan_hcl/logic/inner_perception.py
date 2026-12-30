"""titan_hcl/logic/inner_perception.py — perception producers."""
from __future__ import annotations

import logging
import math
import statistics
import threading
import time
from collections import deque
from typing import Optional

logger = logging.getLogger(__name__)

_USUAL_GAP_FROM_S = 3 * 86400.0    # his usual gap: from the works of three days
_USUAL_TRACE_FROM_S = 86400.0      # his usual trace: its mean over one day
_FIRST_GAP_S = 1800.0              # as long as he has made too few works to have a usual gap
_FEW = 6

# AmbientChangeMonitor window: 60 samples × 1Hz tick = 60s rolling window
# per inner_smell ("rolling stddev... over 60s").
_AMBIENT_SAMPLES = 60
_AMBIENT_TICK_S = 1.0


class _FeltWorks:
    """His works of one kind, and how strongly he feels them now."""

    def __init__(self, made_before=()):
        self._made: deque[float] = deque(sorted(float(t) for t in made_before))
        self._lock = threading.Lock()

    def made(self, ts: Optional[float] = None) -> None:
        with self._lock:
            self._made.append(time.time() if ts is None else float(ts))

    def felt_share(self, now: Optional[float] = None) -> float:
        now = time.time() if now is None else now
        with self._lock:
            while self._made and self._made[0] < now - _USUAL_GAP_FROM_S:
                self._made.popleft()
            made = [t for t in self._made if t <= now]
        if not made:
            return 0.0
        gaps = sorted(b - a for a, b in zip(made, made[1:]))
        fades = statistics.median(gaps) if len(made) >= _FEW else 0.0
        fades = fades or _FIRST_GAP_S
        trace = sum(math.exp((t - now) / fades) for t in made)
        # The mean of the same trace over the last day, work by work (the integral of its fading).
        day = now - _USUAL_TRACE_FROM_S
        usual = sum(math.exp(min(0.0, t - day) / fades) - math.exp((t - now) / fades)
                    for t in made) * fades / _USUAL_TRACE_FROM_S
        return trace / (trace + usual) if trace > 0.0 else 0.0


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
    """What he feels of his own works, and how his surroundings change. One owner, the main program."""

    def __init__(self, ambient_sampler, his_works=None):
        def before(kind: str) -> list:
            if his_works is None:
                return []
            try:
                return his_works(kind, time.time() - _USUAL_GAP_FROM_S)
            except Exception as e:  # noqa: BLE001 — he then feels only what he makes from now on
                logger.warning("[InnerPerception] his works (%s) could not be read back: %s", kind, e)
                return []
        self.sounds = _FeltWorks(before("audio"))
        self.pictures = _FeltWorks(before("art"))
        self.ambient = AmbientChangeMonitor(ambient_sampler)
        self._last_create_ts: float = 0.0

    def start(self) -> None:
        self.ambient.start()

    def stop(self) -> None:
        self.ambient.stop()

    def notify_create(self, type_: str, ts: Optional[float] = None) -> None:
        """He has finished something: a picture ("art"), a sound ("audio", "music"), or anything else."""
        now = time.time() if ts is None else ts
        self._last_create_ts = now
        t = (type_ or "").lower()
        if t in ("audio", "music"):
            self.sounds.made(now)
        elif t == "art":
            self.pictures.made(now)

    def get_stats(self) -> dict:
        """What mind_worker reads (through inner_perception_state.bin): `felt_share` 0 to 1 for sounds and for pictures,
        `ambient_change`, and when he last made anything.
        """
        return {
            "audio_state": {"felt_share": self.sounds.felt_share()},
            "visual_state": {"felt_share": self.pictures.felt_share()},
            "ambient_change": self.ambient.get_value(),
            "last_create_ts": self._last_create_ts,
        }
