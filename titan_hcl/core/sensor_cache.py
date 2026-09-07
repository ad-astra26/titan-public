"""sensor_cache — shared substrate for Trinity Daemon Internal Design."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ── Cache substrate ─────────────────────────────────────────────────


@dataclass
class SensorCache:
    """Per-sense last-known-good cache for a Trinity daemon."""

    initial: dict[str, dict[str, Any]] = field(default_factory=dict)
    _data: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        # Seed from initial (each value gets a ts of 0 unless caller
        # specifies one; tick path can then check age_seconds()).
        for name, reading in self.initial.items():
            seeded = dict(reading)
            seeded.setdefault("ts", 0.0)
            self._data[name] = seeded

    def set(self, name: str, reading: dict[str, Any]) -> None:
        """Atomic per-sense update. ts auto-stamped to time.time()."""
        snapshot = dict(reading)
        snapshot["ts"] = time.time()
        with self._lock:
            self._data[name] = snapshot

    def get(self, name: str) -> dict[str, Any] | None:
        """Return a shallow copy of the named sense reading, or None."""
        with self._lock:
            current = self._data.get(name)
            return dict(current) if current is not None else None

    def get_all(self) -> dict[str, dict[str, Any]]:
        """Return a shallow-copied snapshot of all senses (single lock)."""
        with self._lock:
            return {name: dict(reading) for name, reading in self._data.items()}

    def age_seconds(self, name: str) -> float | None:
        """Seconds since last refresh of named sense (None if absent)."""
        with self._lock:
            current = self._data.get(name)
            if current is None:
                return None
            ts = current.get("ts", 0.0)
        if ts <= 0.0:
            return None
        return max(0.0, time.time() - ts)


# ── Refresh-thread spec + helpers ───────────────────────────────────


@dataclass(frozen=True)
class RefreshSpec:
    """Declarative spec for a single per-sense refresh thread."""

    name: str
    refresh_fn: Callable[[], dict[str, Any]]
    period_s: float


def _refresh_loop(
    spec: RefreshSpec,
    cache: SensorCache,
    stop_event: threading.Event,
) -> None:
    """Body of one refresh thread. Sleeps in stop_event-aware chunks."""
    # Initial refresh ASAP so the cache transitions from "boot warmup"
    # to "live data" without waiting one period_s.
    try:
        cache.set(spec.name, spec.refresh_fn())
    except Exception as exc:  # noqa: BLE001 — swallow per failure semantics
        logger.warning("[sensor_cache] %s initial refresh failed: %s", spec.name, exc)

    while not stop_event.wait(spec.period_s):
        try:
            cache.set(spec.name, spec.refresh_fn())
        except Exception as exc:  # noqa: BLE001
            logger.warning("[sensor_cache] %s refresh failed: %s", spec.name, exc)


def start_refresh_threads(
    specs: list[RefreshSpec],
    cache: SensorCache,
    stop_event: threading.Event,
    thread_name_prefix: str = "sensor_refresh",
) -> list[threading.Thread]:
    """Spawn one daemon thread per RefreshSpec. Returns the thread list so the caller can join() at shutdown if
    desired.
    """
    threads: list[threading.Thread] = []
    for spec in specs:
        t = threading.Thread(
            target=_refresh_loop,
            args=(spec, cache, stop_event),
            daemon=True,
            name=f"{thread_name_prefix}_{spec.name}",
        )
        t.start()
        threads.append(t)
    return threads


# ── Schumann shm writer helper ──────────────────────────────────────


def _shm_writer_loop(
    tick_fn: Callable[[], None],
    period_s: float,
    stop_event: threading.Event,
    log_label: str,
) -> None:
    """Body of the Schumann-rate shm writer thread. Uses a target-time scheduler so the cadence stays accurate even
    when ticks run a few μs slow — without busy-looping when they run a few μs fast.
    """
    next_tick = time.time()
    while not stop_event.is_set():
        try:
            tick_fn()
        except Exception as exc:  # noqa: BLE001 — never kill the writer
            # Throttle log: only one per 60s per writer.
            now = time.time()
            last = _last_writer_log_ts.get(log_label, 0.0)
            if now - last >= 60.0:
                logger.warning("[sensor_cache] %s tick raised: %s", log_label, exc)
                _last_writer_log_ts[log_label] = now

        next_tick += period_s
        sleep_for = next_tick - time.time()
        if sleep_for > 0:
            # stop_event.wait returns True if signaled; either way we
            # re-check the loop condition, so this is safe.
            stop_event.wait(sleep_for)
        else:
            # We're behind schedule (system jitter / GC pause / etc.).
            # Reset the schedule rather than firing back-to-back ticks.
            next_tick = time.time()


# Per-writer-label last log ts, for 60s log throttle. Module-global
# is fine — there are at most 3 writers per worker (one per Trinity
# daemon) and lookup is keyed by label.
_last_writer_log_ts: dict[str, float] = {}


def start_shm_writer_thread(
    tick_fn: Callable[[], None],
    period_s: float,
    stop_event: threading.Event,
    thread_name: str,
) -> threading.Thread:
    """Spawn the Schumann-rate writer thread. Returns it so caller can join() at shutdown."""
    t = threading.Thread(
        target=_shm_writer_loop,
        args=(tick_fn, period_s, stop_event, thread_name),
        daemon=True,
        name=thread_name,
    )
    t.start()
    return t


# ── Convenience: graceful shutdown of an S7 thread set ─────────────


def stop_threads(
    stop_event: threading.Event,
    threads: list[threading.Thread],
    timeout_s: float = 2.0,
) -> None:
    """Signal stop_event + join each thread up to timeout_s. Used at MODULE_SHUTDOWN so we can verify thread cleanup
    in tests. Daemon flag ensures the subprocess exits even if a join times out — but a timeout in normal
    operation is a bug worth surfacing.
    """
    stop_event.set()
    for t in threads:
        t.join(timeout=timeout_s)
        if t.is_alive():
            logger.warning(
                "[sensor_cache] thread %s failed to stop within %.1fs",
                t.name, timeout_s,
            )
