"""Disk health monitoring + graceful-shutdown-on-full protocol."""
import logging
import shutil
import threading
import time
from enum import Enum
from typing import Any, Callable, Optional

from titan_hcl.core.disk_reserve import DiskReserve

logger = logging.getLogger(__name__)


class DiskState(Enum):
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"


# Threshold boundaries in bytes. Used with hysteresis: upgrading to a worse
# state uses the stricter (lower) boundary; downgrading to a better state
# requires free space to rise 10% above that boundary.
_GB = 1024 ** 3
DEFAULT_THRESHOLDS = {
    # upgrade boundaries — free < this triggers entry into the state
    "warning_enter": 5 * _GB,
    "critical_enter": 2 * _GB,
    "emergency_enter": int(0.5 * _GB),
    # downgrade boundaries — free > this triggers exit (hysteresis = +10%)
    "warning_exit": int(5.5 * _GB),
    "critical_exit": int(2.2 * _GB),
    "emergency_exit": int(0.55 * _GB),
}

#: Consecutive HEALTHY polls required before a released reserve is re-armed. At the default
#: 60 s poll that is 5 minutes of sustained health — long enough that a disk oscillating around
#: the threshold cannot burn the reserve on every swing.
_REARM_HEALTHY_POLLS = 5

# Poll interval in seconds. Frequent enough to catch fast disk fill under
# backup/meditation workloads; infrequent enough to be negligible cost.
DEFAULT_POLL_INTERVAL_S = 60.0

STATE_STALE_AFTER_S = 3 * DEFAULT_POLL_INTERVAL_S


class DiskHealthMonitor:
    """Background-thread disk monitor publishing edge-detected events to the bus."""

    def __init__(
        self,
        path: str,
        state_writer: Optional[Any] = None,
        shutdown_fn: Optional[Callable[[str], None]] = None,
        thresholds: Optional[dict] = None,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        reserve: Optional[DiskReserve] = None,
    ):
        self._path = path
        self._state_writer = state_writer
        self._shutdown_fn = shutdown_fn
        self._thresholds = thresholds or DEFAULT_THRESHOLDS
        self._poll_interval_s = poll_interval_s
        self._reserve = reserve
        self._healthy_polls = 0

        self._state = DiskState.HEALTHY
        self._last_free_bytes = 0
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # State machine with hysteresis
    # ------------------------------------------------------------------
    def _compute_state(self, free_bytes: int) -> DiskState:
        """Given current free bytes and last state, compute the next state. Uses hysteresis on downgrades so we don't
        flap at threshold boundaries.
        """
        t = self._thresholds
        cur = self._state

        # Upgrade path (free decreasing): use strict (lower) boundaries
        if free_bytes < t["emergency_enter"]:
            return DiskState.EMERGENCY
        if free_bytes < t["critical_enter"] and cur in (DiskState.HEALTHY, DiskState.WARNING):
            return DiskState.CRITICAL
        if free_bytes < t["warning_enter"] and cur == DiskState.HEALTHY:
            return DiskState.WARNING

        # If currently EMERGENCY, require free > emergency_exit to leave
        if cur == DiskState.EMERGENCY:
            if free_bytes < t["emergency_exit"]:
                return DiskState.EMERGENCY
            # Recovered enough to leave emergency — fall through to normal eval
        # If currently CRITICAL, require free > critical_exit to downgrade
        if cur == DiskState.CRITICAL:
            if free_bytes < t["critical_exit"]:
                return DiskState.CRITICAL
        # If currently WARNING, require free > warning_exit to downgrade
        if cur == DiskState.WARNING:
            if free_bytes < t["warning_exit"]:
                return DiskState.WARNING

        # Free space comfortably clear of all boundaries
        if free_bytes >= t["warning_exit"]:
            return DiskState.HEALTHY
        if free_bytes >= t["critical_exit"]:
            return DiskState.WARNING
        if free_bytes >= t["emergency_exit"]:
            return DiskState.CRITICAL
        return DiskState.EMERGENCY

    # ------------------------------------------------------------------
    # Polling loop (runs on background OS thread)
    # ------------------------------------------------------------------
    def _loop(self):
        """Main polling loop. Runs until stop() is called."""
        logger.info(
            "[DiskHealth] monitor started (path=%s, interval=%.0fs)",
            self._path, self._poll_interval_s,
        )
        while not self._stop_event.is_set():
            try:
                self._poll_once()
            except Exception as e:
                # Never let the monitor itself crash. Log and retry next tick.
                logger.warning("[DiskHealth] poll error: %s", e)

            # Wait with cancellation awareness
            self._stop_event.wait(self._poll_interval_s)
        logger.info("[DiskHealth] monitor stopped")


    def _poll_once(self):
        """One observation → at most one state transition. The loop's whole body."""
        usage = shutil.disk_usage(self._path)
        free = usage.free
        new_state = self._compute_state(free)

        if (
            new_state == DiskState.EMERGENCY
            and self._state != DiskState.EMERGENCY
            and self._reserve is not None
            and self._reserve.is_armed()
        ):
            freed = self._reserve.release()
            free = shutil.disk_usage(self._path).free
            new_state = self._compute_state(free)
            logger.error(
                "[DiskHealth] EMERGENCY absorbed — released %.2f GB of reserve, free is now "
                "%.2f GB, state resolves to %s. He is running on borrowed space: reclaim disk "
                "NOW, the reserve will not re-arm until the filesystem is healthy again.",
                freed / _GB, free / _GB, new_state.value,
            )

        self._last_free_bytes = free
        # Publish EVERY poll, not only on transitions: `written_at` is what lets a
        # reader distinguish "healthy" from "the publisher died an hour ago". A slot
        # that only updates on change cannot express its own staleness.
        self._publish_state(new_state, free, usage.total)
        if new_state != self._state:
            self._transition(self._state, new_state, free)
            self._state = new_state

        self._maybe_rearm(new_state, free)

    def _maybe_rearm(self, state: DiskState, free_bytes: int):
        """Re-arm only from sustained health, and only if arming keeps us healthy."""
        if self._reserve is None:
            return
        if state != DiskState.HEALTHY:
            self._healthy_polls = 0
            return

        self._healthy_polls += 1
        if self._reserve.is_armed():
            return
        if self._healthy_polls < _REARM_HEALTHY_POLLS:
            return
        # After arming we must still be clear of WARNING — not merely non-emergency.
        if free_bytes - self._reserve.size_bytes < self._thresholds["warning_enter"]:
            return
        if self._reserve.arm():
            logger.warning(
                "[DiskHealth] reserve re-armed after %d healthy polls (free was %.2f GB)",
                self._healthy_polls, free_bytes / _GB,
            )

    def _publish_state(self, state: DiskState, free_bytes: int, total_bytes: int):
        """Write the current state to the SHM slot. Never raises — a telemetry failure may not take down the monitor that
        protects the disk.
        """
        if self._state_writer is None:
            return
        try:
            snap = self._reserve.snapshot() if self._reserve is not None else None
            self._state_writer.update(
                state=state.value, free_bytes=int(free_bytes),
                total_bytes=int(total_bytes), path=self._path,
                reserve_armed=bool(snap["armed"]) if snap else False,
                reserve_bytes=int(snap["allocated_bytes"]) if snap else 0,
                reserve_path=str(snap["path"]) if snap else "",
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("[DiskHealth] state slot write failed: %s", e)

    def _transition(self, old: DiskState, new: DiskState, free_bytes: int):
        """Handle a state transition: log, publish bus event, invoke shutdown if EMERGENCY is entered from anywhere else."""
        free_gb = free_bytes / _GB
        logger.warning(
            "[DiskHealth] state change %s → %s (free=%.2f GB)",
            old.value, new.value, free_gb,
        )

        # EMERGENCY entry triggers graceful shutdown (unless we're already there).
        if new == DiskState.EMERGENCY and old != DiskState.EMERGENCY:
            logger.error(
                "[DiskHealth] EMERGENCY — disk free %.2f GB — requesting graceful shutdown",
                free_gb,
            )
            if self._shutdown_fn is not None:
                try:
                    self._shutdown_fn(
                        f"disk_emergency: {free_gb:.2f}GB free at {self._path}"
                    )
                except Exception as e:
                    logger.error("[DiskHealth] shutdown_fn error: %s", e)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def start(self):
        """Start the monitor on a daemon thread. Idempotent."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop, name="DiskHealthMonitor", daemon=True,
        )
        self._thread.start()

    def stop(self):
        """Signal the loop to exit. Does not join — daemon thread dies with process."""
        self._stop_event.set()

    def snapshot(self) -> dict:
        """Current state + free bytes, for /health endpoint consumers."""
        return {
            "state": self._state.value,
            "free_bytes": self._last_free_bytes,
            "free_gb": round(self._last_free_bytes / _GB, 3),
            "path": self._path,
            # The observable that distinguishes "protected" from "believed protected".
            "reserve": self._reserve.snapshot() if self._reserve is not None else None,
        }


# ----------------------------------------------------------------------
# Boot-time sanity check (Layer 3)
# ----------------------------------------------------------------------

def assert_disk_bootable(path: str, min_free_bytes: int = int(0.5 * _GB)) -> None:
    """Refuse to boot if disk is too full to safely initialise subsystems."""
    try:
        usage = shutil.disk_usage(path)
    except Exception as e:
        logger.warning("[DiskHealth] boot check skipped (unreachable): %s", e)
        return
    if usage.free < min_free_bytes:
        free_mb = usage.free / (1024 * 1024)
        limit_mb = min_free_bytes / (1024 * 1024)
        logger.error(
            "=" * 70 + "\n[DiskHealth] BOOT ABORT \u2014 insufficient disk space\n  path:     %s\n  free:     %.1f MB\n  required: %.1f MB\n  "
                       "Refusing to start; booting on a full disk corrupts persistent\n  state. Free disk, then restart.\n"
            + "=" * 70,
            path, free_mb, limit_mb,
        )
        raise SystemExit(2)
    logger.info(
        "[DiskHealth] boot check OK — %.2f GB free at %s",
        usage.free / _GB, path,
    )
