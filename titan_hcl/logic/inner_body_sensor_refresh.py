"""inner_body_sensor_refresh — Python sensor cache writer for inner body."""
from __future__ import annotations

import logging
import threading
import time
import traceback
from collections.abc import Callable
from typing import Optional

import numpy as np

from titan_hcl._phase_c_constants import SCHUMANN_BODY_HZ
from titan_hcl.core.state_registry import (
    RegistrySpec,
    StateRegistryWriter,
    ensure_shm_root,
)

logger = logging.getLogger(__name__)



# Slot basename per + spec.rs (Rust). No ".bin" suffix
#: StateRegistryWriter appends it.
SLOT_NAME: str = "sensor_cache_inner_body"

#: Schema version for sensor_cache_inner_body.bin payload shape.
#: Bump when the dim count or float ordering changes.
SCHEMA_VERSION: int = 1

# Tensor dim count per + NEVER change without
#: amendment + Rust ``read_sensor_cache`` update.
DIMS: int = 5

#: Actual payload size in bytes (5 × float32 LE).
PAYLOAD_BYTES: int = DIMS * 4  # 20

#: Slot capacity per spec.rs:235 — variable size up to 4096B.
MAX_PAYLOAD_BYTES: int = 4096

# Refresh period (s). Matches Schumann body fundamental
PERIOD_S: float = 1.0 / SCHUMANN_BODY_HZ  # ≈ 0.1277

#: Throttle period for repeated WARN logs (avoid log flood at 7.83 Hz).
_WARN_THROTTLE_EVERY: int = 100

#: Drift recovery threshold — if behind schedule by more than 5 periods,
#: skip ahead instead of trying to catch up.
_DRIFT_RECOVERY_PERIODS: int = 5

_DRIFT_WARN_THROTTLE_S: float = 60.0


TensorProvider = Callable[[], Optional[np.ndarray]]


class InnerBodySensorRefresh:
    """inner-body sensor cache writer."""

    def __init__(
        self,
        tensor_provider: TensorProvider,
        titan_id: Optional[str] = None,
        period_s: float = PERIOD_S,
    ) -> None:
        self._tensor_provider = tensor_provider
        self._titan_id = titan_id
        self._period_s = period_s

        self._writer: Optional[StateRegistryWriter] = None
        self._tick_count: int = 0
        self._provider_failure_count: int = 0
        self._shape_failure_count: int = 0
        self._write_failure_count: int = 0

        # Throttled drift-recovery WARN state (see _DRIFT_WARN_THROTTLE_S).
        self._drift_recovery_count: int = 0
        self._drift_recovery_max_behind_s: float = 0.0
        self._drift_recovery_last_warn_ts: float = 0.0

    # -- public lifecycle -------------------------------------------

    def start_thread(self, stop_event: threading.Event) -> threading.Thread:
        """Spawn the writer daemon thread. Returns the thread handle so caller can join() at shutdown."""
        thread = threading.Thread(
            target=self._run,
            args=(stop_event,),
            name="inner_body_sensor_refresh",
            daemon=True,
        )
        thread.start()
        logger.info(
            "inner_body_sensor_refresh started (period=%.4fs ≈ %.2fHz, slot=%s, "
            "dims=%d, max_bytes=%d)",
            self._period_s, 1.0 / self._period_s, SLOT_NAME, DIMS,
            MAX_PAYLOAD_BYTES,
        )
        return thread

    # -- introspection ----------------------------------------------

    @property
    def tick_count(self) -> int:
        return self._tick_count

    @property
    def provider_failure_count(self) -> int:
        return self._provider_failure_count

    @property
    def shape_failure_count(self) -> int:
        return self._shape_failure_count

    @property
    def write_failure_count(self) -> int:
        return self._write_failure_count

    # -- private -----------------------------------------------------

    def _build_writer(self) -> StateRegistryWriter:
        """Construct the variable-size SeqLock writer for the slot."""
        spec = RegistrySpec(
            name=SLOT_NAME,
            dtype=np.dtype("uint8"),
            shape=(MAX_PAYLOAD_BYTES,),
            schema_version=SCHEMA_VERSION,
            variable_size=True,
        )
        shm_root = ensure_shm_root(self._titan_id)
        return StateRegistryWriter(spec, shm_root)

    def _run(self, stop_event: threading.Event) -> None:
        """Top-level thread entry point. Builds writer + drives refresh ticks until ``stop_event`` is set. Catches all
        per-tick errors so a transient failure (provider raise, shape mismatch, write OSError) doesn't kill the
        thread.
        """
        try:
            self._writer = self._build_writer()
        except Exception:
            logger.critical(
                "inner_body_sensor_refresh: failed to build SeqLock writer "
                "for %s — thread exiting:\n%s",
                SLOT_NAME, traceback.format_exc(),
            )
            return

        next_tick = time.monotonic()
        while not stop_event.is_set():
            self._tick_once()
            self._tick_count += 1

            # Schedule next tick — accumulate against absolute time so
            # transient stalls don't drift the cadence.
            next_tick += self._period_s
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                if stop_event.wait(timeout=sleep_for):
                    break  # stop signaled during sleep
            elif sleep_for < -self._period_s * _DRIFT_RECOVERY_PERIODS:
                behind_s = -sleep_for
                now_mono = time.monotonic()
                self._drift_recovery_count += 1
                if behind_s > self._drift_recovery_max_behind_s:
                    self._drift_recovery_max_behind_s = behind_s
                if (self._drift_recovery_last_warn_ts == 0.0
                        or now_mono - self._drift_recovery_last_warn_ts
                        >= _DRIFT_WARN_THROTTLE_S):
                    if self._drift_recovery_last_warn_ts == 0.0:
                        logger.warning(
                            "inner_body_sensor_refresh drift recovery: "
                            "behind by %.2fs (>%d periods); resetting "
                            "cadence (will throttle further WARNs to 1 / "
                            "%.0fs)",
                            behind_s, _DRIFT_RECOVERY_PERIODS,
                            _DRIFT_WARN_THROTTLE_S,
                        )
                    else:
                        logger.warning(
                            "inner_body_sensor_refresh drift recovery: "
                            "%d sustained drift events in last %.0fs "
                            "(max behind=%.2fs); resetting cadence",
                            self._drift_recovery_count,
                            now_mono - self._drift_recovery_last_warn_ts,
                            self._drift_recovery_max_behind_s,
                        )
                    self._drift_recovery_last_warn_ts = now_mono
                    self._drift_recovery_count = 0
                    self._drift_recovery_max_behind_s = 0.0
                next_tick = now_mono

        # Graceful shutdown
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass  # best-effort on shutdown
            self._writer = None
        logger.info(
            "inner_body_sensor_refresh stopped after %d ticks "
            "(provider_failures=%d, shape_failures=%d, write_failures=%d)",
            self._tick_count, self._provider_failure_count,
            self._shape_failure_count, self._write_failure_count,
        )

    def _tick_once(self) -> None:
        """One refresh-and-write iteration. Catches per-tick errors."""
        # Stage 1: compute tensor / source dict
        try:
            tensor = self._tensor_provider()
        except Exception:
            self._provider_failure_count += 1
            self._maybe_log_failure(
                "tensor_provider", self._provider_failure_count,
            )
            return

        if tensor is None:
            return  # provider returned None — silent skip (cold start)

        # Stage 2: choose payload format based on provider return type.
        # bytes → already-encoded msgpack source dict (schema v2).
        # ndarray-like → float32 LE tensor (schema v1, legacy fallback).
        if isinstance(tensor, (bytes, bytearray)):
            payload = bytes(tensor)
        else:
            try:
                arr = np.asarray(tensor, dtype="<f4")
            except (TypeError, ValueError):
                self._shape_failure_count += 1
                self._maybe_log_failure(
                    "asarray-cast", self._shape_failure_count,
                )
                return
            if arr.shape != (DIMS,):
                self._shape_failure_count += 1
                self._maybe_log_failure(
                    "shape-mismatch", self._shape_failure_count,
                    extra=f"expected ({DIMS},), got {arr.shape}",
                )
                return
            payload = arr.tobytes()

        # Stage 3: write
        if self._writer is None:
            return  # writer build failed — _run loop will exit

        try:
            self._writer.write_variable(payload)
        except Exception:
            self._write_failure_count += 1
            self._maybe_log_failure(
                "write_variable", self._write_failure_count,
            )

    def _maybe_log_failure(
        self,
        stage: str,
        count: int,
        extra: str = "",
    ) -> None:
        """Throttled WARN log — first occurrence + every Nth subsequent."""
        if count <= 5 or count % _WARN_THROTTLE_EVERY == 0:
            logger.warning(
                "inner_body_sensor_refresh %s failure (count=%d, tick=%d) %s\n%s",
                stage, count, self._tick_count, extra,
                traceback.format_exc(),
            )
