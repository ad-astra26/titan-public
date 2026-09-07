"""inner_spirit_sensor_refresh — Python sensor cache writer for inner spirit."""
from __future__ import annotations

import logging
import threading
import time
import traceback
from collections.abc import Callable
from typing import Optional

import numpy as np

from titan_hcl._phase_c_constants import SCHUMANN_SPIRIT_HZ
from titan_hcl.core.state_registry import (
    RegistrySpec,
    StateRegistryWriter,
    ensure_shm_root,
)

logger = logging.getLogger(__name__)



SLOT_NAME: str = "sensor_cache_inner_spirit"
SCHEMA_VERSION: int = 1
DIMS: int = 45
PAYLOAD_BYTES: int = DIMS * 4  # 180
MAX_PAYLOAD_BYTES: int = 16384  # Sprint 7 raw-inputs schema (was 4096 for legacy {tensor:[45D]} payload); now carries consciousness + hormone_levels + hormone_fires + unified_spirit_stats + sphere_clocks + memory_stats + topology + expression_stats + composites + birth_state → ~5-6KB typical
PERIOD_S: float = 1.0 / SCHUMANN_SPIRIT_HZ  # ≈ 0.01419
_WARN_THROTTLE_EVERY: int = 100
_DRIFT_RECOVERY_PERIODS: int = 5

# Min seconds between drift-recovery WARNs — see inner_body_sensor_refresh
# for rationale.
_DRIFT_WARN_THROTTLE_S: float = 60.0


TensorProvider = Callable[[], Optional[np.ndarray]]


class InnerSpiritSensorRefresh:
    """inner-spirit sensor cache writer. Hosts the canonical spirit_tensor.collect_spirit_45d compute under
    l0_rust=true mode (replaces direct inner_spirit_45d.bin write that legacy spirit_worker performed under
    l0_rust=false).
    """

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

        # Throttled drift-recovery WARN state.
        self._drift_recovery_count: int = 0
        self._drift_recovery_max_behind_s: float = 0.0
        self._drift_recovery_last_warn_ts: float = 0.0

    def start_thread(self, stop_event: threading.Event) -> threading.Thread:
        thread = threading.Thread(
            target=self._run,
            args=(stop_event,),
            name="inner_spirit_sensor_refresh",
            daemon=True,
        )
        thread.start()
        logger.info(
            "inner_spirit_sensor_refresh started (period=%.4fs ≈ %.2fHz, slot=%s, "
            "dims=%d, max_bytes=%d)",
            self._period_s, 1.0 / self._period_s, SLOT_NAME, DIMS,
            MAX_PAYLOAD_BYTES,
        )
        return thread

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

    def _build_writer(self) -> StateRegistryWriter:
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
        try:
            self._writer = self._build_writer()
        except Exception:
            logger.critical(
                "inner_spirit_sensor_refresh: failed to build SeqLock writer "
                "for %s — thread exiting:\n%s",
                SLOT_NAME, traceback.format_exc(),
            )
            return

        next_tick = time.monotonic()
        while not stop_event.is_set():
            self._tick_once()
            self._tick_count += 1

            next_tick += self._period_s
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                if stop_event.wait(timeout=sleep_for):
                    break
            elif sleep_for < -self._period_s * _DRIFT_RECOVERY_PERIODS:
                # Throttle WARN — see inner_body_sensor_refresh for rationale.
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
                            "inner_spirit_sensor_refresh drift recovery: "
                            "behind by %.2fs (>%d periods); resetting "
                            "cadence (will throttle further WARNs to 1 / "
                            "%.0fs)",
                            behind_s, _DRIFT_RECOVERY_PERIODS,
                            _DRIFT_WARN_THROTTLE_S,
                        )
                    else:
                        logger.warning(
                            "inner_spirit_sensor_refresh drift recovery: "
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

        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None
        logger.info(
            "inner_spirit_sensor_refresh stopped after %d ticks "
            "(provider_failures=%d, shape_failures=%d, write_failures=%d)",
            self._tick_count, self._provider_failure_count,
            self._shape_failure_count, self._write_failure_count,
        )

    def _tick_once(self) -> None:
        try:
            tensor = self._tensor_provider()
        except Exception:
            self._provider_failure_count += 1
            self._maybe_log_failure("tensor_provider", self._provider_failure_count)
            return

        if tensor is None:
            return

        if isinstance(tensor, (bytes, bytearray)):
            payload = bytes(tensor)
        else:
            try:
                arr = np.asarray(tensor, dtype="<f4")
            except (TypeError, ValueError):
                self._shape_failure_count += 1
                self._maybe_log_failure("asarray-cast", self._shape_failure_count)
                return
            if arr.shape != (DIMS,):
                self._shape_failure_count += 1
                self._maybe_log_failure(
                    "shape-mismatch", self._shape_failure_count,
                    extra=f"expected ({DIMS},), got {arr.shape}",
                )
                return
            payload = arr.tobytes()

        if self._writer is None:
            return

        try:
            self._writer.write_variable(payload)
        except Exception:
            self._write_failure_count += 1
            self._maybe_log_failure("write_variable", self._write_failure_count)

    def _maybe_log_failure(self, stage: str, count: int, extra: str = "") -> None:
        if count <= 5 or count % _WARN_THROTTLE_EVERY == 0:
            logger.warning(
                "inner_spirit_sensor_refresh %s failure (count=%d, tick=%d) %s\n%s",
                stage, count, self._tick_count, extra,
                traceback.format_exc(),
            )
