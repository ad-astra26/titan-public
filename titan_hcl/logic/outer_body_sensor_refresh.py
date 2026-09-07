"""outer_body_sensor_refresh — Python sensor sidecar (outer body)."""
from __future__ import annotations

import asyncio
import logging
import time
import traceback
from collections.abc import Callable
from typing import Any, Optional

import msgpack
import numpy as np

from titan_hcl._phase_c_constants import (
    OUTER_BODY_TICK_BASE_S,
    OUTER_SENSOR_CACHE_BODY_MAX_BYTES,
)
from titan_hcl.core.state_registry import (
    RegistrySpec,
    StateRegistryWriter,
    ensure_shm_root,
)

logger = logging.getLogger(__name__)



#: Refresh period (s). Sourced from generated TOML constant; matches
# titan-outer-body-rs daemon's natural cadence
REFRESH_PERIOD_S: float = OUTER_BODY_TICK_BASE_S

# Max msgpack payload size (bytes). Matches slot_specs.rs cap.
MAX_PAYLOAD_BYTES: int = OUTER_SENSOR_CACHE_BODY_MAX_BYTES  # 8192

# Slot basename under shm root (per + slot_specs.rs).
SLOT_NAME: str = "sensor_cache_outer_body"

#: Schema version for sensor_cache_outer_body.bin payload shape.
#: Bump when the source-dict key set or msgpack envelope changes.
SCHEMA_VERSION: int = 1

#: Throttle period for repeated WARN logs (avoid log flood).
_WARN_THROTTLE_EVERY: int = 60  # log first + every 60th occurrence

# Backoff after run-loop crash before restart (
#: line 1236 in-process exception handler).
_RESTART_BACKOFF_S: float = 5.0

#: Canonical source-dict key set (msgpack stability — Rust daemon's
#: decoder must recognize all keys; missing keys are treated as None).
SOURCE_KEYS: tuple[str, ...] = (
    "agency_stats",
    "helper_statuses",
    "bus_stats",
    "system_sensor_stats",
    "network_monitor_stats",
    "tx_latency_stats",
    "block_delta_stats",
    "anchor_state",
    "sol_balance",
    # Step 3 additions for P1 outer_body thermal port
    # dim 4 thermal REDESIGNED → 0.40 * hormonal_heat where
    # hormonal_heat = mean(IMPULSE, VIGILANCE) per spirit_proxy hormones.
    "hormone_levels",
    "outer_body_change",   # entropy[68] + thermal[69] rate-of-change breath
    "pi_heartbeat_hrv",    # interoception[65] = π-heartbeat 24h HRV
)


SourcesProvider = Callable[[], dict[str, Any]]


# ── Sidecar class ───────────────────────────────────────────────────


class OuterBodySensorRefresh:
    """outer-body sensor refresh sidecar."""

    def __init__(
        self,
        sources_provider: SourcesProvider,
        titan_id: Optional[str] = None,
        stop_event: Optional[asyncio.Event] = None,
        refresh_period_s: float = REFRESH_PERIOD_S,
    ) -> None:
        self._sources_provider = sources_provider
        self._titan_id = titan_id
        self._stop = stop_event if stop_event is not None else asyncio.Event()
        self._refresh_period_s = refresh_period_s

        self._writer: Optional[StateRegistryWriter] = None
        self._tick_count: int = 0
        self._provider_failure_count: int = 0
        self._oversize_failure_count: int = 0
        self._write_failure_count: int = 0
        self._last_payload_bytes: int = 0

    # -- public lifecycle -------------------------------------------

    async def run(self) -> None:
        """Top-level entry point. Wraps _refresh_loop in an in-process restart loop per line 1236."""
        logger.info(
            "outer_body_sensor_refresh starting "
            "(period=%.1fs, slot=%s, max_bytes=%d, schema_v=%d)",
            self._refresh_period_s, SLOT_NAME,
            MAX_PAYLOAD_BYTES, SCHEMA_VERSION,
        )
        try:
            self._writer = self._build_writer()
        except Exception:
            logger.critical(
                "outer_body_sensor_refresh: failed to build SeqLock writer "
                "for %s — sidecar will retry every %.1fs:\n%s",
                SLOT_NAME, _RESTART_BACKOFF_S, traceback.format_exc(),
            )
            # Even writer-build can fail (mmap permission, disk full).
            # Restart loop handles it.

        while not self._stop.is_set():
            try:
                await self._refresh_loop()
            except asyncio.CancelledError:
                logger.info("outer_body_sensor_refresh cancelled — exiting")
                raise
            except Exception:
                logger.critical(
                    "outer_body_sensor_refresh _refresh_loop crashed; "
                    "restarting after %.1fs backoff:\n%s",
                    _RESTART_BACKOFF_S, traceback.format_exc(),
                )
                # Plain asyncio.sleep — see _refresh_loop docstring re:
                # cross-event-loop Event binding hazard.
                await asyncio.sleep(_RESTART_BACKOFF_S)

        # Graceful exit
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass  # best-effort on shutdown
            self._writer = None
        logger.info(
            "outer_body_sensor_refresh stopped after %d ticks "
            "(provider_failures=%d, oversize_failures=%d, write_failures=%d)",
            self._tick_count, self._provider_failure_count,
            self._oversize_failure_count, self._write_failure_count,
        )

    async def stop(self) -> None:
        """Signal the sidecar to exit. Idempotent."""
        self._stop.set()

    # -- introspection ----------------------------------------------

    @property
    def tick_count(self) -> int:
        return self._tick_count

    @property
    def last_payload_bytes(self) -> int:
        return self._last_payload_bytes

    @property
    def provider_failure_count(self) -> int:
        return self._provider_failure_count

    @property
    def oversize_failure_count(self) -> int:
        return self._oversize_failure_count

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

    async def _refresh_loop(self) -> None:
        """Run refresh ticks until ``stop_event`` is set."""
        while not self._stop.is_set():
            tick_start = time.monotonic()

            self._refresh_and_write()
            self._tick_count += 1

            elapsed = time.monotonic() - tick_start
            sleep_for = max(0.0, self._refresh_period_s - elapsed)
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)

    def _refresh_and_write(self) -> None:
        """One refresh-and-write iteration. Catches sources-provider failure + oversize + write failure independently.
        Always attempts a write (success ⇒ fresh wall_ns; failure ⇒ observed in counters).
        """
        # Stage 1: snapshot sources (catches provider raise)
        try:
            raw = self._sources_provider()
        except Exception:
            self._provider_failure_count += 1
            if (
                self._provider_failure_count == 1
                or self._provider_failure_count % _WARN_THROTTLE_EVERY == 0
            ):
                logger.warning(
                    "outer_body_sensor_refresh sources_provider raised "
                    "(failure_count=%d, tick=%d):\n%s",
                    self._provider_failure_count, self._tick_count,
                    traceback.format_exc(),
                )
            return  # next tick retries; slot retains last successful payload

        # Stage 2: normalize to canonical source-dict shape
        sources = self._normalize_sources(raw)

        # Stage 3: encode + write
        try:
            payload = msgpack.packb(sources, use_bin_type=True)
        except (TypeError, ValueError) as exc:
            self._oversize_failure_count += 1
            logger.error(
                "outer_body_sensor_refresh msgpack encode failed "
                "(tick=%d): %s — keys=%s",
                self._tick_count, exc, sorted(sources.keys()),
            )
            return

        if len(payload) > MAX_PAYLOAD_BYTES:
            self._oversize_failure_count += 1
            logger.critical(
                "outer_body_sensor_refresh payload %dB > MAX %dB "
                "(tick=%d) — slot retains last-known. Investigate "
                "upstream source-shape drift; do NOT silently truncate.",
                len(payload), MAX_PAYLOAD_BYTES, self._tick_count,
            )
            return

        if self._writer is None:
            try:
                self._writer = self._build_writer()
            except Exception:
                self._write_failure_count += 1
                if self._write_failure_count == 1 or self._write_failure_count % _WARN_THROTTLE_EVERY == 0:
                    logger.warning(
                        "outer_body_sensor_refresh writer build failed "
                        "(failure_count=%d, tick=%d):\n%s",
                        self._write_failure_count, self._tick_count,
                        traceback.format_exc(),
                    )
                return

        try:
            self._writer.write_variable(payload)
            self._last_payload_bytes = len(payload)
        except Exception:
            self._write_failure_count += 1
            if (
                self._write_failure_count == 1
                or self._write_failure_count % _WARN_THROTTLE_EVERY == 0
            ):
                logger.warning(
                    "outer_body_sensor_refresh write_variable failed "
                    "(failure_count=%d, tick=%d):\n%s",
                    self._write_failure_count, self._tick_count,
                    traceback.format_exc(),
                )

    @staticmethod
    def _normalize_sources(raw: dict[str, Any]) -> dict[str, Any]:
        """Project raw sources dict onto the canonical SOURCE_KEYS. Missing keys → None. Extra keys dropped (keeps
        msgpack envelope shape stable for the Rust daemon's decoder).
        """
        return {key: raw.get(key) for key in SOURCE_KEYS}
