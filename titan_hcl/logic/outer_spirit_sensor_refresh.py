"""outer_spirit_sensor_refresh — Python sensor sidecar (outer spirit)."""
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
    OUTER_SENSOR_CACHE_SPIRIT_MAX_BYTES,
    OUTER_SPIRIT_TICK_BASE_S,
)
from titan_hcl.core.state_registry import (
    RegistrySpec,
    StateRegistryWriter,
    ensure_shm_root,
)

logger = logging.getLogger(__name__)



REFRESH_PERIOD_S: float = OUTER_SPIRIT_TICK_BASE_S
MAX_PAYLOAD_BYTES: int = OUTER_SENSOR_CACHE_SPIRIT_MAX_BYTES  # 65536 (was
SLOT_NAME: str = "sensor_cache_outer_spirit"
SCHEMA_VERSION: int = 1
_WARN_THROTTLE_EVERY: int = 60
_RESTART_BACKOFF_S: float = 5.0

SOURCE_KEYS: tuple[str, ...] = (
    "agency_stats",            # → action_stats / guardian_stats / sovereignty_ratio
    "assessment_stats",        # → assessment_ext (mean_score / trend / score_variance)
    "memory_status",           # → memory_stats / social_stats.interactions
    "social_perception_stats", # → social_stats.sentiment / connection
    "art_count_500",           # → creative_stats.art_count
    "audio_count_500",         # → creative_stats.audio_count
    "uptime_seconds",          # → uptime_ratio
    "hormone_levels",          # → ANANDA[11] creative_tension
    "solana_stats",            # → SAT[0,5,7,13]
    "recovery_stats",          # → SAT[10]
    "history",                 # → CHIT[10,11,14] + ANANDA[10,11,13]
    "soul_health",             # → outer_lower_spirit 5D (sidecar pass-through)
    # Step 3 additions for P3 outer_spirit redesigned dims
    # (2 ports — ~32 stale dims need new inputs).
    "meta_cgn_stats",          # CHIT[0,3,5,6,7,13] + ANANDA[5,7,9]
    "cgn_stats",               # CHIT[5,6] + ANANDA[9]
    "memory_stats",            # CHIT[6] + ANANDA[5]
    "knowledge_graph_stats",   # CHIT[0] world_model_depth (KG node/edge counts)
    "events_teacher_stats",    # ANANDA[9] discovery_value (felt_experiences_to_action_rate)
    "jailbreak_alerts_stats",  # SAT[3] boundary_enforcement + CHIT[2] threat_discernment
    "output_verifier_stats",   # SAT[3] + CHIT[2] (rejected_24h, violation_events_24h, high_severity)
    "anchor_state",            # SAT[10,13] (consecutive_failures, anchor_count)
    "bus_stats",               # ANANDA[3] system_harmony (1 - dropped/published)
    "expression_translator_stats", # SAT[2] action_sovereignty + CHIT[28] causal_understanding
    "outer_spirit_history_stats",  # SAT[11] env_adapt + CHIT[10/14] + ANANDA[10/11/13]
    "community_engagement_stats",
    "inner_memory_stats",      # for inner_spirit cross-block (deferred to Step 9 but kept here for symmetry)
    "genesis_record_exists",   # SAT[5] origin_anchoring (boot-once filesystem check, bool)
    "world_footprint_extra_counts",  # SAT[7] world_footprint per (arweave_inscriptions + meditation_memos)
    "vocab_stats",             # ANANDA[7] capability_growth (producible_delta_24h)
    "reflex_stats",            # ANANDA[7] capability_growth (distinct_fired_24h)
    "expr_window",
    "outer_spirit_self_change",
)


SourcesProvider = Callable[[], dict[str, Any]]


# ── Sidecar class ───────────────────────────────────────────────────


class OuterSpiritSensorRefresh:
    """outer-spirit sensor refresh sidecar."""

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
        logger.info(
            "outer_spirit_sensor_refresh starting "
            "(period=%.1fs, slot=%s, max_bytes=%d, schema_v=%d)",
            self._refresh_period_s, SLOT_NAME,
            MAX_PAYLOAD_BYTES, SCHEMA_VERSION,
        )
        try:
            self._writer = self._build_writer()
        except Exception:
            logger.critical(
                "outer_spirit_sensor_refresh: failed to build SeqLock "
                "writer for %s — sidecar will retry every %.1fs:\n%s",
                SLOT_NAME, _RESTART_BACKOFF_S, traceback.format_exc(),
            )

        while not self._stop.is_set():
            try:
                await self._refresh_loop()
            except asyncio.CancelledError:
                logger.info("outer_spirit_sensor_refresh cancelled — exiting")
                raise
            except Exception:
                logger.critical(
                    "outer_spirit_sensor_refresh _refresh_loop crashed; "
                    "restarting after %.1fs backoff:\n%s",
                    _RESTART_BACKOFF_S, traceback.format_exc(),
                )
                # Plain asyncio.sleep — see _refresh_loop comment.
                await asyncio.sleep(_RESTART_BACKOFF_S)

        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None
        logger.info(
            "outer_spirit_sensor_refresh stopped after %d ticks "
            "(provider_failures=%d, oversize_failures=%d, write_failures=%d)",
            self._tick_count, self._provider_failure_count,
            self._oversize_failure_count, self._write_failure_count,
        )

    async def stop(self) -> None:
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
        while not self._stop.is_set():
            tick_start = time.monotonic()
            self._refresh_and_write()
            self._tick_count += 1

            elapsed = time.monotonic() - tick_start
            sleep_for = max(0.0, self._refresh_period_s - elapsed)
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)

    def _refresh_and_write(self) -> None:
        try:
            raw = self._sources_provider()
        except Exception:
            self._provider_failure_count += 1
            if (
                self._provider_failure_count == 1
                or self._provider_failure_count % _WARN_THROTTLE_EVERY == 0
            ):
                logger.warning(
                    "outer_spirit_sensor_refresh sources_provider raised "
                    "(failure_count=%d, tick=%d):\n%s",
                    self._provider_failure_count, self._tick_count,
                    traceback.format_exc(),
                )
            return

        sources = self._normalize_sources(raw)

        try:
            payload = msgpack.packb(sources, use_bin_type=True)
        except (TypeError, ValueError) as exc:
            self._oversize_failure_count += 1
            logger.error(
                "outer_spirit_sensor_refresh msgpack encode failed "
                "(tick=%d): %s — keys=%s",
                self._tick_count, exc, sorted(sources.keys()),
            )
            return

        if len(payload) > MAX_PAYLOAD_BYTES:
            self._oversize_failure_count += 1
            logger.critical(
                "outer_spirit_sensor_refresh payload %dB > MAX %dB "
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
                        "outer_spirit_sensor_refresh writer build failed "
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
                    "outer_spirit_sensor_refresh write_variable failed "
                    "(failure_count=%d, tick=%d):\n%s",
                    self._write_failure_count, self._tick_count,
                    traceback.format_exc(),
                )

    @staticmethod
    def _normalize_sources(raw: dict[str, Any]) -> dict[str, Any]:
        """Project raw sources dict onto the canonical SOURCE_KEYS. Missing keys → None. Extra keys dropped."""
        return {key: raw.get(key) for key in SOURCE_KEYS}
