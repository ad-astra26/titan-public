"""titan_hcl/health/meditation_cadence.py — worker-INDEPENDENT meditation
cadence health check (PLAN_meditation_supervision_selfheal, claim C).

The meditation overdue-watchdog (F1_F2_OVERDUE) lives INSIDE the meditation
worker. That is a monitoring blind spot: when the worker is dead / DISABLED /
its own watchdog is broken, nothing detects that meditation has stopped — the
Maker heard the 2026-07-24 incident 73h late, only when the worker respawned and
its watchdog booted and saw the 73h-old last_ts.

This plugin runs in `health_monitor_worker` (a separate always-on MANDATORY
worker) and reads the meditation SHM slot's `last_ts` DIRECTLY via
MeditationStateReader — a shared-memory file that keeps its last-written value
even after the writer dies. So a dead/stalled meditation worker is detected
regardless of the worker's own liveness. On staleness it returns DOWN +
heal_recommended → HEAL_REQUEST(dst="meditation"); if the worker cannot heal
(dead/DISABLED), the heal times out and escalates to HEALTH_HEAL_FAILED, which
now reaches the Maker (claim C1).

SPEC anchor: §9.B health_monitor_worker block. ALERT-first, self-heal-optional —
sovereign cadence is owned by the onset-v2 hard floor; this is the safety net,
not a second cadence driver.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

from titan_hcl.health import HealthCheckPlugin, HealthResult

logger = logging.getLogger("health.meditation_cadence")

# Default staleness ceiling. Meditation fires ~every 4-6h (onset-v2 min/max
# interval floor), and the in-worker watchdog already alerts overdue at ~12h
# WHILE THE WORKER IS ALIVE. This backstop sits comfortably ABOVE that so it
# fires only when the in-worker path is silent (dead/DISABLED worker) or has
# failed to resolve — no double-alerts in the common case. Config-overridable
# via [health_monitor.meditation_cadence] max_stale_hours.
_DEFAULT_MAX_STALE_HOURS = 18.0


class MeditationCadenceHealthCheck(HealthCheckPlugin):
    """Detects 'meditation has stopped' from OUTSIDE the meditation worker."""

    name = "meditation_cadence"
    applies_on = "all"          # every Titan meditates
    owning_worker = "meditation"

    # Cheap SHM read — poll every 15 min so a real stall surfaces promptly once
    # it crosses the (much larger) staleness ceiling.
    cadence_s = 900.0
    max_heal_attempts_per_24h = 4
    heal_cooldown_after_success_s = 3600.0
    heal_cooldown_after_failure_s = 1800.0

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config)
        self._max_stale_s = (
            float(self.config.get("max_stale_hours", _DEFAULT_MAX_STALE_HOURS))
            * 3600.0)
        self._reader: Any = None  # lazy — attach on first check()

    def _get_reader(self):
        if self._reader is None:
            from titan_hcl.core.state_registry import resolve_titan_id
            from titan_hcl.logic.meditation_state_reader import (
                MeditationStateReader)
            self._reader = MeditationStateReader(resolve_titan_id())
        return self._reader

    def check(self) -> list[HealthResult]:
        now = time.time()
        try:
            tracker = self._get_reader().get_tracker()
        except Exception as e:  # noqa: BLE001 — a read error is DEGRADED, not DOWN
            return [HealthResult(
                plugin=self.name, layer="cadence", status="DEGRADED",
                reason=f"reader_error:{type(e).__name__}",
                details={"exception": str(e)[:200]}, heal_recommended=False)]

        if not tracker:
            # Slot absent/unreadable — can't assess; don't false-alarm.
            return [HealthResult(
                plugin=self.name, layer="cadence", status="DEGRADED",
                reason="meditation_slot_unreadable", heal_recommended=False)]

        last_ts = float(tracker.get("last_ts", 0.0) or 0.0)
        count = int(tracker.get("count", 0) or 0)

        # No baseline yet (never meditated) — nothing to assess. Mirrors the
        # in-worker watchdog's skip-if-(last_ts=0 and count=0).
        if last_ts <= 0.0 or count <= 0:
            return [HealthResult(
                plugin=self.name, layer="cadence", status="OK",
                reason="no_baseline_yet",
                details={"count": count}, heal_recommended=False)]

        stale_s = now - last_ts
        in_med = bool(tracker.get("in_meditation", False))
        if stale_s > self._max_stale_s:
            return [HealthResult(
                plugin=self.name, layer="cadence", status="DOWN",
                reason=f"meditation_overdue_{stale_s / 3600:.1f}h",
                details={
                    "stale_hours": round(stale_s / 3600, 2),
                    "ceiling_hours": round(self._max_stale_s / 3600, 2),
                    "last_ts": last_ts,
                    "in_meditation": in_med,
                    "count": count,
                },
                heal_recommended=True)]

        return [HealthResult(
            plugin=self.name, layer="cadence", status="OK",
            reason=f"cadence_ok_{stale_s / 3600:.1f}h_since_last",
            details={"stale_hours": round(stale_s / 3600, 2),
                     "in_meditation": in_med, "count": count},
            heal_recommended=False)]

    def heal(self, last_result: HealthResult) -> tuple[str | None, dict]:
        """Request a force-meditation from the meditation worker. If the worker
        is dead/DISABLED it cannot answer → heal times out → HEALTH_HEAL_FAILED
        → Maker alert (claim C1). If alive-but-stalled and it grows a
        HEAL_REQUEST handler, it self-heals. Sovereign cadence stays owned by the
        onset-v2 hard floor — this is a nudge, not a second driver."""
        if last_result.status == "DOWN" and last_result.heal_recommended:
            return "force_meditation_cycle", {
                "reason": last_result.reason,
                "stale_hours": last_result.details.get("stale_hours"),
            }
        return None, {}


__all__ = ("MeditationCadenceHealthCheck",)
