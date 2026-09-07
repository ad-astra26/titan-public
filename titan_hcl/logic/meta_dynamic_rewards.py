"""Meta-Reasoning Dynamic Rewards — accumulator + α-ramp + blended step reward."""
from __future__ import annotations

import collections
import json
import logging
import os
import threading
import time
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class DynamicRewardAccumulator:
    """Rolling-mean outcome tracker per (consumer, primitive, sub_mode)."""

    def __init__(
        self,
        alpha_ramp_enabled: bool = False,
        phase_warmup_end: int = 500,    # NEW: α=0.10 warm-up tier
        phase_0_end: int = 2000,         # was 500 — α=0.25
        phase_1_end: int = 5000,         # was 2000 — α=0.50
        phase_2_end: int = 10000,        # was 5000 — α=0.75
        phase_3_end: int = 20000,        # was 10000 — α=1.00 steady
        cold_start_n: int = 10,
        time_escape_enabled: bool = True,
        time_escape_seconds_per_step: float = 604800.0,  # 7 days
        time_escape_increment: float = 0.10,
        time_escape_cap: float = 1.0,
        save_path: Optional[str] = None,
    ):
        self._save_path = str(save_path) if save_path else None
        self._alpha_ramp_enabled = bool(alpha_ramp_enabled)
        # 5 boundaries: warmup, p0, p1, p2, p3 (5 tiers: 0.10/0.25/0.50/0.75/1.0)
        self._phase_boundaries = (
            int(phase_warmup_end),
            int(phase_0_end),
            int(phase_1_end),
            int(phase_2_end),
            int(phase_3_end),
        )
        self._cold_start_n = int(cold_start_n)

        # Time-escape hatch state
        self._time_escape_enabled = bool(time_escape_enabled)
        self._time_escape_seconds = float(time_escape_seconds_per_step)
        self._time_escape_increment = float(time_escape_increment)
        self._time_escape_cap = float(time_escape_cap)
        self._time_escape_alpha_boost = 0.0  # cumulative time-escape addition
        # Anchor for the 7-day timer. Reset on every legitimate tier
        # promotion so normal-cadence ramping doesn't double-step.
        self._last_tier_promotion_ts = time.time()
        self._last_observed_tier_index = 0  # 0=disabled, 1=warm, 2=p0, ...

        # (consumer, primitive, sub_mode) → rolling mean
        self._rolling_mean: dict = {}
        # (consumer, primitive, sub_mode) → count
        self._count: dict = {}
        # Total outcomes across all tuples (drives α ramp)
        self._total_outcomes = 0
        # Per-consumer negative-outcome rate (for monitoring)
        self._neg_count: dict = collections.Counter()
        self._pos_count: dict = collections.Counter()

        self._lock = threading.Lock()
        self._t_boot = time.time()

    # ── Outcome ingestion ───────────────────────────────────────────

    def record_outcome(
        self,
        consumer_id: str,
        primitive_sequence: list,
        sub_modes: Optional[list],
        outcome_reward: float,
    ) -> int:
        """Apply outcome to each (consumer, primitive, sub_mode) tuple in the chain. Returns the number of tuples
        updated.
        """
        try:
            reward = max(-1.0, min(1.0, float(outcome_reward)))
        except (TypeError, ValueError):
            return 0
        if not primitive_sequence:
            return 0
        modes = (list(sub_modes) if sub_modes
                 else ["_all"] * len(primitive_sequence))
        # Pad/truncate modes to match primitives
        if len(modes) < len(primitive_sequence):
            modes.extend(["_all"] * (len(primitive_sequence) - len(modes)))
        elif len(modes) > len(primitive_sequence):
            modes = modes[:len(primitive_sequence)]

        updated = 0
        with self._lock:
            for prim, mode in zip(primitive_sequence, modes):
                key = (consumer_id, prim, mode)
                n = self._count.get(key, 0)
                prev = self._rolling_mean.get(key, 0.0)
                # Incremental mean
                new_mean = prev + (reward - prev) / (n + 1)
                self._rolling_mean[key] = new_mean
                self._count[key] = n + 1
                updated += 1
            self._total_outcomes += 1
            if reward < 0:
                self._neg_count[consumer_id] += 1
            elif reward > 0:
                self._pos_count[consumer_id] += 1
        return updated

    def record_single_step(
        self,
        consumer_id: str,
        primitive: str,
        sub_mode: str,
        outcome_reward: float,
    ) -> bool:
        """Apply outcome to a single (consumer, primitive, sub_mode). Returns True on accept, False on invalid input."""
        try:
            reward = max(-1.0, min(1.0, float(outcome_reward)))
        except (TypeError, ValueError):
            return False
        if not consumer_id or not primitive or not sub_mode:
            return False
        key = (consumer_id, primitive, sub_mode)
        with self._lock:
            n = self._count.get(key, 0)
            prev = self._rolling_mean.get(key, 0.0)
            self._rolling_mean[key] = prev + (reward - prev) / (n + 1)
            self._count[key] = n + 1
            self._total_outcomes += 1
            if reward < 0:
                self._neg_count[consumer_id] += 1
            elif reward > 0:
                self._pos_count[consumer_id] += 1
        return True

    def ingest_outcome_record(self, record: dict) -> int:
        """Wire target for MetaService.outcome_sink. Expects the record shape emitted by MetaService.handle_outcome (or
        None-safe).
        """
        if not isinstance(record, dict):
            return 0
        consumer_id = record.get("consumer_id", "")
        reward = record.get("outcome_reward")
        prim = record.get("actual_primitive_used")
        seq = record.get("primitive_sequence")
        if consumer_id and seq and reward is not None:
            updated = self.record_outcome(
                consumer_id, list(seq), record.get("sub_modes"), reward)
            return 1 if updated else 0
        if consumer_id and prim and reward is not None:
            ok = self.record_single_step(consumer_id, prim, "_all", reward)
            return 1 if ok else 0
        # No primitive reported — just bump the totals.
        try:
            r = max(-1.0, min(1.0, float(reward)))
        except (TypeError, ValueError):
            return 0
        with self._lock:
            self._total_outcomes += 1
            if r < 0:
                self._neg_count[consumer_id] += 1
            elif r > 0:
                self._pos_count[consumer_id] += 1
        return 1

    # ── α ramp ──────────────────────────────────────────────────────

    def current_alpha(self) -> float:
        """Return current blend α per + -reasoning_CGN_FIX.md count-based schedule with optional time-escape additive."""
        if not self._alpha_ramp_enabled:
            return 0.0
        base = self._count_based_alpha()
        if self._time_escape_enabled:
            base = min(self._time_escape_cap,
                       base + self._compute_time_escape_boost())
        return base

    def _count_based_alpha(self) -> float:
        """5-tier count-based α (no time-escape applied)."""
        n = self._total_outcomes
        pw, p0, p1, p2, p3 = self._phase_boundaries
        if n < pw:
            return 0.10  # NEW warm-up tier
        if n < p0:
            return 0.25
        if n < p1:
            return 0.50
        if n < p2:
            return 0.75
        # n >= p2 → steady at 1.0 (count-based; time-escape can't go higher)
        return 1.0

    def _current_tier_index(self) -> int:
        """Return integer tier index for the current outcome count. 0=disabled / 1=warm_up / 2=p0 / 3=p1 / 4=p2 /
        5=steady. Used to detect tier promotions for time-escape anchor reset.
        """
        if not self._alpha_ramp_enabled:
            return 0
        n = self._total_outcomes
        pw, p0, p1, p2, p3 = self._phase_boundaries
        if n < pw:
            return 1
        if n < p0:
            return 2
        if n < p1:
            return 3
        if n < p2:
            return 4
        return 5

    def _compute_time_escape_boost(self) -> float:
        """reasoning_CGN_FIX.md time-escape hatch."""
        if not self._time_escape_enabled:
            return 0.0
        # First-call initialization: capture current tier without claiming
        # a promotion event. Only subsequent strict-greater transitions
        # count as promotions that reset the escape timer.
        current_tier = self._current_tier_index()
        if self._last_observed_tier_index == 0:
            self._last_observed_tier_index = current_tier
        elif current_tier > self._last_observed_tier_index:
            self._last_observed_tier_index = current_tier
            self._last_tier_promotion_ts = time.time()
            self._time_escape_alpha_boost = 0.0
            logger.info(
                "[DynamicRewards] α tier promoted to %d (count-based "
                "α=%.2f) — time-escape timer reset",
                current_tier, self._count_based_alpha())
            return 0.0
        # Accumulate +increment every N seconds anchored to last promotion
        elapsed = time.time() - self._last_tier_promotion_ts
        if elapsed >= self._time_escape_seconds:
            steps = int(elapsed // self._time_escape_seconds)
            new_boost = min(self._time_escape_cap,
                            steps * self._time_escape_increment)
            if new_boost > self._time_escape_alpha_boost:
                logger.info(
                    "[DynamicRewards] time-escape boost %.2f → %.2f (%d×%.2f after %.1f days since tier %d promotion at count=%d) "
                    "— plan escape hatch active",
                    self._time_escape_alpha_boost, new_boost,
                    steps, self._time_escape_increment,
                    elapsed / 86400.0, self._last_observed_tier_index,
                    self._total_outcomes)
                self._time_escape_alpha_boost = new_boost
        return self._time_escape_alpha_boost

    def current_phase(self) -> str:
        """String label for the current ramp phase — diagnostic output."""
        if not self._alpha_ramp_enabled:
            return "disabled"
        n = self._total_outcomes
        pw, p0, p1, p2, p3 = self._phase_boundaries
        if n < pw:
            return "warm_up"     # α=0.10
        if n < p0:
            return "phase_0"     # α=0.25
        if n < p1:
            return "phase_1"     # α=0.50
        if n < p2:
            return "phase_2"     # α=0.75
        return "steady"          # α=1.00

    # ── Blended step reward (call site in meta_reasoning) ───────────

    def blend_step_reward(
        self,
        static_reward: float,
        primitive: str,
        sub_mode: str,
        consumer_context: Optional[str] = None,
    ) -> float:
        """Return blended step reward"""
        alpha = self.current_alpha()
        if alpha <= 0.0 or consumer_context is None:
            return float(static_reward)
        key = (consumer_context, primitive, sub_mode)
        with self._lock:
            n = self._count.get(key, 0)
            if n < self._cold_start_n:
                return float(static_reward)
            dynamic = self._rolling_mean.get(key, 0.0)
        return (1.0 - alpha) * float(static_reward) + alpha * float(dynamic)

    # ── Stats export ────────────────────────────────────────────────

    def get_stats(self, top_n: int = 10) -> dict:
        """Snapshot for /v4/meta-service/rewards. Includes α state, phase, top-N tuples by count, per-consumer negative-
        outcome rate.
        """
        with self._lock:
            total = self._total_outcomes
            tuples_tracked = len(self._count)
            # Top N tracked tuples by observation count
            top = sorted(
                self._count.items(), key=lambda kv: -kv[1])[:top_n]
            top_list = []
            for (consumer, prim, mode), n in top:
                mean = self._rolling_mean.get((consumer, prim, mode), 0.0)
                top_list.append({
                    "consumer": consumer,
                    "primitive": prim,
                    "sub_mode": mode,
                    "n": n,
                    "rolling_mean_reward": round(mean, 4),
                })
            neg_rate = {}
            pos_rate = {}
            for c, nn in self._neg_count.items():
                nn = float(nn)
                nd = float(self._neg_count.get(c, 0) + self._pos_count.get(c, 0))
                if nd > 0:
                    neg_rate[c] = round(nn / nd, 3)
            for c, pp in self._pos_count.items():
                nn = float(pp)
                nd = float(self._neg_count.get(c, 0) + self._pos_count.get(c, 0))
                if nd > 0:
                    pos_rate[c] = round(nn / nd, 3)

        return {
            "alpha_ramp_enabled": self._alpha_ramp_enabled,
            "current_alpha": self.current_alpha(),
            "current_phase": self.current_phase(),
            "phase_boundaries": list(self._phase_boundaries),
            "total_outcomes": total,
            "tuples_tracked": tuples_tracked,
            "cold_start_n": self._cold_start_n,
            "top_by_count": top_list,
            "per_consumer_negative_rate": neg_rate,
            "per_consumer_positive_rate": pos_rate,
            "uptime_seconds": round(time.time() - self._t_boot, 1),
        }


    def save_all(self) -> bool:
        """Persist the full accumulator to ``self._save_path`` (atomic)."""
        if not self._save_path:
            return False
        with self._lock:
            payload = {
                "schema": 1,
                "total_outcomes": int(self._total_outcomes),
                # (consumer, primitive, sub_mode) tuple keys aren't JSON-
                # representable — flatten to a record list, count + mean
                # kept aligned so a partial write can't desync them.
                "tuples": [
                    {
                        "c": k[0], "p": k[1], "m": k[2],
                        "n": int(self._count.get(k, 0)),
                        "mean": float(self._rolling_mean.get(k, 0.0)),
                    }
                    for k in self._count
                ],
                "neg_count": {str(c): int(n) for c, n in self._neg_count.items()},
                "pos_count": {str(c): int(n) for c, n in self._pos_count.items()},
                "time_escape_alpha_boost": float(self._time_escape_alpha_boost),
                "last_tier_promotion_ts": float(self._last_tier_promotion_ts),
                "last_observed_tier_index": int(self._last_observed_tier_index),
                "ts": time.time(),
            }
        tmp = self._save_path + ".tmp"
        try:
            _dir = os.path.dirname(self._save_path)
            if _dir:
                os.makedirs(_dir, exist_ok=True)
            with open(tmp, "w") as f:
                json.dump(payload, f)
            os.replace(tmp, self._save_path)
            return True
        except Exception as e:
            logger.warning("[DynamicRewards] save_all failed (%s): %s",
                           self._save_path, e)
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            return False

    def load(self) -> bool:
        """Restore accumulator state from ``self._save_path`` if present."""
        if not self._save_path or not os.path.exists(self._save_path):
            return False
        try:
            with open(self._save_path) as f:
                data = json.load(f)
        except Exception as e:
            logger.warning("[DynamicRewards] load failed (%s): %s",
                           self._save_path, e)
            return False
        if not isinstance(data, dict):
            return False
        with self._lock:
            self._total_outcomes = int(data.get("total_outcomes", 0) or 0)
            self._rolling_mean = {}
            self._count = {}
            for t in (data.get("tuples") or []):
                try:
                    key = (str(t["c"]), str(t["p"]), str(t["m"]))
                    self._count[key] = int(t.get("n", 0) or 0)
                    self._rolling_mean[key] = float(t.get("mean", 0.0) or 0.0)
                except (KeyError, TypeError, ValueError):
                    continue
            self._neg_count = collections.Counter(
                {str(c): int(n) for c, n in
                 (data.get("neg_count") or {}).items()})
            self._pos_count = collections.Counter(
                {str(c): int(n) for c, n in
                 (data.get("pos_count") or {}).items()})
            self._time_escape_alpha_boost = float(
                data.get("time_escape_alpha_boost", 0.0) or 0.0)
            self._last_tier_promotion_ts = float(
                data.get("last_tier_promotion_ts", time.time())
                or time.time())
            self._last_observed_tier_index = int(
                data.get("last_observed_tier_index", 0) or 0)
        logger.info(
            "[DynamicRewards] loaded %d outcomes / %d tuples from %s "
            "(α-ramp resumes warm)",
            self._total_outcomes, len(self._count), self._save_path)
        return True
