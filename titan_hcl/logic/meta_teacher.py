"""titan_hcl/logic/meta_teacher.py — Philosopher-critic for meta-reasoning chains."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from collections import deque
from typing import Optional

from titan_hcl.logic.meta_teacher_prompts import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_VERSION,
    build_user_prompt,
)

logger = logging.getLogger("titan.meta_teacher")


class MetaTeacher:
    """Philosopher-critic evaluating meta-reasoning chains."""

    _REWARD_WEIGHT_HARD_CAP = 0.30  # safeguard — hard-coded, not just config

    def __init__(self, config: dict):
        """Build the teacher. config is the [meta_teacher] TOML section."""
        self._enabled = bool(config.get("enabled", False))
        self._sample_mode = str(config.get("sample_mode", "uncertainty_plus_random"))
        self._uncertainty_threshold = float(config.get("uncertainty_threshold", 0.4))
        self._random_rate = float(config.get("random_sample_rate", 0.15))
        self._max_per_hour = int(config.get("max_critiques_per_hour", 30))
        self._domain_floor = float(config.get("domain_balance_floor", 0.05))
        self._reward_weight_config = float(config.get("reward_weight", 0.05))
        self._reward_weight_cap = min(
            self._REWARD_WEIGHT_HARD_CAP,
            float(config.get("reward_weight_cap", 0.30)))
        self._grounding_weight = float(config.get("grounding_weight", 0.15))
        self._ramp_p1 = int(config.get("ramp_phase1_critiques", 1000))
        self._ramp_p2 = int(config.get("ramp_phase2_critiques", 1500))
        self._llm_timeout = float(config.get("llm_timeout_s", 30.0))
        self._task_key = str(config.get("task_key", "meta_teacher"))

        # Sliding 1-hour window of critique timestamps for rate cap
        self._critique_times: deque = deque()
        # Per-domain critique count in rolling 1-hour window (for balance)
        self._critique_times_by_domain: dict[str, deque] = {}
        # Adoption metrics: EMA of whether Titan adopts suggestions
        # Keyed by domain → EMA in [0, 1]. Updated externally by worker.
        self.adoption_ema_by_domain: dict[str, float] = {}
        # Total critiques issued (lifetime, load/save via worker)
        self.total_critiques: int = 0
        # Total chains observed (for sample-rate telemetry)
        self.total_observed: int = 0
        # Last-N critiques for /v4 API (in-memory, worker also persists to jsonl)
        self.recent_critiques: deque = deque(maxlen=100)
        self._critiques_24h: deque = deque()
        self._critiques_24h_cap: int = 5000

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def reward_weight_cap(self) -> float:
        return self._reward_weight_cap

    def compute_reward_weight(self) -> float:
        """Ramp schedule"""
        n = self.total_critiques
        start = self._reward_weight_config
        target = min(self._reward_weight_cap, 0.15)  # target phase-2 value
        if n < self._ramp_p1:
            w = start
        elif n < self._ramp_p2:
            span = max(1, self._ramp_p2 - self._ramp_p1)
            frac = (n - self._ramp_p1) / span
            w = start + (target - start) * frac
        else:
            w = target
        return float(min(self._reward_weight_cap, max(0.0, w)))

    def _prune_old(self, now: float) -> None:
        """Drop entries older than 1 hour from rate-cap windows."""
        cutoff = now - 3600.0
        while self._critique_times and self._critique_times[0] < cutoff:
            self._critique_times.popleft()
        for d, dq in self._critique_times_by_domain.items():
            while dq and dq[0] < cutoff:
                dq.popleft()

    def _prune_24h(self, now: float) -> None:
        """Drop critique-summary entries older than 24h from the 24h window."""
        cutoff = now - 86400.0
        while self._critiques_24h and self._critiques_24h[0][0] < cutoff:
            self._critiques_24h.popleft()

    def bootstrap_24h_window(self, data_dir: str) -> int:
        """Replay last 24h of critique entries from `data/meta_teacher/critiques.YYYYMMDD.jsonl` into the in-memory 24h
        window. One-time scan called once on worker init; steady-state appends happen in `record_critique_entry`.
        Returns count loaded.
        """
        import glob as _glob
        import json as _json
        import os as _os

        mt_dir = _os.path.join(data_dir, "meta_teacher")
        if not _os.path.isdir(mt_dir):
            return 0
        now = time.time()
        cutoff = now - 86400.0
        scan_floor_mtime = now - (25.0 * 3600.0)
        loaded = 0
        for fpath in sorted(_glob.glob(
                _os.path.join(mt_dir, "critiques.*.jsonl"))):
            try:
                if _os.path.getmtime(fpath) < scan_floor_mtime:
                    continue
                with open(fpath) as f:
                    for line in f:
                        try:
                            e = _json.loads(line)
                        except Exception:
                            continue
                        ts = float(e.get("ts", 0))
                        if ts < cutoff:
                            continue
                        self._critiques_24h.append((
                            ts,
                            bool(e.get("llm_ok", False)),
                            float(e.get("quality_score", 0.5)),
                            tuple(e.get("critique_categories") or []),
                        ))
                        loaded += 1
                        if loaded >= self._critiques_24h_cap:
                            break
            except Exception:
                continue
            if loaded >= self._critiques_24h_cap:
                break
        # Sort by ts ascending so prune-from-left works correctly.
        if self._critiques_24h:
            sorted_list = sorted(self._critiques_24h, key=lambda x: x[0])
            self._critiques_24h.clear()
            self._critiques_24h.extend(sorted_list)
        return loaded

    def _critiques_24h_aggregate(self) -> dict:
        """Compute 24h aggregates from the in-memory window."""
        now = time.time()
        self._prune_24h(now)
        snap = list(self._critiques_24h)
        total = len(snap)
        ok_24h = sum(1 for r in snap if r[1])
        failed_24h = total - ok_24h
        avg_q = (sum(r[2] for r in snap) / total) if total > 0 else 0.0
        cat_counts: dict[str, int] = {}
        for r in snap:
            for c in r[3]:
                cat_counts[c] = cat_counts.get(c, 0) + 1
        top_cats = sorted(cat_counts.items(), key=lambda x: -x[1])[:5]
        return {
            "critiques_24h": total,
            "llm_ok_24h": ok_24h,
            "llm_failed_24h": failed_24h,
            "avg_quality_score_24h": round(avg_q, 3),
            "top_critique_categories": top_cats,
        }

    def get_stats(self, memory=None) -> dict:
        """Full dashboard-ready stats payload. Combines in-memory state (this teacher + optional TeacherMemory) with 24h
        window aggregation. Replaces per-request file scans in the API endpoint per the single-writer pattern.
        """
        now = time.time()
        self._prune_old(now)
        last_ts = 0.0
        if self.recent_critiques:
            try:
                last_ts = float(self.recent_critiques[-1].get("ts", 0.0) or 0.0)
            except Exception:
                last_ts = 0.0
        per_domain: dict[str, int] = {}
        for dom, dq in self._critique_times_by_domain.items():
            per_domain[str(dom)] = len(dq)
        adoption_overall = (
            sum(self.adoption_ema_by_domain.values())
            / max(1, len(self.adoption_ema_by_domain)))
        stats: dict = {
            # Existing fields (publisher consumers already read these).
            "total_critiques": int(self.total_critiques),
            "voice_tuning_enabled": False,
            "peer_exchange_enabled": False,
            "last_critique_ts": last_ts,
            "per_domain_critiques": per_domain,
            "adoption_rate": round(adoption_overall, 4),
            "enabled": bool(self._enabled),
            "sample_mode": self._sample_mode,
            "task_key": self._task_key,
            "max_critiques_per_hour": int(self._max_per_hour),
            "reward_weight_config": float(self._reward_weight_config),
            "reward_weight_cap": float(self._reward_weight_cap),
            "grounding_weight": float(self._grounding_weight),
            "adoption_prompt_version": int(SYSTEM_PROMPT_VERSION),
            "adoption_rate_by_domain": {
                str(k): round(float(v), 4)
                for k, v in self.adoption_ema_by_domain.items()
            },
            "adoption_rate_overall": round(adoption_overall, 4),
        }
        # 24h aggregates from in-memory window.
        stats.update(self._critiques_24h_aggregate())
        # TeacherMemory snapshot — cold-tier counts + flags.
        if memory is not None:
            try:
                mem_snap = memory.snapshot()
                stats["memory_cold_tier_topics"] = int(
                    mem_snap.get("cold_tier_topics", 0))
                stats["memory_still_needs_push_count"] = int(
                    mem_snap.get("still_needs_push_count", 0))
                stats["teaching_memory_enabled"] = bool(
                    mem_snap.get("enabled", False))
            except Exception:
                stats["memory_cold_tier_topics"] = 0
                stats["memory_still_needs_push_count"] = 0
                stats["teaching_memory_enabled"] = False
        else:
            stats["memory_cold_tier_topics"] = 0
            stats["memory_still_needs_push_count"] = 0
            stats["teaching_memory_enabled"] = False
        return stats

    def should_sample(self, payload: dict, rng: Optional[random.Random] = None) -> tuple[bool, str]:
        """Decide whether to critique this chain."""
        self.total_observed += 1
        if not self._enabled:
            return False, "disabled"

        rng = rng or random
        now = time.time()
        self._prune_old(now)

        # Hard rate cap comes first
        if len(self._critique_times) >= self._max_per_hour:
            return False, "rate_cap"

        domain = str(payload.get("domain", "general"))
        chain_iql_conf = float(payload.get("chain_iql_confidence", 0.5))

        # Domain-balance boost: if any domain is under its floor and THIS chain
        # is from that starved domain, force-sample to maintain coverage.
        total_recent = max(1, len(self._critique_times))
        domain_share = (
            len(self._critique_times_by_domain.get(domain, ())) / total_recent)
        if total_recent >= 10 and domain_share < self._domain_floor:
            return True, "domain_starved"

        mode = self._sample_mode
        if mode == "random_only":
            if rng.random() < self._random_rate:
                return True, "random"
            return False, "skipped"
        if mode == "uncertainty_only":
            if chain_iql_conf < self._uncertainty_threshold:
                return True, "uncertainty"
            return False, "skipped"
        # Default: uncertainty_plus_random
        if chain_iql_conf < self._uncertainty_threshold:
            return True, "uncertainty"
        if rng.random() < self._random_rate:
            return True, "random"
        return False, "skipped"

    def _record_sample(self, payload: dict) -> None:
        """Mark that a critique was sampled (called after LLM succeeds)."""
        now = time.time()
        self._critique_times.append(now)
        domain = str(payload.get("domain", "general"))
        self._critique_times_by_domain.setdefault(domain, deque()).append(now)
        self.total_critiques += 1

    def parse_critique(
        self, llm_response: str,
        used_primitives: Optional[list] = None,
    ) -> Optional[dict]:
        """Parse LLM JSON response into a validated critique dict."""
        if not llm_response:
            return None
        # Handle LLMs that wrap JSON in code fences or prose
        text = llm_response.strip()
        # Extract first {...} block
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        try:
            quality = float(data.get("quality_score", 0.5))
            confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            return None
        cats = data.get("critique_categories") or []
        if not isinstance(cats, list):
            cats = []
        principles = data.get("principles_invoked") or []
        if not isinstance(principles, list):
            principles = []
        suggested = data.get("suggested_primitives") or []
        if not isinstance(suggested, list):
            suggested = []
        # v2: defensive filter — strip any suggested primitive that was
        # already used in the chain. v2 prompt demands "NOT USED only".
        suggested = [str(p)[:30] for p in suggested][:10]
        filtered_violations = 0
        if used_primitives is not None:
            used_set = {str(p) for p in used_primitives}
            before = len(suggested)
            suggested = [p for p in suggested if p not in used_set]
            filtered_violations = before - len(suggested)
        # Cap at 3 per v2 contract (LLMs occasionally still return more).
        if len(suggested) > 3:
            suggested = suggested[:3]
        critique_text = str(data.get("critique_text", ""))[:300]
        result = {
            "quality_score": max(0.0, min(1.0, quality)),
            "critique_categories": [str(c)[:40] for c in cats][:4],
            "critique_text": critique_text,
            "suggested_primitives": suggested,
            "confidence": max(0.0, min(1.0, confidence)),
            "principles_invoked": [str(p)[:30] for p in principles][:6],
        }
        if filtered_violations:
            result["filtered_v2_violations"] = filtered_violations
        return result

    def build_feedback_payload(
        self, payload: dict, critique: Optional[dict],
        retrieved_context_ids: Optional[list] = None,
    ) -> dict:
        """Build META_TEACHER_FEEDBACK payload from a (chain, critique) pair."""
        chain_id = int(payload.get("chain_id", 0))
        if critique is None:
            out = {
                "chain_id": chain_id,
                "quality_score": 0.5,
                "critique_categories": [],
                "critique_text": "",
                "suggested_primitives": None,
                "confidence": 0.0,
                "reward_bonus": 0.0,
                "principles_invoked": [],
                "prompt_version": SYSTEM_PROMPT_VERSION,
                "llm_ok": False,
            }
            if retrieved_context_ids:
                out["retrieved_context_ids"] = list(retrieved_context_ids)
            return out
        reward_w = self.compute_reward_weight()
        out = {
            "chain_id": chain_id,
            "quality_score": critique["quality_score"],
            "critique_categories": critique["critique_categories"],
            "critique_text": critique["critique_text"],
            "suggested_primitives": (
                critique["suggested_primitives"] or None),
            "confidence": critique["confidence"],
            "reward_bonus": reward_w,  # alpha blend weight for apply_external_reward
            "principles_invoked": critique["principles_invoked"],
            "prompt_version": SYSTEM_PROMPT_VERSION,
            "llm_ok": True,
        }
        if retrieved_context_ids:
            out["retrieved_context_ids"] = list(retrieved_context_ids)
        return out

    def build_grounding_payloads(
        self, payload: dict, critique: Optional[dict]
    ) -> list[dict]:
        """One META_TEACHER_GROUNDING per primitive in the chain."""
        if critique is None or not self._enabled:
            return []
        chain_id = int(payload.get("chain_id", 0))
        primitives = list(payload.get("primitives_used", []))
        domain = str(payload.get("domain", "general"))
        ctx = payload.get("context_summary") or {}
        label_quality = critique["quality_score"]
        # Context fingerprint: hash of domain + dominant_emotion + impasse —
        # enough to cluster "similar situations" for the β nudge.
        emotion = str(ctx.get("dominant_emotion", ""))
        impasse = str(ctx.get("impasse_state", "none"))
        ctx_fp = f"{domain}|{emotion}|{impasse}"
        return [
            {
                "chain_id": chain_id,
                "primitive_id": p,
                "label_quality": label_quality,
                "ctx_fingerprint": ctx_fp,
                "grounding_weight": self._grounding_weight,
            }
            for p in primitives
        ]

    def update_adoption(self, domain: str, adopted: bool) -> float:
        """Update adoption-rate EMA for a domain. Returns new EMA."""
        cur = self.adoption_ema_by_domain.get(domain, 0.5)
        new = 0.9 * cur + 0.1 * (1.0 if adopted else 0.0)
        self.adoption_ema_by_domain[domain] = new
        return new

    def telemetry(self) -> dict:
        """Structured telemetry for /v4/meta-teacher/status."""
        now = time.time()
        self._prune_old(now)
        recent = list(self.recent_critiques)
        avg_q = (
            sum(r.get("quality_score", 0.5) for r in recent) / max(1, len(recent)))
        cat_counts: dict[str, int] = {}
        for r in recent:
            for c in r.get("critique_categories", []):
                cat_counts[c] = cat_counts.get(c, 0) + 1
        top_cats = sorted(cat_counts.items(), key=lambda x: -x[1])[:5]
        return {
            "enabled": self._enabled,
            "prompt_version": SYSTEM_PROMPT_VERSION,
            "sample_mode": self._sample_mode,
            "critiques_lifetime": self.total_critiques,
            "observed_lifetime": self.total_observed,
            "critiques_1h": len(self._critique_times),
            "max_per_hour": self._max_per_hour,
            "avg_quality_recent": round(avg_q, 3),
            "top_critique_categories": top_cats,
            "adoption_rate_by_domain": dict(self.adoption_ema_by_domain),
            "adoption_rate_overall": (
                sum(self.adoption_ema_by_domain.values()) /
                max(1, len(self.adoption_ema_by_domain))),
            "current_reward_weight": round(self.compute_reward_weight(), 4),
            "reward_weight_cap": self._reward_weight_cap,
            "reward_weight_schedule": self._schedule_phase_name(),
            "task_key": self._task_key,
        }

    def _schedule_phase_name(self) -> str:
        if self.total_critiques < self._ramp_p1:
            return "phase_0_flat"
        if self.total_critiques < self._ramp_p2:
            return "phase_1_ramp"
        return "phase_2_stable"

    def record_critique_entry(self, entry: dict) -> None:
        """Append a full critique entry (dict) to the in-memory ring buffer."""
        self.recent_critiques.append(entry)
        try:
            self._critiques_24h.append((
                float(entry.get("ts", time.time())),
                bool(entry.get("llm_ok", False)),
                float(entry.get("quality_score", 0.5)),
                tuple(entry.get("critique_categories") or []),
            ))
            # Bound by hard cap (24h time prune happens in aggregate read).
            if len(self._critiques_24h) > self._critiques_24h_cap:
                self._critiques_24h.popleft()
        except Exception:
            pass


def build_system_prompt() -> str:
    """Return the current teacher system prompt. Indirected so worker can swap in per-session prompt variants for A/B
    testing without touching the teacher's core ( Q1 future work).
    """
    return SYSTEM_PROMPT
