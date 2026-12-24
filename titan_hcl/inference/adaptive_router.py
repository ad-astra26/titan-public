"""titan_hcl/inference/adaptive_router.py — Load-adaptive inference routing."""
from __future__ import annotations

import json
import logging
import os
import random
import shutil
import time
from typing import Any, Optional
from titan_hcl.core.shadow_data_dir import resolve_data_path
from titan_hcl.utils.silent_swallow import swallow_warn

logger = logging.getLogger(__name__)

_STATE_SCHEMA = 2   # v2 — adds learned per-model quality EMA to the state


def load_bucket(in_flight: int) -> str:
    """Coarse concurrency bucket (gemma sweet-spot ≈ ≤8 warm)."""
    if in_flight <= 2:
        return "low"
    if in_flight <= 5:
        return "mid"
    return "high"


class InferenceLatencyMonitor:
    """Per-model EMA of recent chat-completion latency (seconds)."""

    def __init__(self, alpha: float = 0.3) -> None:
        self._alpha = float(alpha)
        self._ema: dict[str, float] = {}
        self._warmth: dict[str, float] = {}

    def record(self, model: str, latency_s: float) -> None:
        a = self._alpha
        prev = self._ema.get(model)
        self._ema[model] = (latency_s if prev is None
                            else (1.0 - a) * prev + a * float(latency_s))

    def ema(self, model: str, default: float = 0.0) -> float:
        return self._ema.get(model, default)

    def record_warmth(self, model: str, latency_s: float) -> None:
        """R2.3 — fold a keepalive-ping latency into the model's warmth EMA."""
        a = self._alpha
        prev = self._warmth.get(model)
        self._warmth[model] = (float(latency_s) if prev is None
                               else (1.0 - a) * prev + a * float(latency_s))

    def warmth(self, model: str, default: float = 999.0) -> float:
        """R2.3 — ping-based warmth (seconds). Default HIGH = 'not confirmed warm' (no ping seen yet → don't revert into
        a possibly-cold model).
        """
        return self._warmth.get(model, default)


#: Models that spend OUTPUT tokens on internal reasoning before emitting any answer.
#: `gpt-oss` returns a populated `reasoning_content` and, on a tight budget, an EMPTY `content`.
_REASONING_MODEL_PREFIXES = ("gpt-oss",)

REASONING_MODEL_MIN_TOKENS = 512

#: Saved with every answer, so an old file means a long pause of Titan or of the router.
LESSONS_ARE_OLD_AFTER_S = 14 * 86400


def is_reasoning_model(model: str) -> bool:
    """Does this model consume its output budget on reasoning before answering?"""
    m = (model or "").lower()
    return any(m.startswith(p) for p in _REASONING_MODEL_PREFIXES)


def model_can_serve_budget(model: str, max_tokens) -> bool:
    """May `model` be given a `max_tokens` budget of this size?"""
    try:
        mt = int(max_tokens or 0)
    except (TypeError, ValueError):
        return True
    if mt <= 0:
        return True
    if not is_reasoning_model(model):
        return True
    return mt >= REASONING_MODEL_MIN_TOKENS


class AdaptiveRouter:
    """Contextual-bandit model router."""

    def __init__(self, cfg: Optional[dict] = None,
                 managed_model: str = "gemma4:31b") -> None:
        self.cfg = cfg or {}
        self.managed = managed_model
        self.ladder = list(self.cfg.get(
            "model_ladder",
            [managed_model, "gpt-oss:20b"]))
        if self.managed not in self.ladder:
            self.ladder = [self.managed] + self.ladder
        self.monitor = InferenceLatencyMonitor()
        # LEARNED per-model quality, folded from the synthesis turn-judge reward
        # (MODEL_QUALITY_FEEDBACK). Replaces the static `_qprior` once a model has
        # `min_quality_samples` observations; prior is the fallback until then.
        self._quality_ema: dict[str, float] = {}
        self._quality_n: dict[str, int] = {}
        # reward tables: {bucket: {arm: {"r": ema_reward, "n": count}}}
        self._table: dict[str, dict[str, dict]] = {}
        # flap guardrail state
        self._current_arm = managed_model
        self._switched_at = 0.0
        self._last_logged: Optional[str] = None   # log only on route change
        # quality / cost priors (B; will LEARN quality from the turn-judge).
        self._rebuild_priors()
        self._load()

    @property
    def state_path(self) -> str:
        """In Titan's data folder of now (TITAN_DATA_DIR)."""
        return resolve_data_path(str(self.cfg.get("router_state_path", "data/inference_router_state.json")))

    # ── config knobs (re-read live so config hot-reload tunes the router) ──
    def _f(self, k: str, d: float) -> float:
        try:
            return float(self.cfg.get(k, d))
        except Exception:
            return d

    def _enabled(self) -> bool:
        return bool(self.cfg.get("router_enabled", True))

    def _rebuild_priors(self) -> None:
        """Quality/cost priors indexed by ladder position — the managed head is the strongest + priciest; fallbacks
        descend. LEARNS the real quality from the turn-judge and supersedes these once a model has min_quality_samples
        obs. Single source of truth for the priors so __init__ and update_cfg agree.
        """
        _q = [1.0, 0.72, 0.66, 0.6]
        _c = [0.3, 0.7, 0.82, 0.9]   # cheaper → higher cost-reward
        self._qprior = {m: _q[min(i, len(_q) - 1)] for i, m in enumerate(self.ladder)}
        self._cprior = {m: _c[min(i, len(_c) - 1)] for i, m in enumerate(self.ladder)}

    def update_cfg(self, cfg: dict) -> None:
        """Live config hot-reload — adopt new knobs without a restart. Re-derives the offload ladder + priors so a live
        [inference.autoscale] model_ladder change actually takes effect (config_schema declares model_ladder
        reload='hot').
        """
        if not cfg:
            return
        self.cfg = cfg
        new_ladder = list(cfg.get("model_ladder", self.ladder))
        if self.managed not in new_ladder:
            new_ladder = [self.managed] + new_ladder
        if new_ladder != self.ladder:
            self.ladder = new_ladder
            self._rebuild_priors()

    def _heaviness_bucket(self, heaviness: float) -> str:
        """Coarse session-depth dim. 2-level keeps the contextual bandit's bucket space small → fast convergence; the
        reward-modulation carries the nuance (heavier ⇒ quality weighted up).
        """
        return "heavy" if float(heaviness) >= self._f("heaviness_threshold", 0.5) else "light"

    def _bucket(self, in_flight: int, is_chat: bool, heaviness: float = 0.0) -> str:
        return (f"{load_bucket(int(in_flight))}|{self._heaviness_bucket(heaviness)}"
                f"|{'chat' if is_chat else 'task'}")

    # ── the routing decision ──
    def choose(self, provider: Any, model_class: str,
               in_flight: int = 0, is_chat: bool = True,
               heaviness: float = 0.0, max_tokens=None) -> str:
        """Concrete model id for `model_class`. PASSTHROUGH (zero change) unless the router is enabled, the call is chat,
        AND the class resolves to the managed model. `heaviness` ∈ [0,1] makes the bandit keep gemma for deep sessions
        (context dim + reward-modulation). Soft-fails to the plain resolution.
        """
        base = provider.resolve_model_class(model_class)
        if not self._enabled() or not is_chat or base != self.managed:
            return base
        try:
            chosen = self._bandit_choose(int(in_flight), bool(is_chat), float(heaviness))
            if not model_can_serve_budget(chosen, max_tokens):
                logger.info(
                    "[AdaptiveRouter] %s declined for max_tokens=%s (< %d) — a reasoning model "
                    "spends this budget on reasoning and returns empty content; staying on %s",
                    chosen, max_tokens, REASONING_MODEL_MIN_TOKENS, base)
                return base
            if chosen != self._last_logged:
                # observability — log every change of routing decision (offload
                # to a fallback, or revert to gemma). Low-frequency (only on change).
                logger.info(
                    "[AdaptiveRouter] route → %s (was %s, in_flight=%d gemma_ema=%.1fs "
                    "heaviness=%.2f)",
                    chosen, self._last_logged or self.managed, int(in_flight),
                    self.monitor.ema(self.managed), float(heaviness))
                self._last_logged = chosen
            return chosen
        except Exception as e:  # noqa: BLE001
            logger.debug("[AdaptiveRouter] choose soft-fail → passthrough: %s", e)
            return base

    def _bandit_choose(self, in_flight: int, is_chat: bool,
                       heaviness: float = 0.0) -> str:
        bucket = self._bucket(in_flight, is_chat, heaviness)
        arms = self._table.get(bucket, {})
        n_total = sum(int(a.get("n", 0)) for a in arms.values())
        heavy = self._heaviness_bucket(heaviness) == "heavy"
        high_load = in_flight > int(self._f("in_flight_ceiling", 8))
        eff_eps = 0.0 if (heavy and high_load) else self._f("explore_eps", 0.08)
        if n_total < int(self._f("min_samples", 20)):
            chosen = self._heuristic(in_flight)            # cold-start prior
        elif random.random() < eff_eps:
            chosen = random.choice(self.ladder)            # bounded exploration
        else:
            chosen = max(self.ladder,
                         key=lambda m: arms.get(m, {}).get("r", 0.0))
        return self._apply_dwell(chosen)

    def _heuristic(self, in_flight: int) -> str:
        """Cold-start threshold prior: offload when gemma is saturated/cold."""
        if (in_flight > int(self._f("in_flight_ceiling", 8))
                or self.monitor.ema(self.managed) > self._f("enter_latency_s", 12.0)):
            for m in self.ladder:
                if m != self.managed:
                    return m
        return self.managed

    def _apply_dwell(self, chosen: str) -> str:
        """Flap guardrail (R2.2). Three cases for a switch off `_current_arm`: (a) revert TO gemma — hold `min_dwell` AND
        revert only when gemma is confirmed-warm (< `exit_latency`); reverting into a cold gemma re-triggers the ~60s
        spike. (c) gemma→fallback ESCALATION stays IMMEDIATE (offload the moment gemma is slow — responsiveness must
        not be dwell-blocked).
        """
        now = time.time()
        if chosen == self._current_arm:
            return chosen
        held = (now - self._switched_at) < self._f("min_dwell_s", 20.0)
        if chosen == self.managed and self._current_arm != self.managed:
            cold = (bool(self.cfg.get("keepalive_enabled", True)) and
                    self.monitor.warmth(self.managed, 999.0) > self._f("exit_latency_s", 7.0))
            if held or cold:
                return self._current_arm
        elif self._current_arm != self.managed and held:
            # (b) anti-flap between fallbacks — hold the current fallback
            return self._current_arm
        # (c) escalation (gemma→fallback) or a dwell-cleared switch — commit
        self._current_arm = chosen
        self._switched_at = now
        return chosen

    # ── the reward loop ──
    def feedback(self, model_id: str, latency_s: float,
                 in_flight: int = 0, is_chat: bool = True,
                 heaviness: float = 0.0) -> None:
        """Fold an observed completion into the monitor + the bandit reward table. `heaviness` must be the SAME value
        used at the routing decision for this turn so the reward lands in the right (load × heaviness) bucket and the
        quality-weighted composite matches the decision context.
        """
        if not self._enabled():
            return
        try:
            self.monitor.record(model_id, float(latency_s))
            bucket = self._bucket(int(in_flight), bool(is_chat), float(heaviness))
            r = self._reward(model_id, float(latency_s), bool(is_chat), float(heaviness))
            arms = self._table.setdefault(bucket, {})
            arm = arms.setdefault(model_id, {"r": r, "n": 0})
            a = 0.2
            arm["r"] = r if int(arm["n"]) == 0 else (1.0 - a) * arm["r"] + a * r
            arm["n"] = int(arm["n"]) + 1
        except Exception as e:  # noqa: BLE001
            logger.debug("[AdaptiveRouter] feedback soft-fail: %s", e)

    # ── — learned quality (turn-judge) ──
    def feedback_quality(self, model_id: str, judge_reward: float) -> None:
        """Fold a synthesis turn-judge reward for `model_id` into its quality EMA. The judge reward is in [-1, +1]
        (good/ok/poor × confidence); normalize to the [0,1] quality scale (good→1.0, ok→0.5, poor→0.0) so it is
        comparable to the static `_qprior` band it displaces. Async, off the chat hot path, soft-fail.
        """
        if not self._enabled() or not model_id:
            return
        try:
            q_obs = max(0.0, min(1.0, (float(judge_reward) + 1.0) / 2.0))
            a = self._f("quality_alpha", 0.2)
            prev = self._quality_ema.get(model_id)
            self._quality_ema[model_id] = (q_obs if prev is None
                                           else (1.0 - a) * prev + a * q_obs)
            self._quality_n[model_id] = self._quality_n.get(model_id, 0) + 1
        except Exception as e:  # noqa: BLE001
            logger.debug("[AdaptiveRouter] feedback_quality soft-fail: %s", e)

    def _q_for(self, model_id: str) -> float:
        """The quality term for the composite reward: the LEARNED EMA once the model has `min_quality_samples` judged
        turns, else the static prior (cold-start).
        """
        if (self._quality_n.get(model_id, 0) >= int(self._f("min_quality_samples", 15))
                and model_id in self._quality_ema):
            return self._quality_ema[model_id]
        return self._qprior.get(model_id, 0.6)

    def _reward(self, model_id: str, latency_s: float, is_chat: bool,
                heaviness: float = 0.0) -> float:
        sfx = "chat" if is_chat else "task"
        wl = self._f(f"w_latency_{sfx}", 0.6 if is_chat else 0.25)
        wq = self._f(f"w_quality_{sfx}", 0.3 if is_chat else 0.55)
        wc = self._f(f"w_cost_{sfx}", 0.1 if is_chat else 0.2)
        target = self._f(f"target_latency_{sfx}_s", 12.0 if is_chat else 40.0)
        h = max(0.0, min(1.0, float(heaviness)))
        wq = wq * (1.0 + h * self._f("heaviness_quality_boost", 1.0))
        target = target * (1.0 + h * self._f("heaviness_latency_relax", 1.5))
        responsiveness = max(1e-6, target) / (max(1e-6, target) + max(0.0, latency_s))
        q = self._q_for(model_id)          # learned quality, prior as fallback
        c = self._cprior.get(model_id, 0.5)
        return wl * responsiveness + wq * q + wc * c

    # ── persistence ──
    def _load(self) -> None:
        try:
            if os.path.exists(self.state_path):
                d = json.load(open(self.state_path))
                # Accept v1 AND v2 — a v1 file (bandit table only) upgrades in place;
                # its learned buckets are preserved, quality starts empty (re-learns).
                if int(d.get("schema", 0)) in (1, _STATE_SCHEMA):
                    self._table = d.get("buckets", {}) or {}
                    if time.time() - os.path.getmtime(self.state_path) > LESSONS_ARE_OLD_AFTER_S:
                        self._learn_latency_again()
                    self._quality_ema = d.get("quality_ema", {}) or {}
                    self._quality_n = d.get("quality_n", {}) or {}
        except Exception as e:  # noqa: BLE001
            logger.debug("[AdaptiveRouter] state load failed (fresh start): %s", e)

    def _learn_latency_again(self) -> None:
        """The provider's speed of months ago says nothing about today: every arm starts counting anew, so the cold-start
        prior decides until `min_samples`. What was learned about quality stays; the old file is kept beside the new
        one.
        """
        day = time.strftime("%Y%m%d", time.gmtime(os.path.getmtime(self.state_path)))
        shutil.copy2(self.state_path, f"{self.state_path}.{day}")
        for arms in self._table.values():
            for arm in arms.values():
                arm["n"] = 0
        logger.info("[AdaptiveRouter] lessons of %s are too old: learning the models' speed again", day)

    def save(self) -> None:
        try:
            d = os.path.dirname(self.state_path)
            if d:
                os.makedirs(d, exist_ok=True)
            tmp = self.state_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"schema": _STATE_SCHEMA, "buckets": self._table,
                           "quality_ema": self._quality_ema,
                           "quality_n": self._quality_n}, f)
            os.replace(tmp, self.state_path)
        except Exception as e:  # noqa: BLE001
            swallow_warn('[AdaptiveRouter] state save failed', e,
                         key="inference.adaptive_router.state_save_failed", throttle=100)
