"""titan_hcl/logic/chain_iql.py —."""

from __future__ import annotations

import json
import logging
import math
import os
import random
from collections import deque
from typing import Any

import numpy as np

from titan_hcl.logic.task_embedding import (
    encode_task,
    extract_chain_template,
    template_to_primitive_list,
)
from titan_hcl.utils.silent_swallow import swallow_warn

logger = logging.getLogger("titan.chain_iql")


# ── Q-Network (pure numpy MLP) ────────────────────────────────────


class ChainTemplateQNet:
    """Q(task_embedding, template_id) → predicted task_success in [0, 1]."""

    def __init__(
        self,
        task_dim: int = 32,
        template_count: int = 50,
        template_emb_dim: int = 16,
        hidden: int = 64,
        lr: float = 0.001,
    ):
        self.task_dim = task_dim
        self.template_count = template_count
        self.template_emb_dim = template_emb_dim
        self.hidden = hidden
        self.lr = lr
        rng = np.random.default_rng(0)
        # Embedding table for chain templates
        self.template_emb = rng.standard_normal(
            (template_count, template_emb_dim)
        ).astype(np.float32) * 0.1
        # MLP weights — He initialization
        in_dim = task_dim + template_emb_dim
        self.w1 = rng.standard_normal((in_dim, hidden)).astype(np.float32) * math.sqrt(2.0 / in_dim)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.w2 = rng.standard_normal((hidden, 1)).astype(np.float32) * math.sqrt(2.0 / hidden)
        self.b2 = np.zeros(1, dtype=np.float32)
        self.total_updates = 0

    def forward(
        self,
        task_emb: np.ndarray,
        template_id: int,
    ) -> tuple[float, dict]:
        """Forward pass. Returns (Q value, intermediate cache for backward)."""
        if template_id < 0 or template_id >= self.template_count:
            template_id = template_id % self.template_count
        t_emb = self.template_emb[template_id]
        x = np.concatenate([task_emb.astype(np.float32), t_emb])
        z1 = x @ self.w1 + self.b1
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ self.w2 + self.b2
        cache = {
            "x": x, "z1": z1, "h1": h1, "z2": z2,
            "template_id": template_id, "t_emb": t_emb,
        }
        return float(z2[0]), cache

    def predict(self, task_emb: np.ndarray, template_id: int) -> float:
        """Inference-only forward. Returns clipped Q in [0, 1]."""
        q, _ = self.forward(task_emb, template_id)
        return float(max(0.0, min(1.0, q)))

    def train_step(
        self,
        task_emb: np.ndarray,
        template_id: int,
        target: float,
    ) -> float:
        """Single SGD update on MSE loss. Returns the loss value."""
        q, cache = self.forward(task_emb, template_id)
        # Loss = 0.5 * (q - target)^2 → dL/dq = (q - target)
        d_q = q - float(target)
        loss = 0.5 * d_q * d_q

        # Backward through w2/b2
        d_z2 = np.array([d_q], dtype=np.float32)
        d_w2 = cache["h1"].reshape(-1, 1) @ d_z2.reshape(1, -1)
        d_b2 = d_z2

        # Backward through w1/b1 (ReLU)
        d_h1 = d_z2 @ self.w2.T
        d_z1 = d_h1 * (cache["z1"] > 0).astype(np.float32)
        d_w1 = cache["x"].reshape(-1, 1) @ d_z1.reshape(1, -1)
        d_b1 = d_z1

        # Backward through input → template_emb gradient
        d_x = d_z1 @ self.w1.T
        d_t_emb = d_x[self.task_dim:]

        # SGD update with gradient clipping (norm 1.0)
        for g in (d_w1, d_w2, d_t_emb):
            n = float(np.linalg.norm(g))
            if n > 1.0:
                g *= (1.0 / n)
        self.w1 -= self.lr * d_w1
        self.b1 -= self.lr * d_b1
        self.w2 -= self.lr * d_w2
        self.b2 -= self.lr * d_b2
        self.template_emb[cache["template_id"]] -= self.lr * d_t_emb
        self.total_updates += 1
        return float(loss)

    def to_dict(self) -> dict:
        return {
            "task_dim": self.task_dim,
            "template_count": self.template_count,
            "template_emb_dim": self.template_emb_dim,
            "hidden": self.hidden,
            "lr": self.lr,
            "total_updates": self.total_updates,
            "template_emb": self.template_emb.tolist(),
            "w1": self.w1.tolist(),
            "b1": self.b1.tolist(),
            "w2": self.w2.tolist(),
            "b2": self.b2.tolist(),
        }

    def from_dict(self, d: dict) -> None:
        saved_emb = np.array(d.get("template_emb", []), dtype=np.float32)
        if saved_emb.size == 0:
            return
        saved_count = saved_emb.shape[0]
        if saved_count == self.template_count:
            self.template_emb = saved_emb
        elif saved_count < self.template_count:
            rng = np.random.default_rng(42)
            pad = rng.standard_normal(
                (self.template_count - saved_count, self.template_emb_dim)
            ).astype(np.float32) * 0.1
            self.template_emb = np.concatenate([saved_emb, pad], axis=0)
        else:
            # Saved is larger than current (config shrunk) — truncate.
            self.template_emb = saved_emb[: self.template_count]
        self.w1 = np.array(d["w1"], dtype=np.float32)
        self.b1 = np.array(d["b1"], dtype=np.float32)
        self.w2 = np.array(d["w2"], dtype=np.float32)
        self.b2 = np.array(d["b2"], dtype=np.float32)
        self.total_updates = int(d.get("total_updates", 0))


# ── Chain IQL Manager ─────────────────────────────────────────────


class ChainIQL:
    """Manages chain-level Q-net training, template registry, and best-template lookup."""

    def __init__(self, dna: dict | None = None, save_dir: str = "./data/reasoning"):
        dna = dna or {}
        self._task_dim = int(dna.get("task_embedding_dim", 32))
        self._template_max = int(dna.get("chain_template_max_count", 500))
        self._lr = float(dna.get("chain_qnet_lr", 0.001))
        self._buffer_size = int(dna.get("chain_iql_buffer_size", 1000))
        self._blend_alpha = float(dna.get("chain_blend_alpha", 0.5))
        self._enabled = bool(dna.get("chain_iql_enabled", True))
        self._ucb_c = float(dna.get("chain_iql_ucb_c", 0.3))

        self.qnet = ChainTemplateQNet(
            task_dim=self._task_dim,
            template_count=self._template_max,
            lr=self._lr,
        )
        # Template registry: template_string → integer id (slot in qnet.template_emb)
        self.template_registry: dict[str, int] = {}
        self._template_last_seen: dict[int, float] = {}
        self._template_visits: dict[int, int] = {}
        # Buffer of (task_emb, template_id, task_success, primitives, domain)
        self.buffer: deque = deque(maxlen=self._buffer_size)
        # counter for external rewards that arrived after buffer
        # eviction (expected late-drop case). Exposed in get_stats() for tuning.
        self._external_reward_late_drops = 0
        self._lru_evictions = 0
        # Save path
        self._save_path = os.path.join(save_dir, "chain_iql.json")
        os.makedirs(save_dir, exist_ok=True)
        self.load()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def blend_alpha(self) -> float:
        return self._blend_alpha

    def get_or_assign_template_id(self, template: str, now: float | None = None) -> int:
        """Look up the int id for a template string. Assigns a new slot if novel."""
        import time as _time
        if now is None:
            now = _time.time()
        if template in self.template_registry:
            tid = self.template_registry[template]
            self._template_last_seen[tid] = now
            return tid
        if len(self.template_registry) < self._template_max:
            new_id = len(self.template_registry)
            self.template_registry[template] = new_id
            self._template_last_seen[new_id] = now
            self._template_visits[new_id] = 0
            return new_id
        # Registry full — evict least-recently-seen template, recycle its slot.
        if not self._template_last_seen:
            # Defensive: registry full but bookkeeping missing (pre-v2 state).
            # Rebuild from current registry with now() timestamps.
            for t, tid in self.template_registry.items():
                self._template_last_seen[tid] = now
                self._template_visits.setdefault(tid, 0)
        lru_tid = min(self._template_last_seen, key=self._template_last_seen.get)
        # Find the old template string that owns lru_tid.
        old_template = next(
            (t for t, tid in self.template_registry.items() if tid == lru_tid),
            None,
        )
        if old_template is not None:
            del self.template_registry[old_template]
        # Reset embedding for the recycled slot so new template doesn't inherit
        # the evicted template's learned representation (fresh start).
        try:
            rng = np.random.default_rng(lru_tid + int(now))
            self.qnet.template_emb[lru_tid] = (
                rng.standard_normal(self.qnet.template_emb_dim).astype(np.float32) * 0.1
            )
        except Exception as _swallow_exc:
            swallow_warn('[logic.chain_iql] ChainIQL.get_or_assign_template_id: rng = np.random.default_rng(lru_tid + int(now))', _swallow_exc,
                         key='logic.chain_iql.ChainIQL.get_or_assign_template_id.line303', throttle=100)
        self.template_registry[template] = lru_tid
        self._template_last_seen[lru_tid] = now
        self._template_visits[lru_tid] = 0
        self._lru_evictions += 1
        return lru_tid

    def record_chain_outcome(
        self,
        task_emb: np.ndarray,
        chain: list,
        task_success: float,
        primitives: list[str],
        domain: str,
        chain_id: int = -1,
    ) -> None:
        """Add a completed chain outcome to the training buffer."""
        if not self._enabled:
            return
        template = extract_chain_template(chain)
        if not template:
            return
        template_id = self.get_or_assign_template_id(template)
        import time as _time
        self._template_visits[template_id] = self._template_visits.get(template_id, 0) + 1
        self._template_last_seen[template_id] = _time.time()
        self.buffer.append({
            "task_emb": task_emb.tolist() if isinstance(task_emb, np.ndarray) else list(task_emb),
            "template": template,
            "template_id": template_id,
            "task_success": float(max(0.0, min(1.0, task_success))),
            "primitives": list(primitives),
            "domain": str(domain or "general"),
            "chain_id": int(chain_id),
        })

    def apply_external_reward(
        self,
        chain_id: int,
        external_reward: float,
        alpha: float,
    ) -> bool:
        """"""
        if not self._enabled or chain_id < 0:
            return False
        ext = float(max(0.0, min(1.0, external_reward)))
        a = float(max(0.0, min(1.0, alpha)))
        # Newest → oldest: external rewards correlate with recent chains
        for i in range(len(self.buffer) - 1, -1, -1):
            entry = self.buffer[i]
            if entry.get("chain_id", -1) == chain_id:
                old = float(entry["task_success"])
                entry["task_success"] = old * (1.0 - a) + ext * a
                entry["external_applied"] = True
                return True
        self._external_reward_late_drops += 1
        return False

    def query_best_template(
        self,
        task_emb: np.ndarray,
        min_q: float = 0.0,
    ) -> tuple[str | None, float]:
        """Return (best_template_string, q_value) for the given task embedding."""
        if not self._enabled or not self.template_registry:
            return None, 0.0
        total_visits = max(1, sum(self._template_visits.values()) or 1)
        log_total = math.log(total_visits + 1)
        c = max(0.0, self._ucb_c)
        best_template = None
        best_score = -1e9
        best_q = 0.0
        for template, tid in self.template_registry.items():
            q = self.qnet.predict(task_emb, tid)
            n = max(1, self._template_visits.get(tid, 0))
            ucb_bonus = c * math.sqrt(log_total / n) if c > 0 else 0.0
            score = q + ucb_bonus
            if score > best_score:
                best_score = score
                best_template = template
                best_q = q
        if best_q < min_q:
            return None, 0.0
        return best_template, best_q

    def query_top_k_templates(
        self,
        task_emb: np.ndarray,
        k: int = 3,
        min_q: float = 0.0,
    ) -> list[tuple[str, float]]:
        """Return top-K templates sorted by Q descending (META-CGN)."""
        if not self._enabled or not self.template_registry:
            return []
        scored: list[tuple[str, float]] = []
        for template, tid in self.template_registry.items():
            q = self.qnet.predict(task_emb, tid)
            if q >= min_q:
                scored.append((template, float(q)))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:max(1, k)]

    def template_visit_count(self, template: str) -> int:
        """Count buffer entries associated with this template (for λ compute)."""
        tid = self.template_registry.get(template)
        if tid is None:
            return 0
        return sum(1 for e in self.buffer if e.get("template_id") == tid)

    def consolidate_during_dream(self, batch_size: int = 32) -> dict:
        """Train the Q-net on a STRATIFIED batch from the buffer."""
        if not self._enabled or len(self.buffer) < batch_size:
            return {"trained": False, "buffer_size": len(self.buffer)}

        # Group buffer entries by template_id (preserves identity)
        by_tid: dict[int, list] = {}
        for entry in self.buffer:
            tid = entry.get("template_id", -1)
            by_tid.setdefault(tid, []).append(entry)

        num_templates = len(by_tid)
        if num_templates == 0:
            return {"trained": False, "buffer_size": len(self.buffer)}

        # Stratified sample: aim for batch_size / num_templates per group
        per_template = max(1, batch_size // num_templates)
        batch: list = []
        for tid, items in by_tid.items():
            n_take = min(per_template, len(items))
            batch.extend(random.sample(items, n_take))

        # Top up with uniform random remainder (rare templates may have
        # undersupplied; we still want a full batch_size)
        if len(batch) < batch_size:
            # Use id() to avoid double-sampling the same dict entry
            sampled_ids = {id(s) for s in batch}
            remainder = [s for s in self.buffer if id(s) not in sampled_ids]
            if remainder:
                n_extra = min(batch_size - len(batch), len(remainder))
                batch.extend(random.sample(remainder, n_extra))

        # Truncate if num_templates > batch_size (rare; would mean very
        # diverse buffer and small batch)
        if len(batch) > batch_size:
            batch = random.sample(batch, batch_size)

        total_loss = 0.0
        for sample in batch:
            task_emb = np.array(sample["task_emb"], dtype=np.float32)
            tid = int(sample["template_id"])
            target = float(sample["task_success"])
            loss = self.qnet.train_step(task_emb, tid, target)
            total_loss += loss

        avg_loss = total_loss / max(1, len(batch))
        return {
            "trained": True,
            "samples": len(batch),
            "avg_loss": round(avg_loss, 6),
            "buffer_size": len(self.buffer),
            "template_count": len(self.template_registry),
            "total_updates": self.qnet.total_updates,
            "stratified_groups": num_templates,
        }

    def get_stats(self) -> dict:
        visits = list(self._template_visits.values())
        min_v = min(visits) if visits else 0
        max_v = max(visits) if visits else 0
        return {
            "enabled": self._enabled,
            "buffer_size": len(self.buffer),
            "template_count": len(self.template_registry),
            "template_max": self._template_max,
            "total_updates": self.qnet.total_updates,
            "blend_alpha": self._blend_alpha,
            "external_reward_late_drops": self._external_reward_late_drops,
            "lru_evictions": self._lru_evictions,
            "ucb_c": self._ucb_c,
            "visit_range": [min_v, max_v],
            "visit_sum": sum(visits),
        }

    def save(self) -> None:
        try:
            payload = {
                "qnet": self.qnet.to_dict(),
                "template_registry": self.template_registry,
                "buffer": list(self.buffer),
                "template_last_seen": self._template_last_seen,
                "template_visits": self._template_visits,
                "lru_evictions": self._lru_evictions,
                "schema_version": 2,
            }
            tmp = self._save_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(payload, f)
            os.replace(tmp, self._save_path)
        except Exception as e:
            logger.warning("[ChainIQL] Save error: %s", e)

    def load(self) -> None:
        if not os.path.exists(self._save_path):
            return
        try:
            with open(self._save_path) as f:
                payload = json.load(f)
            self.qnet.from_dict(payload.get("qnet", {}))
            self.template_registry = dict(payload.get("template_registry", {}))
            saved_buffer = payload.get("buffer", [])
            self.buffer = deque(saved_buffer, maxlen=self._buffer_size)
            raw_last_seen = payload.get("template_last_seen", {})
            self._template_last_seen = {int(k): float(v) for k, v in raw_last_seen.items()}
            raw_visits = payload.get("template_visits", {})
            self._template_visits = {int(k): int(v) for k, v in raw_visits.items()}
            self._lru_evictions = int(payload.get("lru_evictions", 0))
            # Migration: if v1 state (no LRU/visits), rebuild from buffer.
            if not self._template_visits and self.buffer:
                import time as _time
                now = _time.time()
                for entry in self.buffer:
                    tid = entry.get("template_id", -1)
                    if tid >= 0:
                        self._template_visits[tid] = self._template_visits.get(tid, 0) + 1
                        self._template_last_seen[tid] = now
                logger.info("[ChainIQL] v1→v2 migration: rebuilt %d visit counts from buffer",
                            len(self._template_visits))
            logger.info(
                "[ChainIQL] Loaded v%d: templates=%d/%d, buffer=%d, updates=%d, "
                "visits_range=[%d,%d], lru_evictions=%d, ucb_c=%.2f",
                payload.get("schema_version", 1),
                len(self.template_registry), self._template_max,
                len(self.buffer), self.qnet.total_updates,
                min(self._template_visits.values()) if self._template_visits else 0,
                max(self._template_visits.values()) if self._template_visits else 0,
                self._lru_evictions, self._ucb_c,
            )
        except Exception as e:
            logger.warning("[ChainIQL] Load error: %s", e)
