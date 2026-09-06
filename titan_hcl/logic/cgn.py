"""
Concept Grounding Network (CGN) — Higher Cognitive Kernel for Titan.

Layer 3 in the cognitive stack: sits between sensory grounding (MSL, 132D state)
and abstract reasoning. Implements a single concept grounding algorithm shared
across all higher cognitive consumers (language, reasoning, creative, social).

Design: Shared V(s) value net (what states are good for concept learning) +
per-consumer policy nets (what to DO about a concept in each domain) +
per-consumer Q(s,a) nets. Dream-consolidated from a shared replay buffer.

Learner (two selectable paths, `cgn_iql_enabled` DNA flag):
  • legacy (flag off, default): advantage-REINFORCE policy + MC value net.
  • canonical IQL (flag on, RFP_cgn_canonical_iql_upgrade): expectile-V
    regression + Bellman-Q backup with V(s') (never max_a Q) + advantage-
    weighted policy extraction (AWR). Multi-step over the per-concept,
    per-consumer grounding trajectory (s' = the concept's next grounding).
    Trains on the periodic offline batch consolidation (every N transitions)
    + the dream pass; the per-outcome online micro-step is frozen (s' unknown
    at record time). All updates read only the buffer (offline-stable).

ADDITIVE: If CGN fails, consumers fall back to their legacy paths.
CGN enhances and optimizes — never blocks.

First consumer: language (word grounding, associations, tensor seeding).
Future consumers: abstract_reasoning, creative, social.

D-SPEC-78 (SPEC v1.20.0): pure data classes EXTRACTED to `cgn_types.py`
to break the implicit torch dependency for non-torch callers (arc/session.py
grounding, haov_causal_generator type hints). New callers needing just the
data structures should import from `cgn_types` directly; importing from
`cgn` here pulls torch (libtorch + libtriton, ~100MB mmap cost). Only
`cgn_worker` + `sage` should hit this module.

See: titan-docs/rFP_concept_grounding_network.md
     titan-docs/rFP_chat_streaming_safety_first_ovg_async.md §9.1 Chunk α
"""

import json
import logging
import math
import os
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from titan_hcl.utils.silent_swallow import swallow_warn
from titan_hcl.logic.haov_causal_generator import CausalGeneratorRegistry

# D-SPEC-78: re-export pure data classes from cgn_types for back-compat.
# Direct callers should import from cgn_types to avoid torch load.
from titan_hcl.logic.cgn_types import (  # noqa: F401  (re-export)
    ConceptFeatures,
    SensoryContext,
    GroundingAction,
    CGNConsumerConfig,
    CGNTransition,
    GeneralizedHypothesis,
    GeneralizedHAOVTracker,
    FELT_EMA_ALPHA,
    felt_ema,
    normalize_neuromods,
)

logger = logging.getLogger("titan.cgn")


# ── Neural Networks ─────────────────────────────────────────────────────────


class SharedValueNet(nn.Module):
    """V(s) — estimates value of current grounding state. Shared across consumers."""

    def __init__(self, input_dim: int = 30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 48),
            nn.LayerNorm(48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ConsumerActionNet(nn.Module):
    """π(a|s) — per-consumer policy. Selects grounding action + continuous params.

    NOTE: this is the POLICY net (emits action logits), NOT a Q-value net. The
    learned action-value function Q(s,a) lives in ConsumerQNet below (added by
    RFP_cgn_canonical_iql_upgrade for canonical IQL). The old "Q(s,a)" docstring
    here was inaccurate — under legacy REINFORCE the only value net was V(s) and
    the advantage used raw reward as the Q proxy.
    """

    def __init__(self, input_dim: int = 30, action_dims: int = 8):
        super().__init__()
        self.action_dims = action_dims
        # Action selection head
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 12),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(12, action_dims)
        # Continuous parameter heads (4 outputs per action)
        self.param_head = nn.Linear(12, 4)  # conf_delta, plasticity, assoc_delta, ctx_weight

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        action_logits = self.action_head(features)
        params = torch.sigmoid(self.param_head(features))  # All in [0, 1]
        return action_logits, params


class ConsumerQNet(nn.Module):
    """Q(s,a) — per-consumer action-value net (canonical IQL).

    Outputs one Q-value per discrete grounding action (action_dims). Trained by
    Bellman backup toward r + γ·V(s') (RFP_cgn_canonical_iql_upgrade §1.2); a
    Polyak-averaged target copy supplies the V-expectile regression target.
    Only used/trained when cgn_iql_enabled — additive, the legacy path never
    references it. Mirrors ConsumerActionNet's backbone width (30→24→12).
    """

    def __init__(self, input_dim: int = 30, action_dims: int = 8):
        super().__init__()
        self.action_dims = action_dims
        self.net = nn.Sequential(
            nn.Linear(input_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 12),
            nn.ReLU(),
            nn.Linear(12, action_dims),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (B, action_dims) Q-values


def _grow_linear_out(layer: "nn.Linear", new_out: int) -> "nn.Linear":
    """Return a NEW nn.Linear with the same in_features but `new_out` (≥ old)
    output features — the existing rows COPIED, the appended rows ZERO-init.

    RFP_affective_grounding_loop §7.D (D.4) primitive: grows a discrete-action
    output head by one (emot 8→9 for MAKER_PRESENCE) while preserving every
    learned weight for the existing actions; the appended action starts neutral
    (zero logit / zero Q) and learns from its own evidence (the same additive
    zero-init-append the affective FEATURE_DIM migration used)."""
    old_out, in_f = int(layer.weight.shape[0]), int(layer.weight.shape[1])
    new_layer = nn.Linear(in_f, int(new_out))
    with torch.no_grad():
        new_layer.weight.zero_()
        new_layer.bias.zero_()
        new_layer.weight[:old_out].copy_(layer.weight)
        new_layer.bias[:old_out].copy_(layer.bias)
    return new_layer


# ── Transition Buffer ─────────────────────────��─────────────────────────────


#: What counts as a REWARDED transition for impasse purposes — the bar a consumer must
#: clear to be considered "making progress". Named because it is a load-bearing fact shared
#: by two sites that MUST agree: `detect_impasse` (does the impasse fire?) and
#: `verify_impasse_resolution` (has it cleared?). It is also implicitly assumed by every
#: consumer that emits CGN rewards — 2026-09-06 two of language's five emitters were capped
#: at exactly this value against a STRICT `>`, so their best possible outcome was
#: indistinguishable from total failure and the consumer could never exit "stuck".
#: ⚠️ NOT the same fact as the `> 0.05` in `_cross_consumer_insight` (cgn.py:~1053), which
#: asks "is this outcome notable enough to share with peers". Same number, different
#: question — deliberately left as its own literal rather than unified by coincidence.
PROGRESS_REWARD_THRESHOLD: float = 0.05


class TransitionBuffer:
    """Shared buffer with per-consumer sub-views. FAIR per-consumer eviction.

    §7.D-A2 (formation-layer): the old global-FIFO eviction let a high-rate
    consumer (meta ~8242 lifetime) crowd low-rate ones (emotional/language/
    self_model) out of the shared buffer, so `get_consumer_transitions` returned
    < 10 for them and `detect_impasse` (≥10) + the causal generator never fired —
    dormancy that no amount of correct per-consumer wiring could fix. Eviction now
    drops the OLDEST transition of the MOST-REPRESENTED consumer, so every
    consumer retains roughly `max_size / n_active_consumers` recent transitions —
    well above the formation thresholds — regardless of others' volume. Parameter-
    free (emergence over a hand-tuned per-consumer cap).
    """

    def __init__(self, max_size: int = 2000):
        self.max_size = max_size
        self._buffer: List[CGNTransition] = []

    def add(self, transition: CGNTransition) -> None:
        self._buffer.append(transition)
        if len(self._buffer) > self.max_size:
            # Fair eviction: remove the oldest transition belonging to whichever
            # consumer currently has the most in the buffer (never a low-rate
            # consumer while a higher-rate one has any). Preserves chronological
            # order for the survivors.
            counts: Dict[str, int] = {}
            for t in self._buffer:
                counts[t.consumer] = counts.get(t.consumer, 0) + 1
            dominant = max(counts, key=counts.get)
            for i, t in enumerate(self._buffer):
                if t.consumer == dominant:
                    del self._buffer[i]
                    break

    def get_consumer_transitions(self, consumer: str,
                                 max_count: int = 1000) -> List[CGNTransition]:
        result = [t for t in self._buffer if t.consumer == consumer]
        return result[-max_count:]

    def get_all(self, max_count: int = 2000) -> List[CGNTransition]:
        return self._buffer[-max_count:]

    def mark_consolidated(self) -> None:
        for t in self._buffer:
            t._consolidated = True

    def size(self) -> int:
        return len(self._buffer)

    def consumer_sizes(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for t in self._buffer:
            counts[t.consumer] = counts.get(t.consumer, 0) + 1
        return counts


# ── Core CGN Class ──────────────────────────────────────────────────────────


# PERSISTENCE_BY_DESIGN: ConceptGroundingNetwork._value_net / _action_nets /
# _consumer_freq / _concept_journeys / _surprise_buffer / _haov_trackers
# persist via _save_state → cgn_state.pt (torch.load/save) and are restored
# via _load_state_dict / dict mutation patterns the AST scanner can't
# statically trace as direct self-assignments.
class ConceptGroundingNetwork:
    """Higher Cognitive Kernel — single concept grounding algorithm for all consumers.

    ADDITIVE design: if this fails, consumers fall back to legacy paths.
    """

    # Action parameter ranges (mapped from sigmoid [0,1])
    CONF_DELTA_RANGE = (-0.05, 0.10)
    PLASTICITY_RANGE = (0.0, 0.5)
    ASSOC_DELTA_RANGE = (-0.1, 0.2)
    CTX_WEIGHT_RANGE = (0.0, 1.0)

    def __init__(self, db_path: str = "./data/inner_memory.db",
                 state_dir: str = "./data/cgn",
                 value_lr: float = 1e-4,
                 policy_lr: float = 3e-4,
                 gamma: float = 0.99,
                 haov_config: dict = None,
                 causal_generator_config: dict = None,
                 iql_config: dict = None):
        self._db_path = db_path
        self._state_dir = state_dir
        self._gamma = gamma
        self._haov_config = haov_config or {}

        # ── Canonical IQL learner (RFP_cgn_canonical_iql_upgrade) ──────────
        # ADDITIVE + reversible (INV-CGN-IQL-3): when disabled the legacy
        # advantage-REINFORCE path (_train_value_net / _train_consumer_policy)
        # runs unchanged. When enabled the dream consolidation routes through
        # _train_iql (expectile-V + Bellman-Q-with-V + AWR-policy), multi-step
        # over the per-concept/per-consumer grounding trajectory.
        _iql = iql_config or {}
        self._iql_enabled = bool(_iql.get("enabled", False))
        self._iql_tau = float(_iql.get("tau", 0.7))      # expectile asymmetry
        self._iql_beta = float(_iql.get("beta", 3.0))    # AWR temperature
        self._iql_adv_clip = float(_iql.get("adv_clip", 100.0))  # AWR weight cap
        self._iql_polyak = float(_iql.get("polyak", 0.005))      # target EMA τ
        self._iql_gamma = float(_iql.get("gamma", gamma))        # Bellman discount
        # per-consumer Q(s,a) + slow target copy (built in register_consumer)
        self._q_nets: Dict[str, ConsumerQNet] = {}
        self._q_targets: Dict[str, ConsumerQNet] = {}
        self._q_optimizers: Dict[str, torch.optim.Adam] = {}
        self._policy_lr = policy_lr
        self._online_iql_count = 0  # throttled-telemetry counter (awake IQL batches)
        # H.4 Phase 1 (v1) — causal hypothesis generator config.
        # Default: enabled=False (flag-default-false per design lock).
        self._causal_cfg = causal_generator_config or {}

        # Consumer registry
        self._consumers: Dict[str, CGNConsumerConfig] = {}
        self._action_nets: Dict[str, ConsumerActionNet] = {}
        self._action_optimizers: Dict[str, torch.optim.Adam] = {}

        # Shared value net
        self._value_net = SharedValueNet(input_dim=30)
        self._value_optimizer = torch.optim.Adam(
            self._value_net.parameters(), lr=value_lr)

        # Shared buffer
        self._buffer = TransitionBuffer(max_size=2000)

        # Statistics
        self._total_groundings = 0
        self._total_rewards = 0.0
        self._consolidation_count = 0
        self._boot_time = time.time()

        # Sigma: online V(s) micro-updates (continuous gradient learning)
        self._value_lr = value_lr
        self._online_lr = 0.001  # 10x smaller than dream consolidation
        self._consumer_freq: Dict[str, int] = {}  # record_outcome call count per consumer

        # BUG-CGN-SILENT-UNREGISTERED-CONSUMER Phase 0 observability (2026-04-21).
        # record_outcome() silently no-ops when called with a consumer that
        # was never CGN_REGISTER'd — the for-loop scans transitions, finds no
        # match, exits without logging. On T2/T3 this hides language_worker's
        # 7+2 ad-hoc "language"/"social" sites that ship transitions for
        # consumers nobody registered. Likely root of T2/T3 meta-reasoning
        # stuck-in-shadow (w_grounded=0.057 vs T1=0.535).
        # Phase 0 = visibility ONLY (no behavior change). Counters drive
        # arch_map cgn diagnostics + a /v4/cgn/silent-drops endpoint.
        self._unregistered_outcome_attempts: Dict[str, int] = {}
        self._unmatched_outcome_attempts: Dict[str, int] = {}
        self._silent_drop_last_log_ts: Dict[str, float] = {}
        self._silent_drop_log_interval_sec: float = 60.0  # throttle warns to ≤1/min/consumer

        # Concept lifecycle: track concept journey across consumers
        self._concept_journeys: Dict[str, dict] = {}  # concept_id → {first_consumer, consumers_seen, ...}
        # Phase B (RFP_cgn_enhancements §9.2) — multi-consumer maturity → CGN_CONCEPT_GROUNDED.
        # The central cgn (cgn_worker) sees every consumer's outcomes via record_outcome,
        # so it grows a per-concept consumer-set there; when a concept crosses ≥2 distinct
        # consumers it has "matured" cross-consumer → queued here for cgn_worker to emit
        # CGN_CONCEPT_GROUNDED (the Level-B trigger). _matured_emitted dedups (once per
        # concept, persisted) so a restart doesn't re-fire.
        self._pending_matured: list = []          # concept_ids that just crossed ≥2 consumers
        self._matured_emitted: set = set()         # concepts already emitted (persisted)
        self._concept_grounded_maturity_min = 2    # ≥N distinct consumers = cross-consumer mature

        # Shared surprise signal: any consumer records surprise, all benefit
        self._surprise_buffer: List[dict] = []

        # Generalized HAOV: per-consumer hypothesis trackers
        self._haov_trackers: Dict[str, GeneralizedHAOVTracker] = {}

        # H.4 Phase 1 (v1) — causal hypothesis generator.
        # Per-consumer pattern miner that proposes causal hypotheses
        # ("if I do X, Y follows") and feeds them to _haov_trackers
        # via tracker.hypothesize().  Flag-default-false; record_outcome
        # checks self._causal_enabled() before routing transitions.
        # Design lock: titan-docs/rFP_cgn_consolidated.md §2.9.
        self._causal_generators: CausalGeneratorRegistry = CausalGeneratorRegistry(
            defaults=self._causal_cfg.get("defaults", {}),
            per_consumer=self._causal_cfg.get("per_consumer", {}),
        )

        # Telemetry log (persistent, append-only)
        self._telemetry_path = os.path.join(state_dir, "cgn_telemetry.jsonl")

        # Ensure state directory exists
        os.makedirs(state_dir, exist_ok=True)

        # Try to load saved state
        self._load_state()

        logger.info("[CGN] Initialized (consumers=%d, buffer=%d, consolidations=%d)",
                    len(self._consumers), self._buffer.size(),
                    self._consolidation_count)

    # ── Consumer Registration ─────────────────────────���─────────────────

    def register_consumer(self, config: CGNConsumerConfig) -> str:
        """Register a cognitive consumer. Returns consumer handle (name)."""
        if config.name in self._consumers:
            # RFP §7.D (D.4) — if re-registered with a LARGER action space (emot
            # 8→9 when MAKER_PRESENCE is appended), grow the action-head + Q-nets
            # by zero-init append (preserving learned weights). No-op for every
            # unchanged consumer (the common case → byte-identical behaviour).
            if int(config.action_dims) > int(self._consumers[config.name].action_dims):
                self._grow_consumer_action_dims(config)
            else:
                logger.debug("[CGN] Consumer '%s' already registered", config.name)
            return config.name

        self._consumers[config.name] = config

        # Create per-consumer action net
        net = ConsumerActionNet(
            input_dim=config.feature_dims,
            action_dims=config.action_dims)
        self._action_nets[config.name] = net
        self._action_optimizers[config.name] = torch.optim.Adam(
            net.parameters(), lr=self._policy_lr)

        # Canonical-IQL Q(s,a) + Polyak target (built unconditionally so the
        # cgn_iql_enabled flag can flip at runtime without re-registration;
        # only _train_iql ever reads/updates them — additive, INV-CGN-IQL-3).
        q_net = ConsumerQNet(
            input_dim=config.feature_dims,
            action_dims=config.action_dims)
        q_target = ConsumerQNet(
            input_dim=config.feature_dims,
            action_dims=config.action_dims)
        q_target.load_state_dict(q_net.state_dict())
        for _p in q_target.parameters():
            _p.requires_grad_(False)
        self._q_nets[config.name] = q_net
        self._q_targets[config.name] = q_target
        self._q_optimizers[config.name] = torch.optim.Adam(
            q_net.parameters(), lr=self._policy_lr)

        # Create per-consumer HAOV tracker (generalized hypothesis testing)
        if config.name not in self._haov_trackers:
            self._haov_trackers[config.name] = GeneralizedHAOVTracker(
                consumer=config.name, config=self._haov_config)

        logger.info("[CGN] Registered consumer '%s' (features=%dD, actions=%d: %s)",
                    config.name, config.feature_dims, config.action_dims,
                    ", ".join(config.action_names))
        return config.name

    def _grow_consumer_action_dims(self, config: CGNConsumerConfig) -> None:
        """RFP_affective_grounding_loop §7.D (D.4) — grow an ALREADY-registered
        consumer's discrete action space (emot 8→9 for the appended
        MAKER_PRESENCE primitive) by ZERO-INIT-APPENDING the new rows to the
        action-head + Q/target output layers, preserving the learned weights of
        the existing actions. Optimizers are rebuilt (their param refs go stale
        on the layer swap). Idempotent + no-op when new ≤ old, so a settled fleet
        re-running registration never double-grows."""
        name = config.name
        old_dims = int(self._consumers[name].action_dims)
        new_dims = int(config.action_dims)
        if new_dims <= old_dims:
            return
        anet = self._action_nets.get(name)
        if anet is not None:
            with torch.no_grad():
                anet.action_head = _grow_linear_out(anet.action_head, new_dims)
            anet.action_dims = new_dims
            self._action_optimizers[name] = torch.optim.Adam(
                anet.parameters(), lr=self._policy_lr)
        for store in (self._q_nets, self._q_targets):
            qnet = store.get(name)
            if qnet is not None:
                with torch.no_grad():
                    qnet.net[-1] = _grow_linear_out(qnet.net[-1], new_dims)
                qnet.action_dims = new_dims
        if name in self._q_nets:
            self._q_optimizers[name] = torch.optim.Adam(
                self._q_nets[name].parameters(), lr=self._policy_lr)
        # Re-sync the Polyak target to the (grown) live Q-net so the appended
        # action's target Q starts identical to its zero-init online Q.
        if name in self._q_targets and name in self._q_nets:
            self._q_targets[name].load_state_dict(self._q_nets[name].state_dict())
            for _p in self._q_targets[name].parameters():
                _p.requires_grad_(False)
        self._consumers[name] = config   # adopt the new dims + action_names
        logger.info("[CGN] Grew consumer '%s' action space %d→%d (zero-init "
                    "append, learned weights preserved) — RFP §7.D D.4",
                    name, old_dims, new_dims)

    # ── Core: ground() ───────────────────────���──────────────────────────

    def ground(self, consumer: str, concept: ConceptFeatures,
               sensory_ctx: SensoryContext) -> GroundingAction:
        """Core method: decide how to adjust a concept's grounding.

        Returns GroundingAction with confidence_delta, tensor_plasticity,
        association_deltas, and context_weight.
        """
        if consumer not in self._consumers:
            return GroundingAction()  # Safe fallback

        config = self._consumers[consumer]
        net = self._action_nets[consumer]

        # Build input features
        state_vec = self._build_state_vector(concept, sensory_ctx)
        state_tensor = torch.FloatTensor(state_vec).unsqueeze(0)

        # Forward pass
        with torch.no_grad():
            action_logits, params = net(state_tensor)

        # Select action (softmax sampling with temperature)
        temperature = 0.5
        probs = torch.softmax(action_logits / temperature, dim=-1)
        action_idx = torch.multinomial(probs, 1).item()
        action_name = config.action_names[min(action_idx, len(config.action_names) - 1)]

        # Map continuous params from [0, 1] to action-specific ranges
        p = params.squeeze(0).numpy()
        conf_delta = self._map_range(p[0], *self.CONF_DELTA_RANGE)
        plasticity = self._map_range(p[1], *self.PLASTICITY_RANGE)
        assoc_delta = self._map_range(p[2], *self.ASSOC_DELTA_RANGE)
        ctx_weight = self._map_range(p[3], *self.CTX_WEIGHT_RANGE)

        # Action-specific adjustments
        if action_name == "reinforce":
            conf_delta = max(0.0, conf_delta)
            plasticity *= 0.3  # Minimal tensor change
        elif action_name == "explore":
            conf_delta *= 0.5  # Lower confidence adjustment
            plasticity = max(0.2, plasticity)  # Ensure some plasticity
        elif action_name == "differentiate":
            plasticity = max(0.3, plasticity)  # Push tensor away
            conf_delta = 0.0  # Don't change confidence during differentiation
        elif action_name == "consolidate":
            ctx_weight = max(0.7, ctx_weight)  # High context weight
            plasticity *= 0.2  # Low plasticity during consolidation
        elif action_name == "associate":
            assoc_delta = max(0.02, assoc_delta)  # Ensure positive association
        elif action_name == "dissociate":
            assoc_delta = min(-0.02, assoc_delta)  # Ensure negative
        elif action_name == "deepen":
            plasticity = max(0.3, plasticity)
            conf_delta = max(0.0, conf_delta)
        elif action_name == "stabilize":
            plasticity = min(0.05, plasticity)  # Lock in
            conf_delta = max(0.0, conf_delta) * 0.5

        # Record transition (reward added later via record_outcome)
        transition = CGNTransition(
            consumer=consumer,
            concept_id=concept.concept_id,
            state=state_vec,
            action=action_idx,
            action_params=p,
            reward=0.0,
            timestamp=time.time(),
            epoch=sensory_ctx.epoch,
            metadata={"action_name": action_name,
                      "encounter_type": sensory_ctx.encounter_type},
        )
        self._buffer.add(transition)
        self._total_groundings += 1

        # Concept lifecycle: track journey across consumers
        cid = concept.concept_id
        if cid not in self._concept_journeys:
            self._concept_journeys[cid] = {
                "first_consumer": consumer, "first_ts": time.time(),
                "consumers_seen": set(),
            }
        self._concept_journeys[cid]["consumers_seen"].add(consumer)

        # Telemetry: log every 10th grounding (reduce noise)
        if self._total_groundings % 10 == 0:
            self._log_telemetry({
                "event": "grounding",
                "consumer": consumer,
                "concept_id": concept.concept_id,
                "action": action_name,
                "confidence_delta": round(conf_delta, 4),
                "encounter_type": sensory_ctx.encounter_type,
                "epoch": sensory_ctx.epoch,
            })

        return GroundingAction(
            action_index=action_idx,
            action_name=action_name,
            confidence_delta=round(conf_delta, 4),
            tensor_plasticity=round(plasticity, 4),
            association_deltas={},  # Populated by consumer from context
            context_weight=round(ctx_weight, 4),
        )

    # ── Delayed Reward ──────────────────────────────────────────────────

    def record_outcome(self, consumer: str, concept_id: str,
                       reward: float, outcome_context: dict = None) -> None:
        """Record delayed reward for a previous grounding decision.

        Includes Sigma-style online V(s) micro-update: one gradient step
        per outcome, with frequency-scaled learning rate to prevent
        dominant consumers from overwhelming the shared value net.
        """
        # Phase 0 observability for BUG-CGN-SILENT-UNREGISTERED-CONSUMER.
        # Distinguish two failure modes that previously both fell through silently:
        #   (a) consumer was never registered at all → count + log throttled
        #   (b) consumer registered but no matching transition for this concept
        #       (already-rewarded or evicted from buffer) → count separately
        # No behavior change — telemetry only.
        if consumer not in self._consumers:
            self._unregistered_outcome_attempts[consumer] = (
                self._unregistered_outcome_attempts.get(consumer, 0) + 1)
            _now = time.time()
            _last = self._silent_drop_last_log_ts.get(consumer, 0.0)
            if _now - _last >= self._silent_drop_log_interval_sec:
                logger.warning(
                    "[CGN] record_outcome called with UNREGISTERED consumer=%r "
                    "(concept=%s, reward=%.3f) — total unregistered attempts=%d. "
                    "Likely BUG-CGN-SILENT-UNREGISTERED-CONSUMER. Sender must "
                    "send CGN_REGISTER before CGN_TRANSITION/record_outcome.",
                    consumer, concept_id, reward,
                    self._unregistered_outcome_attempts[consumer])
                self._silent_drop_last_log_ts[consumer] = _now
            return  # no transition match possible

        # Find most recent transition for this concept
        for t in reversed(self._buffer._buffer):
            if t.consumer == consumer and t.concept_id == concept_id and t.reward == 0.0:
                t.reward = reward
                t.metadata.update(outcome_context or {})
                self._total_rewards += reward

                # Phase B (§9.2) — grow the CENTRAL cross-consumer journey here
                # (ground() runs on consumers' local clients; the central cgn only
                # sees outcomes, so this is where it learns which consumers touched
                # a concept). When the set crosses the maturity floor, queue a
                # CGN_CONCEPT_GROUNDED emission (once per concept; cgn_worker drains).
                _j = self._concept_journeys.get(concept_id)
                if _j is None:
                    _j = {"first_consumer": consumer, "first_ts": time.time(),
                          "consumers_seen": set()}
                    self._concept_journeys[concept_id] = _j
                _seen = _j.setdefault("consumers_seen", set())
                if not isinstance(_seen, set):
                    _seen = set(_seen); _j["consumers_seen"] = _seen
                _seen.add(consumer)
                # CGN-felt RFP §1.2 MATERIALIZE — accumulate the per-concept felt
                # centroid from the lived felt this outcome was grounded under. This
                # is the ONLY felt that reaches the central (emitting) instance —
                # record_outcome, never ground() (§1.4). EMA: bounded, recency-weighted.
                # Currently fed by felt_teaching (it ships outcome_context.felt_state);
                # forward-compatible as more consumers do. value_net/action-net untouched.
                _felt = (outcome_context or {}).get("felt_state")
                _norm = normalize_neuromods(_felt) if isinstance(_felt, dict) else {}
                if _norm:
                    _j["felt_centroid"] = felt_ema(
                        _j.get("felt_centroid"), _norm, FELT_EMA_ALPHA)
                if (len(_seen) >= self._concept_grounded_maturity_min
                        and concept_id not in self._matured_emitted):
                    self._matured_emitted.add(concept_id)
                    self._pending_matured.append({
                        "concept_id": concept_id,
                        "consumers": sorted(_seen),
                        "first_consumer": _j.get("first_consumer", consumer),
                    })

                # Sigma: one V(s) micro-update (continuous gradient learning).
                # The consumer_freq bookkeeping always runs (legacy path +
                # telemetry need it). The per-outcome online gradient step is
                # frozen when cgn_iql_enabled: s' isn't known yet at record time
                # (the next grounding hasn't happened). IQL instead trains on the
                # periodic offline batch consolidation (consolidate(), which
                # derives s' from the buffer) — INV-CGN-IQL-4 offline-stability.
                try:
                    self._consumer_freq[consumer] = self._consumer_freq.get(consumer, 0) + 1
                    if not self._iql_enabled:
                        freq = self._consumer_freq[consumer]
                        total_freq = max(1, sum(self._consumer_freq.values()))
                        n_consumers = max(1, len(self._consumer_freq))
                        # Scale lr inversely by relative frequency to prevent dominant consumers
                        freq_scale = min(2.0, total_freq / max(1, freq * n_consumers))
                        scaled_lr = self._online_lr * freq_scale

                        state_t = torch.FloatTensor(t.state).unsqueeze(0)
                        v_pred = self._value_net(state_t).squeeze()
                        target = torch.tensor(reward, dtype=torch.float32)
                        loss = torch.nn.functional.mse_loss(v_pred, target)
                        self._value_optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self._value_net.parameters(), 0.5)
                        # Apply with scaled lr, then restore dream lr
                        for pg in self._value_optimizer.param_groups:
                            pg['lr'] = scaled_lr
                        self._value_optimizer.step()
                        for pg in self._value_optimizer.param_groups:
                            pg['lr'] = self._value_lr
                except Exception:
                    pass  # Non-critical — don't break reward recording

                # H.4 Phase 1 (v1) — causal hypothesis generator hook.
                # Feed the now-complete transition (action + reward) to the
                # consumer's pattern miner.  On promotion (≥ min_n same
                # action+effect inside window), miner returns an observation
                # dict; we feed it straight to the existing HAOV tracker via
                # tracker.hypothesize() — same data shape as impasse path.
                # Flag-default-false: hook is a no-op when enabled=False.
                # Anti-pattern path is selected by reward sign inside the
                # registry's observe_for() — single call site for both.
                if self._causal_enabled():
                    try:
                        promoted = self._causal_generators.observe_for(
                            consumer, t, reward)
                        if promoted is not None and consumer in self._haov_trackers:
                            _ac = {"action": int(t.action),
                                   "source": "causal_pattern"}
                            # Knowledge HAOV verifier (knowledge_worker
                            # CGN_HAOV_VERIFY_REQ) needs the concept topic to
                            # query knowledge_concepts. For the knowledge
                            # consumer the CGN concept_id IS the topic
                            # (knowledge_worker records concept_id=topic[:50]).
                            # Populating action_context.topic closes
                            # BUG-CGN-KNOWLEDGE-HAOV-NO-TOPIC-FIELD-20260517 —
                            # action_context is the consumer-specific free-form
                            # dict (per ARCHITECTURE_cgn_family.md), so this is
                            # correct use of the existing field, NOT a
                            # GeneralizedHypothesis schema change.
                            if consumer == "knowledge":
                                _ac["topic"] = str(t.concept_id)
                            self._haov_trackers[consumer].hypothesize(
                                action_context=_ac,
                                observation=promoted,
                            )
                    except Exception as _causal_err:  # never break reward path
                        logger.debug(
                            "[CGN] causal_generator hook error for '%s': %s",
                            consumer, _causal_err)

                return
        # Loop exited without a match: registered consumer, but no pending
        # transition for this concept (already rewarded, evicted from buffer,
        # or concept_id mismatch). Track separately from unregistered attempts.
        self._unmatched_outcome_attempts[consumer] = (
            self._unmatched_outcome_attempts.get(consumer, 0) + 1)

    def record_experience(self, consumer: str, concept_id: str, reward: float,
                          action: int = 0, state=None, action_params=None,
                          outcome_context: dict = None,
                          metadata: dict = None) -> None:
        """Record a single-shot COMPLETE transition (action + reward together).

        For simultaneous-outcome consumers whose encounter and outcome coincide
        (emotional / meta / self_model / reasoning_strategy / knowledge) — they
        have no real action→outcome delay, so the two-phase pending→outcome split
        record_outcome() expects locked them out of the causal observe_for() feed
        (only language/social, with genuine delayed grounding, completed it). This
        buffers the action as a pending (reward 0.0) transition and immediately
        self-matches it via record_outcome(), so it runs the IDENTICAL Sigma
        micro-update + concept-journey growth + causal observe_for() path. The
        (b) central wake for the dormant consumers (SPEC §6.5 / DEFERRED G1).
        """
        if consumer not in self._consumers:
            # Mirror record_outcome's unregistered-consumer accounting (it would
            # no-op the match anyway) so silent-drop telemetry stays honest.
            self._unregistered_outcome_attempts[consumer] = (
                self._unregistered_outcome_attempts.get(consumer, 0) + 1)
            return
        pending = CGNTransition(
            consumer=consumer,
            concept_id=concept_id,
            state=np.asarray(state if state is not None else [0.0] * 30,
                             dtype=np.float32),
            action=int(action),
            action_params=np.asarray(
                action_params if action_params is not None else [0.0] * 4,
                dtype=np.float32),
            reward=0.0,  # pending — record_outcome sets the real reward on match
            timestamp=time.time(),
            # BUG-CGN-CAUSAL-EFFECT-METADATA-DROPPED fix: carry the emit's effect
            # metadata onto the pending transition so the causal generator's
            # per-consumer effect extractor (haov_causal_generator.py:48-107) sees
            # the real domain-effect delta instead of falling back to reward-bucket.
            # record_outcome (:597) further merges outcome_context onto this same dict.
            metadata=dict(metadata) if metadata else {},
        )
        self._buffer.add(pending)
        # Self-match: record_outcome finds this most-recent reward==0.0 pending
        # for (consumer, concept_id), applies the reward, runs the full path.
        self.record_outcome(consumer=consumer, concept_id=concept_id,
                             reward=reward, outcome_context=outcome_context)

    def get_silent_drop_telemetry(self) -> dict:
        """Phase 0 observability accessor for BUG-CGN-SILENT-UNREGISTERED-CONSUMER.

        Returns dict with cumulative counts per consumer:
          - unregistered: record_outcome called for a consumer that never
            sent CGN_REGISTER. Bug signal — these writes never landed.
          - unmatched: registered consumer + record_outcome but no matching
            pending transition. Usually benign (already rewarded / evicted).
          - registered: list of currently registered consumer names (for diff).
        """
        return {
            "unregistered": dict(self._unregistered_outcome_attempts),
            "unmatched": dict(self._unmatched_outcome_attempts),
            "registered": sorted(self._consumers.keys()),
            "consumer_freq": dict(self._consumer_freq),
        }

    # ── H.4 Phase 1 (v1) — causal generator helpers ──────────────────────

    def _causal_enabled(self) -> bool:
        """Flag-default-false gate for the causal hypothesis generator.

        Read from self._causal_cfg['enabled'] each call so config flips at
        runtime are honored without a kernel restart.
        """
        return bool(self._causal_cfg.get("enabled", False))

    def decay_stale_haov(self) -> int:
        """Apply per-tick staleness decay to causal-generator candidates.

        Called from cgn_worker's main loop on a fixed cadence (slower than
        the HAOV test pump).  Returns the number of candidates that decayed
        below 1 and were evicted across all consumers.  No-op when the
        causal generator is disabled.
        """
        if not self._causal_enabled():
            return 0
        try:
            return self._causal_generators.decay_stale_all()
        except Exception as _err:  # never break worker tick
            logger.debug("[CGN] decay_stale_haov error: %s", _err)
            return 0

    def get_causal_generator_stats(self) -> dict:
        """Per-consumer causal-generator telemetry — surfaced via arch_map."""
        try:
            return self._causal_generators.get_stats()
        except Exception:
            return {}

    # ── Dream Consolidation ─────────────────────────────────────��───────

    def consolidate(self, dream_phase: bool = False) -> dict:
        """Train policy nets from shared buffer.

        Called during dream phase for full consolidation,
        or periodically for lightweight online updates.
        """
        if self._buffer.size() < 10:
            return {"trained": False, "reason": "insufficient_data",
                    "buffer_size": self._buffer.size()}

        stats = {"trained": True, "consumers": {}}

        if not dream_phase:
            if self._iql_enabled:
                # Periodic OFFLINE IQL batch — fires every
                # online_consolidation_every transitions (cgn_worker), the
                # reliable training cadence (legacy trains V here too; the
                # dream_phase=True trigger is sparse). Offline-stable
                # (INV-CGN-IQL-4): reads ONLY the buffer, derives s' from it,
                # no live-LLM. The per-OUTCOME online micro-step in
                # record_outcome stays frozen — THAT can't know s' yet; this
                # periodic batch can. Light pass (steps=5, batch=16 in _train_iql).
                iql_stats = self._train_iql(dream_phase=False)
                stats["v_loss"] = round(iql_stats.get("v_loss", 0.0), 6)
                stats["learner"] = "iql"
                stats["consumers"] = iql_stats.get("consumers", {})
                # Observability: log every Nth online IQL batch (throttled) so a
                # soak can confirm IQL is actually training off the awake cadence
                # (the awake path is otherwise silent). Trained-consumer losses
                # only (skipped consumers omitted).
                self._online_iql_count += 1
                if self._online_iql_count % 10 == 1:
                    _trained = {k: v for k, v in iql_stats.get("consumers", {}).items()
                                if isinstance(v, dict) and "v_loss" in v}
                    if _trained:
                        self._log_telemetry({
                            "event": "iql_online_consolidation",
                            "online_batch": self._online_iql_count,
                            "v_loss": stats["v_loss"],
                            "consumers": _trained,
                        })
                return stats
            # Lightweight online update — V(s) only (legacy)
            v_loss = self._train_value_net(batch_size=16, steps=5)
            stats["v_loss"] = round(v_loss, 6)
            return stats

        # Full dream consolidation
        if self._iql_enabled:
            # Canonical IQL: expectile-V + Bellman-Q-with-V + AWR policy, over
            # the per-concept/per-consumer trajectory (RFP §1.2). Replaces both
            # the MC value net and the REINFORCE policy in one offline pass.
            iql_stats = self._train_iql(dream_phase=True)
            v_loss = iql_stats.get("v_loss", 0.0)
            stats["v_loss"] = round(v_loss, 6)
            stats["learner"] = "iql"
            stats["consumers"] = iql_stats.get("consumers", {})
        else:
            # Legacy: 1. shared V(s) MC regression, 2. per-consumer REINFORCE.
            # Dynamic priority: reward velocity + static priority (Sigma-inspired)
            v_loss = self._train_value_net(batch_size=32, steps=20)
            stats["v_loss"] = round(v_loss, 6)
            stats["learner"] = "reinforce"

            sorted_consumers = sorted(
                self._consumers.items(),
                key=lambda x: (-self._compute_reward_velocity(x[0]),
                               x[1].consolidation_priority))

            for name, config in sorted_consumers:
                transitions = self._buffer.get_consumer_transitions(name)
                if len(transitions) < 5:
                    stats["consumers"][name] = {"skipped": True,
                                                "transitions": len(transitions)}
                    continue

                q_loss = self._train_consumer_policy(name, batch_size=32, steps=15)
                stats["consumers"][name] = {
                    "q_loss": round(q_loss, 6),
                    "transitions": len(transitions),
                }

        # 3. Decay low-confidence concepts (gentle)
        self._decay_unused_concepts(factor=0.995)

        # 4. Mark consolidated
        self._buffer.mark_consolidated()
        self._consolidation_count += 1

        # Telemetry: log every consolidation
        self._log_telemetry({
            "event": "consolidation",
            "dream_phase": True,
            "v_loss": round(v_loss, 6),
            "consumers": {k: v for k, v in stats.get("consumers", {}).items()},
            "consolidation_number": self._consolidation_count,
        })

        # 5. C4a: Cross-consumer insight transfer during dreams
        cross_insights = {}
        try:
            for consumer_name in self._consumers:
                insights = self.get_cross_insights(consumer_name)
                if insights:
                    cross_insights[consumer_name] = insights
            if cross_insights:
                self._log_telemetry({
                    "event": "cross_consumer_transfer",
                    "insights": {
                        k: [{"source": i.get("source_consumer", "?"),
                             "concepts": i.get("top_concepts", [])[:3],
                             "avg_reward": round(i.get("avg_reward", 0), 3)}
                            for i in v]
                        for k, v in cross_insights.items()
                    },
                })
                logger.info("[CGN] Cross-consumer transfer: %s",
                            {k: len(v) for k, v in cross_insights.items()})
        except Exception as _xc_err:
            swallow_warn('[CGN] Cross-consumer transfer error', _xc_err,
                         key="logic.cgn.cross_consumer_transfer_error", throttle=100)

        stats["cross_insights"] = {k: len(v) for k, v in cross_insights.items()}

        # 6. Save state
        self._save_state()

        stats["consolidation_number"] = self._consolidation_count
        stats["buffer_size"] = self._buffer.size()

        logger.info("[CGN] Dream consolidation #%d: V_loss=%.4f, consumers=%s",
                    self._consolidation_count, v_loss,
                    {k: v.get("q_loss", "skip") for k, v in stats["consumers"].items()})

        return stats

    # ── Bootstrap ───────────────────────────────────────────────────────

    # UNUSED_PUBLIC_API: cold-start seeding path designed in the original
    # CGN rFP (2026-04-03). No live caller — CGN bootstraps from per-
    # consumer replay buffer instead of synthetic seed. Preserved as
    # public API for future migrations / rebuild scenarios.
    def bootstrap_concepts(self, consumer: str,
                           concepts: List[ConceptFeatures]) -> int:
        """One-time initialization for concepts that predate CGN.

        Seeds the buffer with synthetic transitions so the value net
        has initial data to learn from.
        """
        if consumer not in self._consumers:
            return 0

        count = 0
        for concept in concepts:
          try:
            # Create synthetic sensory context from concept's existing data
            synth_ctx = SensoryContext(
                epoch=concept.age_epochs,
                encounter_type="bootstrap",
            )
            state_vec = self._build_state_vector(concept, synth_ctx)

            # Assign synthetic reward based on concept quality
            reward = 0.0
            if concept.confidence > 0.8:
                reward += 0.05
            if concept.cross_modal_conf > 0.1:
                reward += 0.05
            if concept.production_count > 5:
                reward += 0.03
            if len(concept.context_history) > 0:
                reward += 0.02

            transition = CGNTransition(
                consumer=consumer,
                concept_id=concept.concept_id,
                state=state_vec,
                action=0,  # reinforce (default)
                action_params=np.array([0.5, 0.1, 0.0, 0.5]),
                reward=reward,
                timestamp=time.time(),
                epoch=concept.age_epochs,
                metadata={"type": "bootstrap"},
            )
            self._buffer.add(transition)
            count += 1
          except Exception as _boot_err:
            swallow_warn(f"[CGN] Bootstrap skip '{concept.concept_id}'", _boot_err,
                         key="logic.cgn.bootstrap_skip", throttle=100)

        if count > 0:
            logger.info("[CGN] Bootstrapped %d concepts for '%s'", count, consumer)

        return count

    # ── Phase B: cross-consumer maturity (§9.2) ─────────────────────────
    def pop_matured_concepts(self) -> list:
        """Return + clear concepts that just crossed the cross-consumer maturity
        floor (≥N distinct consumers). Drained by cgn_worker, which publishes a
        CGN_CONCEPT_GROUNDED bus event per concept (the Level-B trigger). Each
        concept reports at most once (deduped via _matured_emitted)."""
        if not self._pending_matured:
            return []
        out = self._pending_matured
        self._pending_matured = []
        return out

    def concept_felt_centroid(self, concept_id: str) -> dict:
        """CGN-felt RFP §1.2 — the per-concept felt centroid (read-only accessor).

        Returns the running-EMA neuromod-felt this concept has been grounded under
        (canonical key-space), or ``{}`` if none has accumulated yet (probationary /
        no felt-bearing outcome seen). cgn_worker attaches this to CGN_CONCEPT_GROUNDED
        at maturation (the G18 read-down exposure channel). Never mutates state.
        """
        j = self._concept_journeys.get(concept_id)
        if not j:
            return {}
        fc = j.get("felt_centroid")
        return dict(fc) if isinstance(fc, dict) else {}

    # ── Cross-Domain Insights ─────────────────────────��─────────────────

    def get_cross_insights(self, consumer: str) -> List[dict]:
        """Retrieve insights from OTHER consumers.

        Two kinds: (1) high-reward transition summaries, and (2) **verified HAOV
        rules** — Phase C1 of `rFP_generalized_haov_cognitive_engine`, built
        2026-05-29 per `rFP_haov_efficacy_closure` F1 (it had never been wired —
        verified rules accumulated but never flowed anywhere, so HAOV's
        verification loop was open). A `source="haov_verified"` insight lets a
        consumer act on what OTHER consumers have confirmed (e.g. language's
        confirmed concepts inform social engagement, per C2/C3).
        """
        insights = []
        for other_name, other_config in self._consumers.items():
            if other_name == consumer:
                continue
            transitions = self._buffer.get_consumer_transitions(other_name, max_count=100)
            if not transitions:
                continue

            # Find high-reward transitions from other consumers
            high_reward = [t for t in transitions if t.reward > 0.05]
            if high_reward:
                avg_reward = sum(t.reward for t in high_reward) / len(high_reward)
                top_concepts = list({t.concept_id for t in high_reward})[:5]
                insights.append({
                    "source_consumer": other_name,
                    "high_reward_count": len(high_reward),
                    "avg_reward": round(avg_reward, 4),
                    "top_concepts": top_concepts,
                })

        # Phase C1 — verified HAOV rules from other consumers (confidence-gated).
        for other_name, other_tracker in self._haov_trackers.items():
            if other_name == consumer:
                continue
            for h in other_tracker._verified_rules:
                if h.confidence > 0.5:
                    insights.append({
                        "source": "haov_verified",
                        "source_consumer": other_name,
                        "rule": h.rule,
                        "confidence": round(h.confidence, 4),
                        "effect": h.predicted_effect,
                        # §7.D-B (G7 apply): carry the concept A1 puts in
                        # action_context (plateau/causal/concept-grounding rules)
                        # so the cross-process C2/C3 apply can match on the actual
                        # concept instead of parsing the rule name — and so
                        # concept-bearing impasse rules (effect=resolve_*) are no
                        # longer skipped as contentless. Empty for concept-less
                        # impasse rules (stuck/declining) → matcher still skips.
                        "concept": str((h.action_context or {}).get("topic")
                                       or (h.action_context or {}).get("concept")
                                       or ""),
                    })

        return insights

    # ── Statistics ─────────────────────────────────���────────────────────

    def _log_telemetry(self, event: dict) -> None:
        """Append CGN event to persistent telemetry log."""
        try:
            event["timestamp"] = time.time()
            event["total_groundings"] = self._total_groundings
            event["buffer_size"] = self._buffer.size()
            with open(self._telemetry_path, "a") as f:
                f.write(json.dumps(event) + "\n")
        except Exception as _swallow_exc:
            swallow_warn("[logic.cgn] ConceptGroundingNetwork._log_telemetry: event['timestamp'] = time.time()", _swallow_exc,
                         key='logic.cgn.ConceptGroundingNetwork._log_telemetry.line953', throttle=100)

    def get_stats(self) -> dict:
        """Return CGN statistics for monitoring/API."""
        if self._total_groundings > 0:
            avg_reward = self._total_rewards / self._total_groundings
            # SPEC §23.8 — CGN rewards are nominally [-1, 1]; map to [0, 1].
            avg_reward_norm = min(1.0, max(0.0, (avg_reward + 1.0) / 2.0))
        else:
            # No groundings yet — SPEC no-data signal is 0.5.
            avg_reward = 0.0
            avg_reward_norm = 0.5
        return {
            "total_groundings": self._total_groundings,
            "total_rewards": round(self._total_rewards, 4),
            "avg_reward": round(avg_reward, 4),
            # SPEC §23.8 / rFP_phase_c_130d_rust_l1_port §3.1 — normalized
            # to [0,1] for outer_mind thinking[0] research_effectiveness +
            # outer_spirit CHIT[5] + ANANDA[9]. 0.5 = no-data sentinel.
            "avg_reward_norm": round(avg_reward_norm, 4),
            "buffer_size": self._buffer.size(),
            "buffer_by_consumer": self._buffer.consumer_sizes(),
            "consumers": list(self._consumers.keys()),
            "consolidations": self._consolidation_count,
            "uptime_hours": round((time.time() - self._boot_time) / 3600, 2),
        }

    def get_vm_snapshot(self) -> dict:
        """Lightweight CGN state snapshot for TitanVM's cgn.* observable
        namespace (rFP_titan_vm_v2 Phase 2 §3.8).

        Cheap fields — no neural forward pass. Per-consumer reward proxy
        is a windowed average over the last 64 transitions in the shared
        replay buffer (not a V-estimate forward pass, but a robust enough
        signal for smooth-gated priors).

        Returns dict with keys readable by VM programs as cgn.<key>:
          - grounded_density : total_groundings / minute (global)
          - active_haovs     : count of HAOV trackers across consumers
          - consolidations   : cumulative dream-consolidation count
          - consumers_registered : count of registered CGN consumers
          - <consumer>_reward_ema : 64-window reward average per consumer
            (e.g. reasoning_reward_ema). Missing consumer → resolves to 0.0
            via context default.
        """
        uptime_s = max(1.0, time.time() - self._boot_time)
        out: dict[str, float] = {
            "grounded_density": self._total_groundings / (uptime_s / 60.0),
            "active_haovs": float(len(self._haov_trackers)),
            "consolidations": float(self._consolidation_count),
            "consumers_registered": float(len(self._consumers)),
        }
        # Per-consumer reward proxy — cheap sliding-window mean over the
        # last 64 transitions in the shared replay buffer. Falls back to
        # 0.0 for consumers with no recent activity.
        try:
            recent = self._buffer.get_all(64)  # returns list of CGNTransition
            by_consumer: dict[str, list[float]] = {}
            for tr in recent or []:
                consumer = getattr(tr, "consumer", None)
                if not consumer:
                    continue
                reward = float(getattr(tr, "reward", 0.0) or 0.0)
                by_consumer.setdefault(consumer, []).append(reward)
            for consumer, rewards in by_consumer.items():
                if rewards:
                    out[f"{consumer}_reward_ema"] = sum(rewards) / len(rewards)
        except Exception as _swallow_exc:
            # Buffer method surface may vary; snapshot is best-effort.
            swallow_warn('[logic.cgn] ConceptGroundingNetwork.get_vm_snapshot: recent = self._buffer.get_all(64)', _swallow_exc,
                         key='logic.cgn.ConceptGroundingNetwork.get_vm_snapshot.line1010', throttle=100)
        return out

    # ── Generalized HAOV API ────────────────────────────────────────────

    def register_verifier(self, consumer: str, verify_fn: callable) -> None:
        """Register a domain-specific verification function for a consumer's HAOV.

        verify_fn(obs_before: dict, obs_after: dict, action_ctx: dict) → (confirmed: bool, error: float)
        """
        if consumer in self._haov_trackers:
            self._haov_trackers[consumer].set_verifier(verify_fn)
            logger.info("[CGN] HAOV verifier registered for '%s'", consumer)

    def get_haov(self, consumer: str) -> Optional[GeneralizedHAOVTracker]:
        """Get HAOV tracker for a consumer (or None)."""
        return self._haov_trackers.get(consumer)

    # ── SOAR Impasse Detection ─────────────────────────────────────────

    def detect_impasse(self, consumer: str,
                       form_hypothesis: bool = True) -> Optional[dict]:
        """SOAR-inspired impasse detection for a consumer.

        Returns impasse dict or None. When impasse is detected AND
        ``form_hypothesis`` AND a HAOV tracker exists, generates a targeted
        hypothesis (the SOAR→HAOV bridge). Pass ``form_hypothesis=False`` for a
        pure, side-effect-free check (used by the generic impasse-resolution
        verifier `verify_impasse_resolution`, which must not spawn new
        hypotheses while confirming an existing one).

        Impasse types:
          stuck — no positive reward in recent window (reasoning)
          plateau — same concept repeated with no improvement (language)
          declining — reward trend is negative (social)
        """
        transitions = self._buffer.get_consumer_transitions(consumer, max_count=50)
        if len(transitions) < 10:
            return None

        recent = transitions[-20:]
        rewarded = [t for t in recent if t.reward > PROGRESS_REWARD_THRESHOLD]

        # Type 1: stuck — no positive rewards
        if len(rewarded) == 0:
            severity = 1.0 - (len([t for t in recent if t.reward > 0.01]) / len(recent))
            result = {"type": "stuck", "severity": severity, "consumer": consumer}
            # SOAR → HAOV bridge: generate subgoal hypothesis
            if form_hypothesis and consumer in self._haov_trackers:
                self._haov_trackers[consumer].hypothesize_from_impasse(result)
            return result

        # Type 2: plateau — same concept repeated with stagnant reward
        concept_counts: Dict[str, int] = {}
        for t in recent:
            concept_counts[t.concept_id] = concept_counts.get(t.concept_id, 0) + 1
        dominant = max(concept_counts.items(), key=lambda x: x[1])
        if dominant[1] >= len(recent) * 0.6:  # One concept dominates >60%
            dominant_rewards = [t.reward for t in recent if t.concept_id == dominant[0]]
            if max(dominant_rewards) - min(dominant_rewards) < 0.02:
                result = {"type": "plateau", "concept": dominant[0],
                          "consumer": consumer, "repetitions": dominant[1]}
                if form_hypothesis and consumer in self._haov_trackers:
                    self._haov_trackers[consumer].hypothesize_from_impasse(result)
                return result

        # Type 3: declining — reward trend is negative
        if len(rewarded) >= 4:
            mid = len(rewarded) // 2
            old_avg = sum(t.reward for t in rewarded[:mid]) / mid
            new_avg = sum(t.reward for t in rewarded[mid:]) / max(1, len(rewarded) - mid)
            if new_avg < old_avg * 0.6:  # >40% decline
                result = {"type": "declining", "trend": new_avg - old_avg,
                          "consumer": consumer}
                if consumer in self._haov_trackers:
                    self._haov_trackers[consumer].hypothesize_from_impasse(result)
                return result

        return None

    def verify_impasse_resolution(self, consumer: str,
                                  impasse_type: str) -> Tuple[bool, float]:
        """Generic in-process verifier for impasse-sourced HAOV hypotheses.

        An impasse hypothesis (`source="soar_impasse"`, rule
        `<consumer>_impasse_<type>`) predicts the impasse will resolve. It is
        consumer-AGNOSTIC and answerable directly from the CGN transition
        buffer — no bus round-trip, no per-consumer verifier module. This is the
        SPEC-correct home for impasse verification per
        `rFP_haov_efficacy_closure` (the per-consumer bus verifiers —
        language/knowledge/emot_cgn — handle only topic-ful concept-grounding
        hypotheses). It replaces the dead `_HAOV_DEST_MAP → "spirit"` routing
        that black-holed verification for 6 consumers after the spirit
        retirement.

        Confirmed (with a recovery-magnitude reward) when the consumer is no
        longer in the impasse type that spawned the hypothesis; falsified
        (reward 0) while it persists. Uses a side-effect-free
        ``detect_impasse(form_hypothesis=False)`` so verification never spawns
        fresh hypotheses.
        """
        current = self.detect_impasse(consumer, form_hypothesis=False)
        if current is None or current.get("type") != impasse_type:
            # Impasse cleared (or morphed to a different type) → resolved.
            recent = self._buffer.get_consumer_transitions(consumer, max_count=20)
            rewarded = [t for t in recent if t.reward > PROGRESS_REWARD_THRESHOLD]
            reward = ((sum(t.reward for t in rewarded) / len(rewarded))
                      if rewarded else 0.3)
            return True, min(1.0, max(0.1, reward))
        # Still in the same impasse → prediction not (yet) borne out.
        return False, 0.0

    # ── Social Policy Inference ──────────────────────────────────────────

    def infer_social_action(self, sensory_ctx: SensoryContext,
                            user_features: dict = None) -> dict:
        """Infer best social action from learned Q(s,a) policy.

        Returns dict with action_name, action_index, confidence, q_values.
        Used by social_x_gateway and agno_hooks for soft-gated decisions.

        user_features keys:
            familiarity (float 0-1), interaction_count (int),
            social_valence (float -1..1), mention_count (int),
            net_sentiment (float -1..1), social_felt_tensor (list[float] 30D)
        """
        fallback = {
            "action_name": "engage_cautiously",
            "action_index": 1,
            "confidence": 0.0,
            "q_values": {},
        }

        if "social" not in self._consumers:
            return fallback

        # Check minimum training data
        social_transitions = sum(
            1 for t in self._buffer._buffer
            if t.consumer == "social"
        ) if hasattr(self._buffer, '_buffer') else 0
        if social_transitions < 10:
            return fallback

        config = self._consumers["social"]
        net = self._action_nets["social"]
        uf = user_features or {}

        # Build concept features from user profile
        # Map user attributes to ConceptFeatures fields
        felt_tensor = uf.get("social_felt_tensor", [0.5] * 30)
        if len(felt_tensor) < 30:
            felt_tensor = felt_tensor + [0.5] * (30 - len(felt_tensor))

        concept = ConceptFeatures(
            concept_id=uf.get("user_id", "unknown"),
            embedding=np.array(felt_tensor[:130] if len(felt_tensor) >= 130
                               else felt_tensor + [0.5] * (130 - len(felt_tensor)),
                               dtype=np.float32),
            confidence=uf.get("familiarity", 0.0),
            encounter_count=uf.get("interaction_count", 0),
            production_count=uf.get("mention_count", 0),
            age_epochs=uf.get("relationship_age_epochs", 0),
            cross_modal_conf=max(0.0, min(1.0,
                (uf.get("social_valence", 0.0) + 1.0) / 2.0)),  # map -1..1 to 0..1
            associations={},
            context_history=[],
            meaning_contexts=[],
        )

        try:
            state_vec = self._build_state_vector(concept, sensory_ctx)
            state_tensor = torch.FloatTensor(state_vec).unsqueeze(0)

            with torch.no_grad():
                action_logits, _params = net(state_tensor)

            temperature = 0.5
            probs = torch.softmax(action_logits / temperature, dim=-1).squeeze(0)
            best_idx = torch.argmax(probs).item()
            best_name = config.action_names[min(best_idx,
                                                len(config.action_names) - 1)]
            confidence = probs[best_idx].item()

            q_values = {
                config.action_names[i]: round(probs[i].item(), 4)
                for i in range(min(len(config.action_names), probs.shape[0]))
            }

            return {
                "action_name": best_name,
                "action_index": best_idx,
                "confidence": round(confidence, 4),
                "q_values": q_values,
            }
        except Exception as e:
            swallow_warn('[CGN] infer_social_action failed', e,
                         key="logic.cgn.infer_social_action_failed", throttle=100)
            return fallback

    # ── Language Consumer Helpers ────────────────────────────────────────

    # DEPRECATED: use language_pipeline.load_concept_from_db(db_path, word)
    # instead. The standalone function works without a local CGN instance
    # (needed by consumer-client-only workers). This instance method is
    # retained for back-compat with any remaining dual-path callers.
    def load_concept(self, consumer: str, word: str) -> Optional[ConceptFeatures]:
        """Load a word from vocabulary DB as ConceptFeatures."""
        try:
            conn = sqlite3.connect(self._db_path, timeout=5.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            row = conn.execute(
                "SELECT word, felt_tensor, confidence, times_encountered, "
                "times_produced, learning_phase, created_at, "
                "COALESCE(sensory_context, '[]'), "
                "COALESCE(meaning_contexts, '[]'), "
                "COALESCE(cross_modal_conf, 0.0) "
                "FROM vocabulary WHERE word=?", (word,)).fetchone()
            conn.close()

            if not row:
                return None

            # Defensive parsing — handle binary/corrupt data gracefully
            try:
                ft_raw = row[1]
                if isinstance(ft_raw, bytes):
                    ft = [0.5] * 130  # Binary tensor from old code
                elif ft_raw:
                    ft = json.loads(ft_raw)
                else:
                    ft = [0.5] * 130
            except (json.JSONDecodeError, TypeError):
                ft = [0.5] * 130

            try:
                contexts = json.loads(row[7]) if row[7] and isinstance(row[7], str) else []
            except (json.JSONDecodeError, TypeError):
                contexts = []

            try:
                meanings = json.loads(row[8]) if row[8] and isinstance(row[8], str) else []
            except (json.JSONDecodeError, TypeError):
                meanings = []

            # Extract associations from meaning_contexts
            associations = {}
            for m in meanings:
                for a in m.get("associations", []):
                    if isinstance(a, (list, tuple)) and len(a) >= 2:
                        associations[a[0]] = associations.get(a[0], 0) + 0.1

            # Approximate age in epochs from creation time
            age = int((time.time() - (row[6] or time.time())) / 1.15)  # ~1.15s per epoch

            return ConceptFeatures(
                concept_id=word,
                embedding=np.array(ft, dtype=np.float32),
                confidence=row[2],
                encounter_count=row[3],
                production_count=row[4],
                context_history=[{"ctx": c} for c in contexts[-10:]],
                associations=associations,
                age_epochs=max(0, age),
                cross_modal_conf=row[9],
                meaning_contexts=meanings,
                extra={"learning_phase": row[5]},
            )
        except Exception as e:
            swallow_warn(f"[CGN] load_concept('{word}') failed", e,
                         key="logic.cgn.load_concept_failed", throttle=100)
            return None

    # DEPRECATED: use language_pipeline.apply_grounding_action_to_db(
    #   db_path, word, action, state_132d) instead. Standalone function
    # for consumer-client-only workers. Retained for back-compat.
    def apply_grounding_action(self, word: str, action: GroundingAction,
                               sensory_ctx: SensoryContext = None) -> bool:
        """Apply a GroundingAction to a word in the vocabulary DB."""
        try:
            conn = sqlite3.connect(self._db_path, timeout=5.0)
            conn.execute("PRAGMA journal_mode=WAL")
            row = conn.execute(
                "SELECT confidence, felt_tensor, "
                "COALESCE(cross_modal_conf, 0.0), "
                "COALESCE(sensory_context, '[]') "
                "FROM vocabulary WHERE word=?", (word,)).fetchone()

            if not row:
                conn.close()
                return False

            def _db_float(v, default=0.0):
                if isinstance(v, dict):
                    return float(v.get("confidence", v.get("level", default)))
                if isinstance(v, bytes):
                    import struct as _st
                    try: return _st.unpack('<f', v)[0]
                    except Exception: return default
                try: return float(v) if v is not None else default
                except (TypeError, ValueError): return default
            old_conf = _db_float(row[0])
            try:
                ft = json.loads(row[1]) if row[1] and isinstance(row[1], str) else [0.5] * 130
            except (json.JSONDecodeError, TypeError):
                ft = [0.5] * 130
            old_xm = _db_float(row[2])
            try:
                contexts = json.loads(row[3]) if row[3] and isinstance(row[3], str) else []
            except (json.JSONDecodeError, TypeError):
                contexts = []

            # Apply confidence delta
            new_conf = max(0.0, min(1.0, old_conf + float(action.confidence_delta)))

            # Apply tensor plasticity (blend toward current state)
            if action.tensor_plasticity > 0.01 and sensory_ctx and sensory_ctx.state_132d is not None:
                state = sensory_ctx.state_132d
                p = action.tensor_plasticity
                for i in range(min(len(ft), len(state), 130)):
                    ft[i] = ft[i] * (1 - p) + float(state[i]) * p

            # Update cross_modal_conf (grounding actions increase it)
            xm_boost = 0.0
            if action.action_name in ("reinforce", "deepen", "consolidate"):
                xm_boost = 0.01
            elif action.action_name == "differentiate":
                xm_boost = 0.02  # Differentiation is high-quality grounding
            new_xm = min(1.0, old_xm + xm_boost)

            # Write back
            conn.execute(
                "UPDATE vocabulary SET confidence=?, felt_tensor=?, "
                "cross_modal_conf=? WHERE word=?",
                (new_conf, json.dumps(ft), new_xm, word))
            conn.commit()
            conn.close()
            return True

        except Exception as e:
            swallow_warn(f"[CGN] apply_grounding_action('{word}') failed", e,
                         key="logic.cgn.apply_grounding_action_failed", throttle=100)
            return False

    # ── Internal: Feature Building ─────────────────────────────���────────

    def _build_state_vector(self, concept: ConceptFeatures,
                            ctx: SensoryContext) -> np.ndarray:
        """Build 30D state vector for V(s) and Q(s,a) input.

        Layout:
          [0:5]   neuromods: DA, 5HT, NE, GABA, ACh
          [5:11]  MSL summary: top-3 attention + entropy + I_conf + convergence
          [11:20] state summary: body_avg, mind_feel, mind_think, spirit_avg,
                                 outer_avg, drift, trajectory, chi, pi_norm
          [20:29] concept summary: confidence, enc_norm, prod_norm, age_norm,
                                   xm_conf, assoc_density, ctx_diversity,
                                   tensor_mag, embedding_stability
          [29]    encounter_type encoding
        """
        vec = np.zeros(30, dtype=np.float32)

        # Neuromods [0:5] — handle both flat (float) and nested ({level, setpoint}) formats
        nm = ctx.neuromods or {}

        def _nm_val(key, alt_key=None, default=0.5):
            v = nm.get(key, nm.get(alt_key, default) if alt_key else default)
            if isinstance(v, dict):
                return float(v.get("level", default))
            return float(v)

        vec[0] = _nm_val("DA")
        vec[1] = _nm_val("5-HT", "5HT")
        vec[2] = _nm_val("NE")
        vec[3] = _nm_val("GABA")
        vec[4] = _nm_val("ACh")

        # MSL summary [5:11]
        if ctx.msl_attention is not None and len(ctx.msl_attention) >= 6:
            attn = ctx.msl_attention
            # Top-3 attention values
            top3 = sorted(attn, reverse=True)[:3]
            vec[5:8] = top3
            # Entropy of attention
            attn_norm = attn / (np.sum(attn) + 1e-10)
            entropy = -np.sum(attn_norm * np.log(attn_norm + 1e-10))
            vec[8] = min(1.0, entropy / 4.0)  # Normalize
        cc = ctx.concept_confidences or {}

        def _cc_val(v):
            if isinstance(v, dict):
                return float(v.get("confidence", v.get("level", 0.0)))
            return float(v) if v is not None else 0.0

        vec[9] = _cc_val(cc.get("I", 0.0))
        vec[10] = (sum(_cc_val(v) for v in cc.values()) / max(len(cc), 1)) if cc else 0.0

        # State summary [11:20]
        if ctx.state_132d is not None and len(ctx.state_132d) >= 65:
            s = ctx.state_132d
            vec[11] = float(np.mean(s[:5]))     # body avg
            vec[12] = float(np.mean(s[5:15]))   # mind feel avg
            vec[13] = float(np.mean(s[15:20]))  # mind think avg
            vec[14] = float(np.mean(s[20:65]))  # spirit avg
            if len(s) > 65:
                vec[15] = float(np.mean(s[65:95]))  # outer avg
            vec[16] = float(np.std(s[:65]))  # drift proxy
        vec[17] = 0.5  # trajectory placeholder
        vec[18] = 0.5  # chi placeholder
        vec[19] = min(1.0, ctx.epoch / 500000.0) if ctx.epoch else 0.0

        # Concept summary [20:29]
        def _safe_f(v, default=0.0):
            if isinstance(v, dict):
                return float(v.get("confidence", v.get("level", default)))
            if isinstance(v, bytes):
                return default
            try:
                return float(v) if v is not None else default
            except (TypeError, ValueError):
                return default
        vec[20] = _safe_f(concept.confidence)
        vec[21] = min(1.0, _safe_f(concept.encounter_count) / 100.0)
        vec[22] = min(1.0, _safe_f(concept.production_count) / 50.0)
        vec[23] = min(1.0, _safe_f(concept.age_epochs) / 300000.0)
        vec[24] = _safe_f(concept.cross_modal_conf)
        vec[25] = min(1.0, len(concept.associations) / 10.0)
        vec[26] = min(1.0, len(concept.context_history) / 10.0)
        if concept.embedding is not None and len(concept.embedding) > 0:
            vec[27] = min(1.0, float(np.linalg.norm(concept.embedding)) / 10.0)
        vec[28] = min(1.0, len(concept.meaning_contexts) / 5.0)

        # Encounter type [29]
        _enc_map = {"comprehension": 0.2, "production": 0.4,
                    "teaching": 0.6, "reasoning": 0.8, "bootstrap": 0.1,
                    "arc_discovery": 0.9, "social_interaction": 0.3}
        vec[29] = _enc_map.get(ctx.encounter_type, 0.5)

        return vec

    @staticmethod
    def _map_range(value: float, low: float, high: float) -> float:
        """Map [0, 1] → [low, high]."""
        return low + value * (high - low)

    # ── Internal: Training ───────────────────────��──────────────────────

    def _train_value_net(self, batch_size: int = 32, steps: int = 10) -> float:
        """Train shared V(s) via TD(0) from buffer."""
        all_t = self._buffer.get_all()
        if len(all_t) < batch_size:
            return 0.0

        total_loss = 0.0
        for _ in range(steps):
            # Sample batch
            indices = np.random.choice(len(all_t), min(batch_size, len(all_t)),
                                       replace=False)
            states = torch.FloatTensor(np.array([all_t[i].state for i in indices]))
            rewards = torch.FloatTensor([all_t[i].reward for i in indices])

            # V(s) prediction
            v_pred = self._value_net(states)

            # Target: reward (simple MC return since we don't have next-state easily)
            loss = nn.functional.mse_loss(v_pred, rewards)

            self._value_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._value_net.parameters(), 1.0)
            self._value_optimizer.step()
            total_loss += loss.item()

        return total_loss / max(steps, 1)

    def _train_consumer_policy(self, consumer: str,
                               batch_size: int = 32,
                               steps: int = 15) -> float:
        """Train consumer Q(s,a) with REINFORCE + advantage (reward - V(s))."""
        transitions = self._buffer.get_consumer_transitions(consumer)
        if len(transitions) < batch_size:
            return 0.0

        net = self._action_nets[consumer]
        optimizer = self._action_optimizers[consumer]
        total_loss = 0.0

        for _ in range(steps):
            indices = np.random.choice(len(transitions),
                                       min(batch_size, len(transitions)),
                                       replace=False)
            states = torch.FloatTensor(
                np.array([transitions[i].state for i in indices]))
            actions = torch.LongTensor([transitions[i].action for i in indices])
            rewards = torch.FloatTensor([transitions[i].reward for i in indices])

            # Compute advantage = reward - V(s)
            with torch.no_grad():
                baselines = self._value_net(states)
            advantages = rewards - baselines

            # Forward
            action_logits, _ = net(states)
            log_probs = torch.log_softmax(action_logits, dim=-1)
            selected_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

            # REINFORCE loss
            policy_loss = -(selected_log_probs * advantages).mean()

            # Entropy bonus for exploration
            entropy = -(torch.softmax(action_logits, dim=-1) *
                        log_probs).sum(dim=-1).mean()
            loss = policy_loss - 0.01 * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        return total_loss / max(steps, 1)

    # ── Canonical IQL learner (RFP_cgn_canonical_iql_upgrade §1.2) ─────────

    def _build_trajectory_links(self) -> None:
        """Derive s' / terminal for every buffered transition (RFP §7.A).

        The grounding trajectory is per (consumer, concept_id): a concept's
        next state is its state at the next time the SAME consumer grounds it.
        Computed lazily here (not at record time — the successor hasn't happened
        yet), so next_state can never go stale. The tail transition of each
        trajectory has no successor → terminal=True, V(s')=0 in the backup.
        Mutates the live CGNTransition objects in the buffer in place.
        """
        from collections import defaultdict
        groups: Dict[tuple, List[CGNTransition]] = defaultdict(list)
        for t in self._buffer.get_all():
            groups[(t.consumer, t.concept_id)].append(t)
        for _key, seq in groups.items():
            seq.sort(key=lambda x: x.timestamp)
            for i, t in enumerate(seq):
                if i + 1 < len(seq):
                    t.next_state = seq[i + 1].state
                    t.terminal = False
                else:
                    t.next_state = None
                    t.terminal = True

    @staticmethod
    def _expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
        """Asymmetric expectile regression loss L_τ(u)=|τ−1(u<0)|·u².

        diff = target − pred. τ>0.5 penalises under-estimation (pred<target)
        more heavily → V learns an OPTIMISTIC (upper-) expectile of Q, the
        core of IQL's implicit max without ever querying OOD actions. τ=0.5
        recovers ½·MSE.
        """
        weight = torch.where(diff < 0.0,
                             torch.as_tensor(1.0 - tau, dtype=diff.dtype),
                             torch.as_tensor(tau, dtype=diff.dtype))
        return (weight * diff.pow(2)).mean()

    @staticmethod
    def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
        """Polyak (EMA) update: θ_target ← (1−τ)·θ_target + τ·θ_source."""
        with torch.no_grad():
            for tp, sp in zip(target.parameters(), source.parameters()):
                tp.mul_(1.0 - tau).add_(tau * sp)

    def _train_iql(self, dream_phase: bool = True) -> dict:
        """Canonical IQL consolidation pass over the shared buffer.

        Per consumer: expectile-V regression toward Q_target(s,a), Bellman-Q
        backup toward r+γ·(1−done)·V(s'), and advantage-weighted-regression
        policy extraction. V(s) is shared across consumers (trained against each
        consumer's Q_target at its taken action); Q(s,a) and π(a|s) are
        per-consumer. Returns {"v_loss": mean, "consumers": {name: {...}}}.
        """
        self._build_trajectory_links()
        steps = 20 if dream_phase else 5
        batch_size = 32 if dream_phase else 16
        out: Dict[str, dict] = {}
        v_losses: List[float] = []

        # Same dynamic-priority ordering as the legacy path (Sigma-inspired).
        sorted_consumers = sorted(
            self._consumers.items(),
            key=lambda x: (-self._compute_reward_velocity(x[0]),
                           x[1].consolidation_priority))

        for name, _config in sorted_consumers:
            transitions = self._buffer.get_consumer_transitions(name)
            if len(transitions) < 5 or name not in self._q_nets:
                out[name] = {"skipped": True, "transitions": len(transitions)}
                continue
            v_l, q_l, p_l = self._iql_update_consumer(
                name, transitions, batch_size=batch_size, steps=steps)
            v_losses.append(v_l)
            out[name] = {
                "v_loss": round(v_l, 6),
                "q_loss": round(q_l, 6),
                "policy_loss": round(p_l, 6),
                "transitions": len(transitions),
            }

        return {"v_loss": (sum(v_losses) / len(v_losses)) if v_losses else 0.0,
                "consumers": out}

    def _iql_update_consumer(self, consumer: str,
                             transitions: List[CGNTransition],
                             batch_size: int = 32,
                             steps: int = 20) -> Tuple[float, float, float]:
        """One consumer's IQL update loop. Returns (v_loss, q_loss, policy_loss)."""
        if len(transitions) < batch_size:
            batch_size = len(transitions)
        if batch_size < 2:
            return 0.0, 0.0, 0.0

        pi_net = self._action_nets[consumer]
        q_net = self._q_nets[consumer]
        q_target = self._q_targets[consumer]
        pi_opt = self._action_optimizers[consumer]
        q_opt = self._q_optimizers[consumer]
        feat_dim = self._consumers[consumer].feature_dims

        tau, beta, gamma = self._iql_tau, self._iql_beta, self._iql_gamma
        adv_clip, polyak = self._iql_adv_clip, self._iql_polyak

        tot_v = tot_q = tot_p = 0.0
        for _ in range(steps):
            idx = np.random.choice(len(transitions),
                                   min(batch_size, len(transitions)),
                                   replace=False)
            batch = [transitions[i] for i in idx]
            states = torch.FloatTensor(np.array([b.state for b in batch]))
            actions = torch.LongTensor([int(b.action) for b in batch])
            rewards = torch.FloatTensor([float(b.reward) for b in batch])
            nonterminal = torch.FloatTensor(
                [0.0 if b.terminal else 1.0 for b in batch])
            next_states = torch.FloatTensor(np.array([
                (b.next_state if b.next_state is not None
                 else np.zeros(feat_dim, dtype=np.float32)) for b in batch]))
            act_idx = actions.unsqueeze(1)

            # 1. V update — expectile regression toward Q_target(s, a_taken).
            with torch.no_grad():
                q_sa_tgt = q_target(states).gather(1, act_idx).squeeze(1)
            v_pred = self._value_net(states)
            v_loss = self._expectile_loss(q_sa_tgt - v_pred, tau)
            self._value_optimizer.zero_grad()
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(self._value_net.parameters(), 1.0)
            self._value_optimizer.step()

            # 2. Q update — Bellman backup with V(s') (never max_a Q → no OOD).
            with torch.no_grad():
                v_next = self._value_net(next_states) * nonterminal
                q_backup = rewards + gamma * v_next
            q_sa = q_net(states).gather(1, act_idx).squeeze(1)
            q_loss = nn.functional.mse_loss(q_sa, q_backup)
            q_opt.zero_grad()
            q_loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
            q_opt.step()

            # 3. Policy update — advantage-weighted regression (AWR).
            with torch.no_grad():
                adv = q_net(states).gather(1, act_idx).squeeze(1) \
                    - self._value_net(states)
                weight = torch.exp(beta * adv).clamp(max=adv_clip)
            logits, _ = pi_net(states)
            log_probs = torch.log_softmax(logits, dim=-1)
            selected = log_probs.gather(1, act_idx).squeeze(1)
            policy_loss = -(weight * selected).mean()
            pi_opt.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(pi_net.parameters(), 1.0)
            pi_opt.step()

            # 4. Polyak target update.
            self._soft_update(q_target, q_net, polyak)

            tot_v += float(v_loss.item())
            tot_q += float(q_loss.item())
            tot_p += float(policy_loss.item())

        return tot_v / steps, tot_q / steps, tot_p / steps

    def _decay_unused_concepts(self, factor: float = 0.995) -> None:
        """Gentle decay of concepts not recently encountered."""
        # Implemented via DB query — decay cross_modal_conf for stale words
        try:
            conn = sqlite3.connect(self._db_path, timeout=5.0)
            conn.execute("PRAGMA journal_mode=WAL")
            # Decay words not encountered in last 24h
            cutoff = time.time() - 86400
            conn.execute(
                "UPDATE vocabulary SET cross_modal_conf = cross_modal_conf * ? "
                "WHERE cross_modal_conf > 0.01 AND "
                "(last_encountered IS NULL OR last_encountered < ?)",
                (factor, cutoff))
            conn.commit()
            conn.close()
        except Exception as e:
            swallow_warn('[CGN] Decay failed', e,
                         key="logic.cgn.decay_failed", throttle=100)

    # ── Sigma / SOAR / Surprise Primitives ────────────────────────────

    def _compute_reward_velocity(self, consumer: str) -> float:
        """Compute reward velocity for dynamic consolidation priority.

        Higher velocity = consumer is learning faster = should consolidate first.
        Returns float (positive = improving, negative = declining, 0 = cold/stable).
        """
        transitions = self._buffer.get_consumer_transitions(consumer, max_count=50)
        rewarded = [t for t in transitions if t.reward > 0.0]
        if len(rewarded) < 10:
            return 0.0
        # Compare mean reward of recent half vs older half
        mid = len(rewarded) // 2
        old_mean = sum(t.reward for t in rewarded[:mid]) / max(1, mid)
        new_mean = sum(t.reward for t in rewarded[mid:]) / max(1, len(rewarded) - mid)
        return new_mean - old_mean

    def record_surprise(self, consumer: str, concept_id: str,
                        magnitude: float, context: dict = None) -> None:
        """Record a high-surprise event. All consumers can query shared surprises.

        Surprise is a universal learning signal — unexpected ARC patterns,
        unexpected persona responses, unexpected word usage all generate surprise.
        """
        self._surprise_buffer.append({
            "consumer": consumer,
            "concept_id": concept_id,
            "magnitude": magnitude,
            "ts": time.time(),
            "context": context or {},
        })
        # Keep last 100 surprises
        if len(self._surprise_buffer) > 100:
            self._surprise_buffer = self._surprise_buffer[-100:]

    # UNUSED_PUBLIC_API: cross-consumer surprise sharing surface. CGN collects
    # per-consumer surprises via record_outcome, but no consumer currently
    # queries peers. Reserved for planned higher-cognition arc (cross-domain
    # analogical reasoning — see rFP_cgn_orchestrator_promotion).
    def get_shared_surprises(self, consumer: str,
                             max_count: int = 10) -> List[dict]:
        """Get surprise events from OTHER consumers (cross-domain surprise sharing)."""
        return [s for s in self._surprise_buffer[-50:]
                if s["consumer"] != consumer][-max_count:]

    # UNUSED_PUBLIC_API: concept-journey telemetry surface. Populated by
    # the CGN sigma tracker; not yet surfaced via /v4/concept-lifecycle API
    # endpoint. Reserved for observability dashboards.
    def get_concept_lifecycle(self, concept_id: str) -> Optional[dict]:
        """Get concept's journey across consumers."""
        journey = self._concept_journeys.get(concept_id)
        if not journey:
            return None
        return {
            "concept_id": concept_id,
            "first_consumer": journey["first_consumer"],
            "first_ts": journey["first_ts"],
            "consumers_seen": list(journey.get("consumers_seen", set())),
            "cross_domain": len(journey.get("consumers_seen", set())) > 1,
        }

    # ── Persistence ──────────────────────────────────────────────────

    def _save_state(self) -> None:
        """Save CGN state (nets + buffer + stats) to disk."""
        try:
            path = os.path.join(self._state_dir, "cgn_state.pt")
            state = {
                "value_net": self._value_net.state_dict(),
                "total_groundings": self._total_groundings,
                "total_rewards": self._total_rewards,
                "consolidation_count": self._consolidation_count,
                "consumers": {},
            }
            for name, net in self._action_nets.items():
                _consumer_state = {
                    "action_net": net.state_dict(),
                    "config": {
                        "name": self._consumers[name].name,
                        "feature_dims": self._consumers[name].feature_dims,
                        "action_dims": self._consumers[name].action_dims,
                        "action_names": self._consumers[name].action_names,
                    },
                }
                # Persist the IQL Q(s,a) net (RFP §1.2). Target is re-derived as
                # a copy on load, so only the online Q net needs saving.
                if name in self._q_nets:
                    _consumer_state["q_net"] = self._q_nets[name].state_dict()
                state["consumers"][name] = _consumer_state

            # Save buffer (last 500 transitions for cold-start)
            buf_transitions = self._buffer.get_all(500)
            state["buffer"] = [{
                "consumer": t.consumer, "concept_id": t.concept_id,
                "state": t.state.tolist(), "action": t.action,
                "action_params": t.action_params.tolist(),
                "reward": t.reward, "epoch": t.epoch,
            } for t in buf_transitions]

            # Sigma / lifecycle / surprise persistence
            state["consumer_freq"] = self._consumer_freq
            state["concept_journeys"] = {
                k: {**v, "consumers_seen": list(v.get("consumers_seen", set()))}
                for k, v in self._concept_journeys.items()
            }
            # Phase B (§9.2) — persist already-emitted matured concepts so a restart
            # doesn't re-fire CGN_CONCEPT_GROUNDED for concepts that already matured.
            state["matured_emitted"] = list(self._matured_emitted)
            state["surprise_buffer"] = self._surprise_buffer[-50:]

            # HAOV: save verified rules per consumer
            state["haov"] = {}
            for name, tracker in self._haov_trackers.items():
                state["haov"][name] = {
                    "verified_rules": [
                        {"rule": h.rule, "consumer": h.consumer,
                         "action_context": h.action_context,
                         "predicted_effect": h.predicted_effect,
                         "predicted_magnitude": h.predicted_magnitude,
                         "confidence": h.confidence, "tests": h.tests,
                         "confirmations": h.confirmations,
                         "falsifications": h.falsifications, "source": h.source}
                        for h in tracker._verified_rules
                    ],
                    "stats": tracker._stats,
                }

            torch.save(state, path)
            logger.info("[CGN] State saved: %d consumers, %d buffer entries",
                        len(state["consumers"]), len(buf_transitions))

            # Save HAOV stats + consumer_freq as JSON sidecar (torch-free API
            # access). consumer_freq rides under the reserved "_consumer_freq"
            # key so the flat per-consumer HAOV map stays unambiguous — the API
            # reader pops it before iterating consumers
            # (BUG-CGN-CONSUMER-FREQ-INVISIBLE-VIA-API-SIDECAR-20260526).
            if state.get("haov") or state.get("consumer_freq"):
                import json as _json
                payload = dict(state.get("haov") or {})
                payload["_consumer_freq"] = dict(state.get("consumer_freq") or {})
                # Per-consumer causal-generator telemetry (transitions_observed,
                # candidates_active/ready, promoted_total, below_threshold_skips)
                # rides under the reserved "_causal_generator" key — the API
                # reader pops it before iterating consumers. Splits HAOV-formation
                # dormancy into producer-starvation vs uncalibrated-threshold
                # (DEFERRED G1 / OBS-haov-efficacy-rewire-soak F3 diagnosis).
                payload["_causal_generator"] = self.get_causal_generator_stats()
                haov_path = os.path.join(self._state_dir, "haov_stats.json")
                try:
                    with open(haov_path, "w") as _hf:
                        _json.dump(payload, _hf)
                except Exception:
                    pass  # Non-critical

            # ── pattern_logic inner feed (RFP_pattern_logic §7.1) — ADDITIVE +
            # READ-ONLY. Export the FULL reasoning_strategy hypothesis set (NOT
            # just _verified_rules — pattern_logic needs the falsified ones too, as
            # NEGATIVE verified-transitions) so the pattern_logic_worker (separate
            # process) observes the inner substrate. Serializes tracker state only;
            # touches no consumer net / buffer / reward → cannot affect grounding or
            # the cgn_beta_state→emot_cgn coupling (the CRITICAL-NO blast radius).
            try:
                import json as _json2
                _rs_tracker = self._haov_trackers.get("reasoning_strategy")
                if _rs_tracker is not None:
                    _rs_hyps = [
                        {"rule": h.rule, "action_context": h.action_context,
                         "predicted_effect": h.predicted_effect,
                         "confidence": h.confidence, "tests": h.tests,
                         "confirmations": h.confirmations,
                         "falsifications": h.falsifications, "source": h.source}
                        for h in list(_rs_tracker._hypotheses)
                    ]
                    _rs_payload = {"version": 1, "exported_at": time.time(),
                                   "consumer": "reasoning_strategy",
                                   "hypotheses": _rs_hyps}
                    _rs_path = os.path.join(
                        self._state_dir, "haov_reasoning_strategy_snapshot.json")
                    _rs_tmp = _rs_path + ".tmp"
                    with open(_rs_tmp, "w") as _rf:
                        _json2.dump(_rs_payload, _rf)
                    os.replace(_rs_tmp, _rs_path)
            except Exception:
                pass  # Non-critical — additive feed
        except Exception as e:
            logger.warning("[CGN] Save failed: %s", e)

    def _load_state(self) -> None:
        """Load CGN state from disk if available."""
        path = os.path.join(self._state_dir, "cgn_state.pt")
        if not os.path.exists(path):
            return

        try:
            state = torch.load(path, map_location="cpu", weights_only=False)

            self._value_net.load_state_dict(state["value_net"])
            self._total_groundings = state.get("total_groundings", 0)
            self._total_rewards = state.get("total_rewards", 0.0)
            self._consolidation_count = state.get("consolidation_count", 0)

            # Restore consumer nets
            for name, cstate in state.get("consumers", {}).items():
                cfg = cstate.get("config", {})
                config = CGNConsumerConfig(
                    name=cfg.get("name", name),
                    feature_dims=cfg.get("feature_dims", 30),
                    action_dims=cfg.get("action_dims", 8),
                    action_names=cfg.get("action_names", []),
                )
                self.register_consumer(config)
                self._action_nets[name].load_state_dict(cstate["action_net"])
                # Restore the IQL Q net if present (legacy state files predate
                # it → leave the freshly-initialised Q net). Re-sync the target.
                _q_sd = cstate.get("q_net")
                if _q_sd is not None and name in self._q_nets:
                    self._q_nets[name].load_state_dict(_q_sd)
                    self._q_targets[name].load_state_dict(_q_sd)

            # Restore buffer
            for bt in state.get("buffer", []):
                t = CGNTransition(
                    consumer=bt["consumer"],
                    concept_id=bt["concept_id"],
                    state=np.array(bt["state"], dtype=np.float32),
                    action=bt["action"],
                    action_params=np.array(bt["action_params"], dtype=np.float32),
                    reward=bt["reward"],
                    epoch=bt.get("epoch", 0),
                    timestamp=time.time(),
                )
                self._buffer.add(t)

            # Sigma / lifecycle / surprise restoration (backward-compatible)
            self._consumer_freq = state.get("consumer_freq", {})
            raw_journeys = state.get("concept_journeys", {})
            self._concept_journeys = {
                k: {**v, "consumers_seen": set(v.get("consumers_seen", []))}
                for k, v in raw_journeys.items()
            }
            # Phase B (§9.2) — restore already-emitted matured concepts (don't re-fire).
            self._matured_emitted = set(state.get("matured_emitted", []))
            self._surprise_buffer = state.get("surprise_buffer", [])

            # HAOV: restore verified rules per consumer
            for name, hdata in state.get("haov", {}).items():
                if name in self._haov_trackers:
                    tracker = self._haov_trackers[name]
                    for rd in hdata.get("verified_rules", []):
                        h = GeneralizedHypothesis(
                            rule=rd["rule"], consumer=rd["consumer"],
                            action_context=rd.get("action_context", {}),
                            predicted_effect=rd.get("predicted_effect", "unknown"),
                            predicted_magnitude=rd.get("predicted_magnitude", 0.0),
                            confidence=rd.get("confidence", 0.5),
                            tests=rd.get("tests", 0),
                            confirmations=rd.get("confirmations", 0),
                            falsifications=rd.get("falsifications", 0),
                            source=rd.get("source", "persisted"),
                        )
                        tracker._verified_rules.append(h)
                        tracker._hypotheses.append(h)
                    tracker._stats = hdata.get("stats", tracker._stats)

            logger.info("[CGN] State loaded: groundings=%d, rewards=%.2f, "
                        "consolidations=%d, buffer=%d",
                        self._total_groundings, self._total_rewards,
                        self._consolidation_count, self._buffer.size())
        except Exception as e:
            logger.warning("[CGN] Load failed (starting fresh): %s", e)
