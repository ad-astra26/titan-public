"""EMOT-CGN thin encoder — assembles Titan's native state for the bundle ( bridge encoder)."""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from .emot_bundle_protocol import (
    FELT_TENSOR_DIM, TRAJECTORY_DIM, SPACE_TOPOLOGY_DIM, NEUROMOD_DIM,
    HORMONE_DIM, NS_URGENCY_DIM, CGN_BETA_DIM, MSL_ACT_DIM, PI_PHASE_DIM,
    ENCODER_THIN_ASSEMBLY,
)

logger = logging.getLogger(__name__)


class ThinEmotEncoder:
    """Pure-assembly encoder — no projection, no training, no cold-start."""

    NOVELTY_EMA_MEAN_ALPHA = 0.05    # ~20-observation half-life for trajectory baseline
    NOVELTY_EMA_DEV_ALPHA = 0.02     # ~50-observation half-life for deviation baseline
    NOVELTY_WARMUP_OBS = 10          # first N observations return 0.5 (neutral)
    NOVELTY_FLOOR_DEV = 0.01         # prevent tiny-variance amplification when state is very still

    def __init__(self, titan_id: str = "T1"):
        self._titan_id = str(titan_id)

        # Novelty proxy — EMA-based rescaled deviation. Cheap, self-calibrating,
        # produces real dynamic range (0.0-1.0) even before HDBSCAN regions
        # graduate. Replaced by region-membership distance at Tier-2.
        self._ema_mean: Optional[np.ndarray] = None    # exponential moving average of core 168D state
        self._ema_dev: float = 0.1                      # EMA of |core - ema_mean| (scalar, normalized by sqrt(dim))
        self._running_count: int = 0                    # observation count (for warmup gate)

        # EMA of recent terminal rewards → valence proxy.
        self._reward_ema: float = 0.5
        self._reward_ema_alpha: float = 0.05

    def encoder_id(self) -> int:
        return ENCODER_THIN_ASSEMBLY

    def encode(
        self,
        *,
        felt_tensor_130d=None,
        trajectory_2d=None,
        space_topology_30d=None,
        neuromod_state_6d=None,
        hormone_levels_11d=None,
        ns_urgencies_11d=None,
        cgn_beta_states_8d=None,
        msl_activations_6d=None,
        pi_phase_6d=None,
        last_terminal_reward: Optional[float] = None,
    ) -> dict:
        """Assemble native state + compute derived scalars."""
        def _vec(x, n: int) -> np.ndarray:
            if x is None:
                return np.zeros(n, dtype=np.float32)
            arr = np.asarray(x, dtype=np.float32).reshape(-1)
            if arr.size < n:
                out = np.zeros(n, dtype=np.float32)
                out[:arr.size] = arr
                return out
            return arr[:n]

        felt = _vec(felt_tensor_130d, FELT_TENSOR_DIM)
        traj = _vec(trajectory_2d, TRAJECTORY_DIM)
        space = _vec(space_topology_30d, SPACE_TOPOLOGY_DIM)
        neuromod = _vec(neuromod_state_6d, NEUROMOD_DIM)
        hormones = _vec(hormone_levels_11d, HORMONE_DIM)
        ns_urg = _vec(ns_urgencies_11d, NS_URGENCY_DIM)
        cgn_b = _vec(cgn_beta_states_8d, CGN_BETA_DIM)
        msl_act = _vec(msl_activations_6d, MSL_ACT_DIM)
        pi_ph = _vec(pi_phase_6d, PI_PHASE_DIM)

        # Valence: reward EMA remapped from [0,1] to [-1,+1].
        if last_terminal_reward is not None:
            r = float(max(0.0, min(1.0, last_terminal_reward)))
            self._reward_ema = (
                (1.0 - self._reward_ema_alpha) * self._reward_ema
                + self._reward_ema_alpha * r
            )
        valence = float(max(-1.0, min(1.0, 2.0 * (self._reward_ema - 0.5))))

        # Arousal: mean of DA (idx 0) + NE (idx 2), remapped [0,1]→[-1,+1].
        if neuromod.size >= 3:
            nm_arousal = float((neuromod[0] + neuromod[2]) * 0.5)
        else:
            nm_arousal = 0.5
        arousal = float(max(-1.0, min(1.0, 2.0 * nm_arousal - 1.0)))

        # Novelty proxy: cosine distance from running centroid over the
        # CORE consciousness state (native 168D). Warm-up: <10 obs → 0.5.
        core = np.concatenate([felt, traj, space, neuromod], axis=0)
        novelty = self._update_novelty(core)

        return {
            "felt_tensor_130d": felt,
            "trajectory_2d": traj,
            "space_topology_30d": space,
            "neuromod_state_6d": neuromod,
            "hormone_levels_11d": hormones,
            "ns_urgencies_11d": ns_urg,
            "cgn_beta_states_8d": cgn_b,
            "msl_activations_6d": msl_act,
            "pi_phase_6d": pi_ph,
            "valence": valence,
            "arousal": arousal,
            "novelty": novelty,
        }

    def _update_novelty(self, core: np.ndarray) -> float:
        """"""
        try:
            import math as _m

            # First call — initialize and return neutral 0.5.
            if self._ema_mean is None:
                self._ema_mean = core.copy()
                self._running_count = 1
                return 0.5

            # Step 1: compute current deviation from EMA baseline BEFORE updating.
            # Normalize by sqrt(dim) so the magnitude is comparable across
            # different core sizes (if we ever change the schema).
            delta = core - self._ema_mean
            current_dev = float(np.linalg.norm(delta)) / _m.sqrt(max(1, len(core)))

            # Step 2: compute novelty using the OLD dev baseline. Floor the
            # baseline so a genuinely still state doesn't amplify tiny
            # numerical noise into fake novelty.
            self._running_count += 1
            if self._running_count < self.NOVELTY_WARMUP_OBS:
                novelty = 0.5
            else:
                typical_dev = max(self._ema_dev, self.NOVELTY_FLOOR_DEV)
                # current ≈ typical → novelty ≈ 0.5
                # current ≈ 2×typical → novelty ≈ 1.0 (saturates)
                # current ≈ 0 → novelty ≈ 0.0 (state matches baseline exactly)
                novelty = float(min(1.0, current_dev / (2.0 * typical_dev)))

            # Step 3: update both EMAs for next call.
            a_mean = self.NOVELTY_EMA_MEAN_ALPHA
            a_dev = self.NOVELTY_EMA_DEV_ALPHA
            self._ema_mean = (
                (1.0 - a_mean) * self._ema_mean + a_mean * core
            ).astype(np.float32)
            self._ema_dev = (1.0 - a_dev) * self._ema_dev + a_dev * current_dev

            return float(max(0.0, min(1.0, novelty)))
        except Exception:
            return 0.5
