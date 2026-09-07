"""ACT-R base-level activation B_i — pure math module."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Defaults match arch; runtime values come from titan_params.toml.
DEFAULT_DECAY_D = 0.5
DEFAULT_WINDOW_N = 20

EPSILON_AGE_S = 1e-3


@dataclass
class ActivationState:
    """In-memory representation of one activation_state row."""

    item_id: str
    last_access: float = 0.0
    access_log: list[float] = field(default_factory=list)   # last `n` access timestamps, ascending
    access_count: int = 0
    first_access: float = 0.0
    base_level: float = 0.0
    last_recompute: float = 0.0


def record_access(state: ActivationState, ts: float, window_n: int = DEFAULT_WINDOW_N) -> None:
    """Use-gated reinforcement. Mutates `state` in place."""
    state.access_log.append(ts)
    if len(state.access_log) > window_n:
        state.access_log = state.access_log[-window_n:]
    state.last_access = ts
    state.access_count += 1
    # Pin first_access on the very first access only (using access_count
    # after the increment — never use `first_access == 0.0` as a sentinel
    # since 0.0 is a legitimate timestamp value).
    if state.access_count == 1:
        state.first_access = ts


def base_level(
    state: ActivationState,
    now: float,
    d: float = DEFAULT_DECAY_D,
    window_n: int = DEFAULT_WINDOW_N,
) -> float:
    """Compute B_i for `state` at time `now`."""
    if state.access_count == 0 or not state.access_log:
        return float("-inf")

    sum_powers = 0.0
    for t_j in state.access_log:
        age = max(now - t_j, EPSILON_AGE_S)
        sum_powers += age ** (-d)

    retained = len(state.access_log)
    tail_count = state.access_count - retained
    if tail_count > 0:
        # `first_access` is pinned on the very first record_access call and
        # never touched afterward — see record_access — so this is reliable
        # even when first_access == 0.0 (a legitimate timestamp).
        age_first = max(now - state.first_access, EPSILON_AGE_S)
        if d < 1.0:
            sum_powers += tail_count * (age_first ** (-d)) / (1.0 - d)
        else:
            # Degenerate range — fall back to a per-item average. Not
            # canonical-ACT-R; only protects against bad config.
            sum_powers += tail_count * (age_first ** (-d))

    if sum_powers <= 0.0:
        return float("-inf")
    return math.log(sum_powers)


def base_level_batch(
    states,
    now: float,
    d: float = DEFAULT_DECAY_D,
    window_n: int = DEFAULT_WINDOW_N,
) -> np.ndarray:
    """"""
    n = len(states)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    # Size to the ACTUAL longest log (NOT window_n) so the sum covers every
    # retained timestamp exactly as the scalar loop does — base_level ignores
    # window_n and iterates the whole access_log.
    max_len = max((len(s.access_log) for s in states), default=0)
    if max_len == 0:
        return np.full(n, -np.inf, dtype=np.float64)   # every item cold
    logs = np.full((n, max_len), np.nan, dtype=np.float64)
    retained = np.empty(n, dtype=np.int64)
    access_count = np.empty(n, dtype=np.int64)
    first_access = np.empty(n, dtype=np.float64)
    for i, st in enumerate(states):
        log = st.access_log
        r = len(log)
        if r:
            logs[i, :r] = log
        retained[i] = r
        access_count[i] = st.access_count
        first_access[i] = st.first_access
    # Σ max(now − t_j, ε)^(−d) over the retained log (NaN pad → skipped by nansum).
    ages = np.maximum(now - logs, EPSILON_AGE_S)        # NaN propagates through maximum
    sum_powers = np.nansum(ages ** (-d), axis=1)         # NaN → 0 contribution
    # Petrov O(1) tail for the (access_count − retained) older accesses.
    tail_count = access_count - retained
    age_first = np.maximum(now - first_access, EPSILON_AGE_S)
    tail_div = (1.0 - d) if d < 1.0 else 1.0             # match the scalar degenerate branch
    tail_term = np.where(tail_count > 0,
                         tail_count * (age_first ** (-d)) / tail_div, 0.0)
    sum_powers = sum_powers + tail_term
    # B_i = ln(sum_powers); −inf for cold (count==0 | empty log) or sum≤0 — same as base_level.
    out = np.full(n, -np.inf, dtype=np.float64)
    valid = (access_count > 0) & (retained > 0) & (sum_powers > 0.0)
    out[valid] = np.log(sum_powers[valid])
    return out


def recompute_all(
    states: list[ActivationState],
    now: float,
    d: float = DEFAULT_DECAY_D,
    window_n: int = DEFAULT_WINDOW_N,
) -> int:
    """Recompute B_i for every state. Returns the count actually touched."""
    n_touched = 0
    for state in states:
        new_bi = base_level(state, now, d=d, window_n=window_n)
        if new_bi != state.base_level or state.last_recompute == 0.0:
            state.base_level = new_bi
            state.last_recompute = now
            n_touched += 1
    return n_touched
