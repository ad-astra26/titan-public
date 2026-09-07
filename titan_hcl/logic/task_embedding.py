"""titan_hcl/logic/task_embedding.py — helpers."""

from __future__ import annotations

import hashlib

import numpy as np


# Fixed projection matrix for the state-vector half of the embedding.
# Deterministic seed makes embeddings reproducible across restarts.
_STATE_PROJ_SEED = 42
_STATE_VEC_DIM = 132


def _state_projection(target_dim: int) -> np.ndarray:
    """Return a deterministic 132 → target_dim projection matrix."""
    rng = np.random.default_rng(_STATE_PROJ_SEED)
    return rng.standard_normal((_STATE_VEC_DIM, target_dim)).astype(np.float32) * 0.1


# Cache the projection matrix per dim — typically dim=16 for the half-embedding
_PROJ_CACHE: dict = {}


def _get_proj(target_dim: int) -> np.ndarray:
    if target_dim not in _PROJ_CACHE:
        _PROJ_CACHE[target_dim] = _state_projection(target_dim)
    return _PROJ_CACHE[target_dim]


def _hash_categorical(domain: str, trigger_reason: str) -> int:
    """Stable hash of (domain, trigger_reason). Identical inputs → identical seed."""
    payload = f"{domain or '_'}::{trigger_reason or '_'}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def encode_task(
    domain: str | None,
    trigger_reason: str | None,
    state_vector: list | np.ndarray | None,
    dim: int = 32,
) -> np.ndarray:
    """Encode a meta-reasoning task into a fixed-size embedding vector."""
    if dim < 4 or dim % 2 != 0:
        raise ValueError(f"task embedding dim must be even and >= 4, got {dim}")
    half = dim // 2

    # Categorical half: deterministic RNG seeded by hash of (domain, trigger)
    seed = _hash_categorical(domain or "", trigger_reason or "")
    cat_rng = np.random.default_rng(seed)
    cat_emb = cat_rng.standard_normal(half).astype(np.float32)

    # State half: project the 132D state vector through a fixed random matrix
    if state_vector is None:
        state_emb = np.zeros(half, dtype=np.float32)
    else:
        sv = np.asarray(list(state_vector)[:_STATE_VEC_DIM], dtype=np.float32)
        if sv.size < _STATE_VEC_DIM:
            sv = np.pad(sv, (0, _STATE_VEC_DIM - sv.size))
        proj = _get_proj(half)
        state_emb = sv @ proj

    return np.concatenate([cat_emb, state_emb]).astype(np.float32)


def extract_chain_template(chain: list) -> str:
    """Extract a normalized template string from a meta-chain."""
    if not chain:
        return ""
    prims = []
    for step in chain:
        if not isinstance(step, str):
            continue
        prim = step.split(".")[0]
        prims.append(prim)
    return "→".join(prims)


def template_to_primitive_list(template: str) -> list[str]:
    """Inverse of extract_chain_template — split a template back to a list."""
    if not template:
        return []
    return template.split("→")
