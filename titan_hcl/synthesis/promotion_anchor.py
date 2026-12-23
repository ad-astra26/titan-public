"""Promotion-anchor payload + deterministic tx_hash."""
from __future__ import annotations

import hashlib
from typing import Optional


def memory_type_for(source_id: Optional[str]) -> str:
    """ACT-R memory-type routing for a promoted node."""
    s = source_id or ""
    return "declarative" if s.startswith("identity_") else "episodic"


HASH_VERSION = 2


def _text_hashes(prompt: str, response: str, version: int) -> dict:
    """What a memory's hash says about its text."""
    if version == 1:
        return {"prompt_hash": hashlib.sha256(prompt[:100].encode()).hexdigest()[:16],
                "response_hash": hashlib.sha256(response[:100].encode()).hexdigest()[:16]}
    return {"v": version,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "response_sha256": hashlib.sha256(response.encode()).hexdigest()}


def stored_thought(row: dict) -> tuple[dict, str]:
    """What the chain would be told about a stored memory (a `thought_sidecar` row) as it is now, and its hash. The
    hash differs from the row's key when the memory was changed.
    """
    return build_promotion_tx(
        {"id": row["node_id"], "user_prompt": row["user_prompt"], "agent_response": row["agent_response"]},
        now=row["ts"], version=row["hash_version"], memory_type=row["memory_type"])


def stored_thought_hash(row: dict) -> str:
    return stored_thought(row)[1]


def build_promotion_tx(node: dict, *, now: float, version: int = HASH_VERSION,
                       memory_type: Optional[str] = None) -> tuple[dict, str]:
    """Return ``(timechain_commit_payload, tx_hash_hex)`` for a promoted node."""
    node_id = node.get("id")
    prompt = node.get("user_prompt", "") or ""
    response = node.get("agent_response", "") or ""
    mem_type = memory_type or memory_type_for(node.get("source_id"))
    payload = {
        "fork": mem_type,
        "thought_type": mem_type,
        "source": "memory_promotion",
        "epoch_id": 0,            # explicit → deterministic hash input
        "timestamp": now,         # explicit → deterministic hash input
        "content": {
            "event": "MEMORY_PROMOTED",
            "node_id": node_id,
            **_text_hashes(prompt, response, version),
        },
        "significance": 0.5,
        "novelty": 0.6,
        "coherence": 0.5,
        "tags": ["memory_node", "promoted", "persistent", mem_type],
        "db_ref": f"memory_nodes:{node_id}",
        # Felt-at-lived-time. NOT a tx_hash input (hash = {t,s,e,g,c,a,ts}
        # timechain_v2.py compute_hash) → additive chain-envelope provenance, zero
        # determinism/idempotency impact.
        "neuromods": (node.get("neuromod_context")
                      if isinstance(node.get("neuromod_context"), dict) else {}),
        "chi_available": 0.5,
        "attention": 0.5,
        "i_confidence": 0.5,
        "chi_coherence": 0.3,
    }
    # Compute the hash via the SAME path the chain uses → byte-identical key.
    from titan_hcl.logic.timechain_v2 import Transaction
    tx_hash = Transaction.from_commit_payload(payload).compute_hash().hex()
    return payload, tx_hash


__all__ = ["HASH_VERSION", "memory_type_for", "build_promotion_tx", "stored_thought", "stored_thought_hash"]
