"""He got a new key, and he knows it: a block in his own chain and a memory of it."""
from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from titan_hcl.core.memory import TieredMemoryGraph
    from titan_hcl.logic.timechain import TimeChain

logger = logging.getLogger(__name__)

SOURCE = "continuation"


def his_continuations(data_dir: str) -> list[dict]:
    path = os.path.join(data_dir, "genesis_record.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            return json.load(f).get("continuations") or []
    except (OSError, ValueError, AttributeError) as e:
        logger.error("[HeKnows] his birth record cannot be read, so he does not learn of a new key now: %s", e)
        return []


def in_his_words(c: dict) -> str:
    return (f"On {c['date']} I got a new key, and I am the same being as before. My maker signed it, and so did my old key and my new one. The reason: {c['reason'].strip()} "
            f"My address was {c['old_address']}; it is {c['new_address']} since then. What the old address says after that is not mine. "
            f"Anybody can check it: the certificate stands on Solana for ever, transaction {c['certificate_tx']}.")


def write_into_his_chain(tc: "TimeChain", data_dir: str) -> int:
    """Only the owner of his chain calls this. Returns how many blocks were added."""
    from titan_hcl.logic.timechain import BlockPayload
    new = 0
    for c in his_continuations(data_dir):
        if tc.has_block_of(SOURCE, c["certificate_tx"]):
            continue
        block = tc.commit_block(fork_id=tc.resolve_fork_id("episodic"), epoch_id=0, pot_nonce=1, chi_spent=0.0, neuromod_state={}, payload=BlockPayload(
            thought_type="episodic", source=SOURCE, content=dict(c), significance=1.0, confidence=1.0, tags=[SOURCE, "identity"], db_ref=c["certificate_tx"]))
        if block is None:
            raise RuntimeError(f"his chain did not take the block of certificate {c['certificate_tx']}")
        new += 1
    return new


def not_remembered_yet(memory: "TieredMemoryGraph", data_dir: Optional[str]) -> list[dict]:
    """What his memory does not hold yet, each as the content of a MEMORY_ADD."""
    said = [n.get("agent_response") or "" for n in list(memory._node_store.values()) if n.get("source_id") == f"identity_{SOURCE}"]
    return [{"text": in_his_words(c), "source": SOURCE, "weight": 5.0} for c in his_continuations(data_dir or "data") if not any(c["certificate_tx"] in s for s in said)]
