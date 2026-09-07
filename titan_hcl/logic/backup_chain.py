"""Backup anchor chain utilities —."""

import json
import os
from typing import Optional


def chain_path(titan_id: str, base_dir: str = "data") -> str:
    return os.path.join(base_dir, f"backup_anchor_chain_{titan_id}.json")


def read_chain(titan_id: str, base_dir: str = "data") -> list:
    p = chain_path(titan_id, base_dir)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("anchors", [])
    return []


def verify_chain(anchors: list) -> dict:
    """Walk the chain. Return {ok, length, break_index, break_reason}."""
    if not anchors:
        return {"ok": True, "length": 0, "break_index": None, "break_reason": None}

    # Genesis: prev must be empty
    first = anchors[0]
    if first.get("prev_anchor_hash", "") not in ("", None):
        return {
            "ok": False, "length": len(anchors), "break_index": 0,
            "break_reason": "genesis entry has non-empty prev_anchor_hash",
        }

    for i in range(1, len(anchors)):
        expected = anchors[i - 1].get("archive_hash", "")
        got = anchors[i].get("prev_anchor_hash", "")
        if expected != got:
            return {
                "ok": False, "length": len(anchors), "break_index": i,
                "break_reason": (
                    f"entry[{i}].prev_anchor_hash={got[:16]}... "
                    f"does not match entry[{i-1}].archive_hash={expected[:16]}..."
                ),
            }
    return {"ok": True, "length": len(anchors), "break_index": None, "break_reason": None}


def verify_chain_file(titan_id: str, base_dir: str = "data") -> dict:
    """Convenience: read then verify. Returns same shape as verify_chain."""
    return verify_chain(read_chain(titan_id, base_dir))
