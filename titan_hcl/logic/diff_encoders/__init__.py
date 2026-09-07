"""Per-format diff encoders for the sovereign backup pipeline."""

from __future__ import annotations

import hashlib
import os
from typing import Optional

from . import full_ship, timechain_tail, xdelta3

# Module dispatch by encoder name
ENCODERS = {
    "timechain_tail": timechain_tail,
    "xdelta3": xdelta3,
    "full_ship": full_ship,
}


SMALL_JSON_THRESHOLD_BYTES = 10 * 1024   # < 10 KB → full-ship


def select_encoder(path: str, format_hint: Optional[str] = None) -> str:
    """Pick encoder name for a given file path"""
    if format_hint == "timechain_bin":
        return "timechain_tail"
    if format_hint in ("db", "large_json", "xdelta3"):
        return "xdelta3"
    if format_hint in ("faiss", "small_json", "full_ship"):
        return "full_ship"

    # Extension-based dispatch (used when caller didn't hint)
    lower = path.lower()
    if lower.endswith(".bin") and "/timechain/chain_" in lower:
        return "timechain_tail"
    if lower.endswith((".db", ".duckdb", ".kuzu", ".sqlite")):
        return "xdelta3"
    if lower.endswith(".faiss"):
        return "full_ship"  # weekly cadence — skip daily handled by caller
    if lower.endswith(".json"):
        # Size-based for JSON
        try:
            sz = os.path.getsize(path)
            return "full_ship" if sz < SMALL_JSON_THRESHOLD_BYTES else "xdelta3"
        except OSError:
            return "full_ship"  # safe default — never wedge on missing file
    # Default: full_ship for unknown types (safest)
    return "full_ship"


def file_merkle_root(path: str) -> str:
    """SHA256 of file contents — used as `merkle_root` for event Merkle commit. NOT a Merkle tree; just a flat
    content hash (tarballs are flat enough that tree-hashing adds no integrity beyond the sha256 we already
    compute). The naming matches field.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_diff(current_path: str, baseline_path: Optional[str] = None,
                format_hint: Optional[str] = None, **opts) -> dict:
    """Top-level dispatch: pick encoder + delegate."""
    encoder_name = select_encoder(current_path, format_hint)
    encoder = ENCODERS[encoder_name]
    result = encoder.encode_diff(current_path, baseline_path, **opts)
    result["encoder"] = encoder_name
    return result


def apply_diff(baseline_path: Optional[str], diff_dict: dict,
               output_path: str, verify_output: bool = True) -> None:
    """Top-level dispatch: pick encoder + delegate the apply step."""
    encoder_name = diff_dict.get("encoder")
    if encoder_name not in ENCODERS:
        raise ValueError(
            f"Unknown encoder {encoder_name!r} in diff_dict — supported: "
            f"{list(ENCODERS)}"
        )
    encoder = ENCODERS[encoder_name]
    encoder.apply_diff(baseline_path, diff_dict, output_path,
                       verify_output=verify_output)


def verify(current_path: str, expected_merkle_root: str) -> bool:
    """Verify that current_path's content sha256 matches expected_merkle_root."""
    return file_merkle_root(current_path) == expected_merkle_root
