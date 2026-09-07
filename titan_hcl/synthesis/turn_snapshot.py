"""Chat-turn felt-state snapshot + tool-calls extraction — arch / content fields."""
from __future__ import annotations

import hashlib
import json
import logging
import struct
from typing import Any, Iterable

logger = logging.getLogger(__name__)


# Default importance for a fresh chat-turn TX (arch cold-start).
DEFAULT_IMPORTANCE: float = 0.5

# Width of the 132D unified-spirit vector per
# `_phase_c_constants.UNIFIED_SPIRIT_132D_SCHEMA_VERSION` (130 trinity
# + 2 journey). Used to detect a partial/short read.
UNIFIED_SPIRIT_DIM: int = 132


def _hash_132d(values: list[float]) -> str:
    """sha256 hex of the 132 floats serialized as little-endian float32."""
    if len(values) != UNIFIED_SPIRIT_DIM:
        return ""
    try:
        buf = struct.pack(f"<{UNIFIED_SPIRIT_DIM}f", *(float(v) for v in values))
    except (struct.error, TypeError, ValueError):
        return ""
    return hashlib.sha256(buf).hexdigest()


def capture_turn_snapshot(reader_bank: Any = None) -> dict[str, Any]:
    """Build the arch felt-state portion of a chat-turn TX content."""
    out: dict[str, Any] = {
        "neuromods": {},
        "embedding_hash": "",
        "importance": DEFAULT_IMPORTANCE,
    }

    if reader_bank is None:
        try:
            from titan_hcl.api.shm_reader_bank import ShmReaderBank
            reader_bank = ShmReaderBank()
        except Exception as exc:
            # Boot-time race or SHM not yet mapped — degraded snapshot
            # is the spec-correct response (defensive pattern).
            logger.debug(
                "[turn_snapshot] ShmReaderBank unavailable, "
                "shipping empty snapshot: %s", exc)
            return out

    # 1) Neuromodulator levels — 6 modulators per NEUROMOD_NAMES.
    try:
        nm = reader_bank.read_neuromod()
        if nm:
            mods = nm.get("modulators") or {}
            out["neuromods"] = {
                str(name): float(spec.get("level", 0.0))
                for name, spec in mods.items()
                if isinstance(spec, dict)
            }
    except Exception as exc:
        logger.warning(
            "[turn_snapshot] read_neuromod failed: %s — empty neuromods", exc)

    # 2) 132D unified-spirit embedding hash — trinity full_130dt + journey.
    try:
        trinity = reader_bank.read_trinity()
        if trinity:
            full_130 = trinity.get("full_130dt") or []
            journey = trinity.get("journey") or {}
            curvature = float(journey.get("curvature", 0.0))
            density = float(journey.get("density", 0.0))
            vec_132 = list(full_130) + [curvature, density]
            out["embedding_hash"] = _hash_132d(vec_132)
    except Exception as exc:
        logger.warning(
            "[turn_snapshot] read_trinity failed: %s — empty embedding_hash", exc)

    return out


def _safe_json_canonical(obj: Any) -> bytes:
    """Canonical JSON encoding for stable hashing across runs/machines."""
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                          default=str).encode("utf-8")
    except Exception:
        return repr(obj).encode("utf-8", errors="replace")


def extract_tool_calls(tools: Iterable[Any] | None) -> list[dict[str, Any]]:
    """Normalize agno `RunOutput.tools` into the chat-TX shape."""
    if not tools:
        return []
    out: list[dict[str, Any]] = []
    for tx in tools:
        try:
            tool_name = str(getattr(tx, "tool_name", "") or "")
            args = getattr(tx, "tool_args", None)
            args_hash = (hashlib.sha256(_safe_json_canonical(args)).hexdigest()
                         if args is not None else "")
            result = getattr(tx, "result", None)
            result_hash = (hashlib.sha256(
                (result if isinstance(result, (bytes, bytearray))
                 else str(result).encode("utf-8", errors="replace"))
            ).hexdigest() if result is not None else "")
            # ToolCallMetrics typically exposes `time` (seconds float).
            metrics = getattr(tx, "metrics", None)
            latency_ms = 0
            if metrics is not None:
                t = getattr(metrics, "time", None)
                if t is not None:
                    try:
                        latency_ms = int(float(t) * 1000)
                    except (TypeError, ValueError):
                        latency_ms = 0
            exception = bool(getattr(tx, "tool_call_error", False))
            out.append({
                "tool": tool_name,
                "args_hash": args_hash,
                "result_hash": result_hash,
                "latency_ms": latency_ms,
                "exception": exception,
            })
        except Exception as exc:
            # Don't let one bad tool entry kill the chat-TX content.
            logger.warning(
                "[turn_snapshot] extract_tool_calls skipped bad entry: %s", exc)
    return out


__all__ = [
    "capture_turn_snapshot",
    "extract_tool_calls",
    "DEFAULT_IMPORTANCE",
    "UNIFIED_SPIRIT_DIM",
]
