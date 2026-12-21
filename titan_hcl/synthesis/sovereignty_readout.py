"""Rolling sovereignty read-out ( P3)."""
from __future__ import annotations

import json
import os
import time

__all__ = [
    "read_rolling_sovereignty",
    "rolling_sovereignty_bp",
    "SNAPSHOT_REL_PATH",
    "SOVEREIGNTY_BP_SCALE",
]

# Snapshot location, relative to the process CWD (repo root for every worker).
SNAPSHOT_REL_PATH = os.path.join("data", "synthesis_metrics_snapshot.json")

# On-chain scale: S ∈ [0,1] → 0..10000 basis points (the ZK-vault commit takes a
# bounded int bp; this is the SAME wire the legacy composite used — only the
# value SOURCE changes, so the instruction bytes are layout-identical).
SOVEREIGNTY_BP_SCALE = 10000


def read_rolling_sovereignty(data_dir: str = ".") -> dict:
    """Return `{window, replies, s, e, v, trend, as_of, age_s, stale}` from the synthesis metrics snapshot. Never
    raises (observation-only).
    """
    zero = {"window": "7d", "replies": 0, "s": 0.0, "e": 0.0, "v": 0.0,
            "trend": 0.0, "as_of": None, "age_s": None, "stale": False}
    path = os.path.join(data_dir, SNAPSHOT_REL_PATH)
    try:
        with open(path, "r", encoding="utf-8") as f:
            snap = json.load(f)
    except Exception:
        return zero
    sov = snap.get("sovereignty") or {}
    windows = sov.get("windows") or {}
    now = time.time()
    for w in ("7d", "24h"):
        win = windows.get(w)
        if isinstance(win, dict) and int(win.get("replies", 0) or 0) > 0:
            return {
                "window": w,
                "replies": int(win.get("replies", 0) or 0),
                "s": _f(win.get("sovereignty")),
                "e": _f(win.get("e")),
                "v": _f(win.get("v")),
                "trend": _f(win.get("trend")),
                "as_of": now, "age_s": 0.0, "stale": False,
            }
    last = sov.get("last_known")
    if (isinstance(last, dict) and int(last.get("replies", 0) or 0) > 0
            and last.get("sovereignty") is not None):
        as_of = _f(last.get("as_of"))
        return {
            "window": str(last.get("window") or "7d"),
            "replies": int(last.get("replies", 0) or 0),
            "s": _f(last.get("sovereignty")),
            "e": _f(last.get("e")),
            "v": _f(last.get("v")),
            "trend": 0.0,
            "as_of": as_of, "age_s": max(0.0, now - as_of), "stale": True,
        }
    return zero


def rolling_sovereignty_bp(data_dir: str = ".") -> int:
    """The rolling S as on-chain basis points (0..10000) — the ONE value the meditation ZK-vault anchor + backup
    persistence commit. Clamped defensively (the chain instruction takes a bounded int).
    """
    s = read_rolling_sovereignty(data_dir).get("s", 0.0)
    bp = int(round(_f(s) * SOVEREIGNTY_BP_SCALE))
    if bp < 0:
        return 0
    if bp > SOVEREIGNTY_BP_SCALE:
        return SOVEREIGNTY_BP_SCALE
    return bp


def _f(x) -> float:
    try:
        return float(x) if x is not None else 0.0
    except (TypeError, ValueError):
        return 0.0
