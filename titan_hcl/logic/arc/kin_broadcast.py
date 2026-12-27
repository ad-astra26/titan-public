"""titan_hcl/logic/arc/kin_broadcast.py — cross-Titan ARC goal broadcast."""
from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import requests

from titan_hcl.params import get_params

logger = logging.getLogger(__name__)

BROADCAST_TIMEOUT_SECONDS = 5.0


def broadcast_goal(
    game_id: str,
    grid: np.ndarray,
    source_titan_id: str,
    captured_at_utc: Optional[str] = None,
) -> dict:
    """POST goal grid to the Titans he knows. Self-receive is filtered on the receiver side (by source_titan_id
    match). Returns a per-URL result dict.
    """
    payload = {
        "game_id": game_id,
        "grid": grid.astype(int).tolist(),
        "shape": list(grid.shape),
        "source_titan_id": source_titan_id,
        "captured_at_utc": captured_at_utc or time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    results = {}
    kin = [str(a).rstrip("/") for a in (get_params("kin") or {}).get("addresses") or [] if a]
    for url in kin:
        try:
            r = requests.post(
                f"{url}/v4/arc/goal-ingest",
                json=payload,
                timeout=BROADCAST_TIMEOUT_SECONDS,
            )
            results[url] = {"status": r.status_code, "ok": r.status_code == 200}
        except Exception as e:
            results[url] = {"status": "error", "error": type(e).__name__}
    accepted = sum(1 for r in results.values() if r.get("ok"))
    logger.info(
        "[KinBroadcast] goal(%s) broadcast from %s: %d/%d kin accepted",
        game_id, source_titan_id, accepted, len(kin),
    )
    return results
