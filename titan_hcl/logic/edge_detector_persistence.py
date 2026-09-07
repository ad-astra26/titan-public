"""Shared EdgeDetector persistence helpers."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time

logger = logging.getLogger(__name__)


EDGE_DETECTOR_STATE_PATH = "./data/edge_detector_state.json"


def load_edge_detector_state(path: str = EDGE_DETECTOR_STATE_PATH) -> dict:
    """Read the persisted EdgeDetector state file. Returns {} on any error (fresh state) — fail-open is safe because
    missing state just means the producer will re-emit on first observation post-restart.
    """
    try:
        with open(path) as f:
            data = json.load(f)
        if data.get("schema_version") != 1:
            logger.warning(
                "[EdgeDetectorPersistence] Unknown schema version %s; ignoring",
                data.get("schema_version"))
            return {}
        return data.get("detectors", {}) or {}
    except FileNotFoundError:
        return {}
    except Exception as e:
        logger.warning("[EdgeDetectorPersistence] state load failed: %s", e)
        return {}


def save_edge_detector_state(detectors: dict,
                             path: str = EDGE_DETECTOR_STATE_PATH) -> None:
    """Atomically write EdgeDetector state (tmpfile + os.replace). Best-effort: WARN on failure because silent
    failure would hide a persistence gap.
    """
    def _serialize(det):
        if hasattr(det, "to_dict"):
            return det.to_dict()
        return det  # already a serialized state_dict

    payload = {
        "schema_version": 1,
        "saved_at": time.time(),
        "detectors": {
            name: _serialize(det) for name, det in detectors.items()
            if det is not None and (hasattr(det, "to_dict") or isinstance(det, dict))
        },
    }
    try:
        _dir = os.path.dirname(path) or "."
        if not os.path.isdir(_dir):
            os.makedirs(_dir, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=_dir, prefix="edge_detector_state.", suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)
    except Exception as e:
        logger.warning("[EdgeDetectorPersistence] state save failed: %s", e)
