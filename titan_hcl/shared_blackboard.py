"""titan_hcl/shared_blackboard.py — Latest-Value State Store."""
import logging
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)


class SharedBlackboard:
    """Latest-value state store for high-frequency state propagation."""

    def __init__(self):
        self._data: dict[str, dict] = {}
        self._timestamps: dict[str, float] = {}
        self._lock = threading.RLock()
        self._write_count: int = 0
        self._read_count: int = 0

    def write(self, key: str, value: dict) -> None:
        """Write latest state. O(1), never blocks producers."""
        with self._lock:
            self._data[key] = value
            self._timestamps[key] = time.time()
            self._write_count += 1

    def read(self, key: str) -> tuple[Optional[dict], float]:
        """Read latest state + timestamp. O(1), never blocks."""
        with self._lock:
            self._read_count += 1
            return self._data.get(key), self._timestamps.get(key, 0.0)

    def read_if_newer(self, key: str, since: float) -> Optional[dict]:
        """Read only if updated since given timestamp. Returns None if stale."""
        with self._lock:
            ts = self._timestamps.get(key, 0.0)
            if ts > since:
                self._read_count += 1
                return self._data.get(key)
            return None

    def read_all(self) -> dict[str, dict]:
        """Read all current state (snapshot)."""
        with self._lock:
            self._read_count += 1
            return dict(self._data)

    def keys(self) -> list[str]:
        """List all stored keys."""
        with self._lock:
            return list(self._data.keys())

    @property
    def stats(self) -> dict:
        with self._lock:
            return {
                "keys": list(self._data.keys()),
                "key_count": len(self._data),
                "writes": self._write_count,
                "reads": self._read_count,
            }
