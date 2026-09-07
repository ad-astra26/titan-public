""""""

import logging
import threading
import time
from collections import defaultdict
from typing import Optional

logger = logging.getLogger(__name__)

# Global registry — one entry per (key) call site.
# Read by warning_monitor_worker via get_swallow_state().
# Thread-safe via _LOCK; read-mostly so contention should be negligible.
SILENT_SWALLOW_COUNTERS: dict[str, dict] = defaultdict(lambda: {
    "count": 0,
    "first_seen_ts": 0.0,
    "last_seen_ts": 0.0,
    "last_msg": "",
    "exc_types": defaultdict(int),
})

_LOCK = threading.Lock()


def swallow_warn(prefix: str, exc: BaseException, *,
                 key: Optional[str] = None,
                 throttle: int = 100,
                 first_warn_exc_info: bool = True,
                 _logger: Optional[logging.Logger] = None) -> None:
    """Record a swallowed exception per Pattern C."""
    k = key or prefix
    now = time.time()
    msg_str = f"{type(exc).__name__}: {exc}"

    with _LOCK:
        entry = SILENT_SWALLOW_COUNTERS[k]
        entry["count"] += 1
        if entry["first_seen_ts"] == 0.0:
            entry["first_seen_ts"] = now
        entry["last_seen_ts"] = now
        entry["last_msg"] = msg_str
        entry["exc_types"][type(exc).__name__] += 1
        count = entry["count"]

    log = _logger or logger
    is_first = count == 1
    is_throttled = count > 1 and (count % throttle == 0)

    if is_first or is_throttled:
        log.warning(
            "%s — %s (count=%d, key=%s, throttle=%d). "
            "See arch_map silent-swallows --runtime + warning_monitor.",
            prefix, msg_str, count, k, throttle,
            exc_info=first_warn_exc_info,
        )


def get_swallow_state() -> dict:
    """Snapshot of SILENT_SWALLOW_COUNTERS for warning_monitor + arch_map."""
    with _LOCK:
        return {
            k: {
                "count": v["count"],
                "first_seen_ts": v["first_seen_ts"],
                "last_seen_ts": v["last_seen_ts"],
                "last_msg": v["last_msg"],
                "exc_types": dict(v["exc_types"]),
            }
            for k, v in SILENT_SWALLOW_COUNTERS.items()
        }


def reset_swallow_state() -> None:
    """Test-only — reset registry. Production code never calls this."""
    with _LOCK:
        SILENT_SWALLOW_COUNTERS.clear()
