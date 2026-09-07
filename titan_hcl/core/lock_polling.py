"""Strict lock-release polling — second-line defense for."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)


DEFAULT_LOCK_FILES: tuple[str, ...] = (
    "data/titan_memory.duckdb",
    "data/inner_memory.db",
    "data/observatory.db",
    "data/run/imw.sock",
    "data/run/observatory_writer.sock",
)


def _fuser_holders(path: Path | str) -> list[int]:
    """Return PIDs holding `path` open according to fuser. Empty list = released."""
    p = Path(path)
    if not p.exists():
        return []
    if shutil.which("fuser") is None:
        # fuser not installed — we can't poll. Caller should fall back to
        # waiting a fixed grace period. Logged at WARNING so deploy notes
        # this gap.
        logger.warning("[lock_polling] fuser command not available; cannot poll %s", p)
        return []
    try:
        # `fuser -v <file>` exits 1 with stderr "No process found" when nothing
        # holds the file. With holders, stdout contains space-separated PIDs.
        rc = subprocess.run(
            ["fuser", str(p)], capture_output=True, text=True, timeout=5,
        )
        # fuser writes PIDs to STDOUT (not stderr) in plain mode
        out = rc.stdout.strip()
        if not out:
            return []
        return [int(x) for x in out.split() if x.isdigit()]
    except (subprocess.TimeoutExpired, ValueError):
        return []
    except Exception as e:
        logger.warning("[lock_polling] fuser failed for %s: %s", p, e)
        return []


def poll_locks_released(
    files: Iterable[str | Path] | None = None,
    *,
    timeout: float = 10.0,
    poll_interval: float = 0.5,
    exclude_pids: Iterable[int] = (),
) -> tuple[bool, dict]:
    """Block until all `files` are released by everyone except `exclude_pids`."""
    if files is None:
        files = DEFAULT_LOCK_FILES
    files = [Path(f) for f in files]
    exclude = set(int(p) for p in exclude_pids)

    deadline = time.monotonic() + timeout
    last_diag: dict = {"polled_files": [str(f) for f in files], "still_held": {}}

    while time.monotonic() < deadline:
        still_held: dict[str, list[int]] = {}
        for f in files:
            holders = [p for p in _fuser_holders(f) if p not in exclude]
            if holders:
                still_held[str(f)] = holders
        last_diag["still_held"] = still_held
        last_diag["checked_at"] = time.time()
        if not still_held:
            last_diag["released"] = True
            return True, last_diag
        time.sleep(poll_interval)

    last_diag["released"] = False
    last_diag["timeout_seconds"] = timeout
    return False, last_diag
