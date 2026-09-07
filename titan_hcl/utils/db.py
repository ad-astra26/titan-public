"""Centralized SQLite connection helper for Titan."""

from __future__ import annotations

import sqlite3

# Default busy timeout in seconds.  Under multi-process contention on a
# 4-vCPU VPS running 2 Titans, 2-3s is routinely insufficient.  10s
# matches the Layer 2 convention established in reasoning.py.
DEFAULT_TIMEOUT = 10.0


def safe_connect(
    db_path: str,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    check_same_thread: bool = True,
    wal: bool = True,
) -> sqlite3.Connection:
    """Open a SQLite connection with WAL + busy_timeout guarantees."""
    conn = sqlite3.connect(db_path, timeout=timeout,
                           check_same_thread=check_same_thread)
    if wal:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    return conn
