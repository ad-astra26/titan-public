"""The single sanctioned path for issuing a SQLite WAL checkpoint."""
from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from typing import Optional

from titan_hcl.utils.silent_swallow import swallow_warn

logger = logging.getLogger(__name__)

# SQLite's four documented checkpoint modes. Anything else is a programming
# error: SQLite would raise, but we fail closed *before* touching the db so the
# mistake surfaces at the call site rather than as a swallowed pragma error.
VALID_MODES = ("PASSIVE", "FULL", "RESTART", "TRUNCATE")


class WalCheckpointIncomplete(RuntimeError):
    """A checkpoint returned without moving the whole WAL back into the db."""


@dataclass(frozen=True)
class CheckpointResult:
    """The parsed return row of ``PRAGMA wal_checkpoint``."""

    mode: str
    busy: bool
    wal_pages: int
    checkpointed: int
    error: Optional[str] = None

    @property
    def complete(self) -> bool:
        """True only when the entire WAL was moved back into the database."""
        if self.error is not None or self.busy:
            return False
        if self.wal_pages < 0 or self.checkpointed < 0:
            return False
        return self.checkpointed >= self.wal_pages

    def __str__(self) -> str:  # pragma: no cover - diagnostic sugar
        if self.error is not None:
            return f"{self.mode}: error={self.error}"
        return (f"{self.mode}: busy={int(self.busy)} wal_pages={self.wal_pages} "
                f"checkpointed={self.checkpointed}")


def checkpoint_wal(
    conn: sqlite3.Connection,
    mode: str = "TRUNCATE",
    *,
    label: str,
    key: Optional[str] = None,
    throttle: int = 100,
) -> CheckpointResult:
    """Checkpoint ``conn``'s WAL and REPORT the outcome."""
    normalized = mode.strip().upper()
    if normalized not in VALID_MODES:
        raise ValueError(
            f"{label}: unknown wal_checkpoint mode {mode!r}; "
            f"expected one of {', '.join(VALID_MODES)}"
        )

    try:
        row = conn.execute(f"PRAGMA wal_checkpoint({normalized})").fetchone()
    except sqlite3.Error as exc:
        result = CheckpointResult(normalized, True, -1, -1, error=repr(exc))
        swallow_warn(f"{label} wal_checkpoint({normalized}) raised", exc,
                     key=key or label, throttle=throttle)
        return result

    if not row or len(row) < 3:
        # No SQLite version we run returns a short row; treat it as a failure
        # rather than assuming success (fail closed).
        result = CheckpointResult(normalized, True, -1, -1,
                                  error=f"malformed return row {row!r}")
        swallow_warn(
            f"{label} wal_checkpoint({normalized}) returned a malformed row",
            WalCheckpointIncomplete(str(result)),
            key=key or label, throttle=throttle)
        return result

    result = CheckpointResult(normalized, bool(row[0]), int(row[1]), int(row[2]))

    if not result.complete:
        pinned = (not result.busy
                  and result.wal_pages > 0
                  and result.checkpointed < result.wal_pages)
        detail = (
            " — backfill is PINNED by an open read transaction on another "
            "connection (check `sudo grep -F \":$(stat -c%i <db>-shm)\" "
            "/proc/locks` for a READ lock on bytes 123..127)"
        ) if pinned else ""
        swallow_warn(
            f"{label} wal_checkpoint({normalized}) did not complete{detail}",
            WalCheckpointIncomplete(str(result)),
            key=key or label, throttle=throttle)

    return result
