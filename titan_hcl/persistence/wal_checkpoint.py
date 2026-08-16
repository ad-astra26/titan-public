"""The single sanctioned path for issuing a SQLite WAL checkpoint.

**Why this module exists (RULE 0 — change the shape so the defect cannot exist).**

`PRAGMA wal_checkpoint` does **not** raise when it fails. It reports the outcome
in its **return row** ``(busy, wal_pages, checkpointed)``:

* ``busy``        — 1 if the checkpoint could not get the locks it needed.
* ``wal_pages``   — frames currently in the WAL.
* ``checkpointed``— frames actually moved back into the main database.

Every historical call site in this repo wrapped the pragma in
``except sqlite3.Error`` (or a bare ``except: pass``) and discarded that row.
An ``except`` clause cannot observe a failure that is never raised, so a
checkpoint that moved **zero** frames was indistinguishable from a healthy one.

That is precisely how ``BUG-CONSCIOUSNESS-WAL-READMARK-PIN-20260816`` hid for
three days on mainnet T1: ``corrective_events_persistence`` leaked an open read
transaction, pinning WAL read-mark slot 1 at frame 186, so backfill froze at
186 of 463,907 frames while the periodic ``TRUNCATE`` ran every 300s and
reported nothing. ``consciousness.db-wal`` reached 1.82 GB (+118 MB/day) on a
root filesystem at 97%.

**The invariant this module enforces:** a checkpoint that did not complete is
always *reported* — counted through :func:`swallow_warn` so the warning monitor
groups it, and returned to the caller as a :class:`CheckpointResult` it can act
on. Callers may still choose to continue (a checkpoint is best-effort and must
never break a write path), but they can no longer do so *blindly*.

Guarded by ``tests/test_wal_checkpoint_visibility.py``.
"""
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
    """A checkpoint returned without moving the whole WAL back into the db.

    Carried through ``swallow_warn`` so an incomplete checkpoint lands on the
    warning monitor under a stable key instead of vanishing.
    """


@dataclass(frozen=True)
class CheckpointResult:
    """The parsed return row of ``PRAGMA wal_checkpoint``.

    ``wal_pages``/``checkpointed`` are ``-1`` when SQLite could not run the
    checkpoint at all (it returns ``(1, -1, -1)`` in that case), and also when
    the pragma itself raised.
    """

    mode: str
    busy: bool
    wal_pages: int
    checkpointed: int
    error: Optional[str] = None

    @property
    def complete(self) -> bool:
        """True only when the entire WAL was moved back into the database.

        Deliberately strict: ``busy == 0`` alone is NOT success. On T1 the live
        probe returned ``(0, 463900, 186)`` — not busy, and yet 463,714 frames
        short. Treating ``busy == 0`` as "fine" is the false green itself.
        """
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
    """Checkpoint ``conn``'s WAL and REPORT the outcome.

    Args:
        conn: the connection whose WAL to checkpoint.
        mode: one of :data:`VALID_MODES`.
        label: human log prefix, e.g. ``"[imw] periodic"``. Names the call site.
        key: stable warning-monitor grouping key (defaults to ``label``).
        throttle: after the first WARNING, emit every Nth occurrence.

    Returns:
        A :class:`CheckpointResult`. Never raises on checkpoint failure — a
        checkpoint is best-effort and must never break a write path — but an
        incomplete result is always counted and logged.

    Raises:
        ValueError: if ``mode`` is not a documented SQLite checkpoint mode.
    """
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
