""""""
import os
import sqlite3
import time

import pytest

from titan_hcl.logic.consciousness import ConsciousnessDB

_READ_LOCK_FIRST, _READ_LOCK_LAST = 123, 127


def _held_read_marks(db_path: str) -> list:
    try:
        ino = os.stat(db_path + "-shm").st_ino
    except FileNotFoundError:
        return []
    mypid = str(os.getpid())
    held = []
    with open("/proc/locks") as fh:
        for line in fh:
            f = line.split()
            if len(f) < 8 or f[3] != "READ" or f[4] != mypid:
                continue
            if not f[5].endswith(":" + str(ino)):
                continue
            try:
                start = int(f[6])
            except ValueError:
                continue
            if _READ_LOCK_FIRST <= start <= _READ_LOCK_LAST:
                held.append(start)
    return sorted(held)


def _blocked_write(db, path):
    """"""
    db._writer = None                      # exercise the direct durable path
    db._conn.execute("PRAGMA busy_timeout=100")   # fail fast instead of waiting

    blocker = sqlite3.connect(path, isolation_level=None, timeout=5)
    blocker.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(sqlite3.OperationalError) as exc:
            db.insert_trinity_corrective_event(
                timestamp=time.time(), titan_id="T1", source_part="body",
                side="hi", dominant_dim_idx=1, dominant_dim_value=0.9,
                polarity_at_fire=0.5, polarity_sign=1, duration_ticks=3,
                sigma_multiplier=2.0, lifetime_event_count=1)
        assert "locked" in str(exc.value).lower(), (
            f"did not reproduce the T1 condition, got: {exc.value}")
    finally:
        blocker.rollback()
        blocker.close()


def test_failed_write_then_read_does_not_pin_a_read_mark(tmp_path):
    """THE FALSIFIER — the faithful sequence, and the ordering is everything."""
    path = str(tmp_path / "locked.db")
    db = ConsciousnessDB(path)
    try:
        _blocked_write(db, path)          # transient failure, blocker released

        # Whatever the worker does next — here, its ordinary read path.
        db.recent_trinity_corrective_events(limit=5)

        assert not db._conn.in_transaction, (
            "the connection is STILL inside the transaction the failed write "
            "opened — every subsequent read joins it and can never release"
        )
        assert _held_read_marks(path) == [], (
            "a WAL read-mark is pinned after (failed write -> read). Checkpoint "
            "backfill is now frozen forever and the WAL grows without bound — "
            "exactly what happened to consciousness.db on T1 at 2026-08-13 "
            "07:27:14, reaching 1.82 GB with nBackfill welded at 186/463907."
        )
    finally:
        db.close()


def test_checkpoint_still_works_after_a_failed_write(tmp_path):
    """The OUTCOME that actually matters — an artefact, not a call."""
    from titan_hcl.persistence.wal_checkpoint import checkpoint_wal

    path = str(tmp_path / "ckpt.db")
    db = ConsciousnessDB(path)
    try:
        _blocked_write(db, path)
        db.recent_trinity_corrective_events(limit=5)   # the read that pins it

        res = checkpoint_wal(db._conn, "TRUNCATE",
                             label="[test] post-failed-write",
                             key="test.wal.after_failed_write")
        assert res.complete, (
            "checkpoint could NOT drain the WAL after a failed write — backfill "
            f"is pinned exactly as on T1 (nBackfill stuck at 186/463907): {res}"
        )
    finally:
        db.close()


def test_successful_writes_leave_no_read_mark(tmp_path):
    """Control: the happy path must also leave nothing held."""
    path = str(tmp_path / "ok.db")
    db = ConsciousnessDB(path)
    try:
        db._writer = None
        for i in range(5):
            db.insert_trinity_corrective_event(
                timestamp=time.time(), titan_id="T1", source_part="body",
                side="hi", dominant_dim_idx=i, dominant_dim_value=0.9,
                polarity_at_fire=0.5, polarity_sign=1, duration_ticks=3,
                sigma_multiplier=2.0, lifetime_event_count=i)
        assert _held_read_marks(path) == [], "successful writes pinned a read-mark"
    finally:
        db.close()
