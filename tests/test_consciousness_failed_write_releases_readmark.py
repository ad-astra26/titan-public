"""THE falsifier for BUG-CONSCIOUSNESS-WAL-READMARK-PIN-20260816 root cause.

Verified chain on live T1 (2026-08-16), all `[V]`:

    2026-08-13T07:27:14  [CorrectiveEventsPersistence] EXTREME insert failed:
                         database is locked
    consciousness.db mtime frozen at 07:27:18  — four seconds later
    aReadMark[1] = 186, nBackfill = 186 of 463,907, WAL 1.82 GB and growing
    PID 4426 holds a READ lock on shm byte 124 = WAL_READ_LOCK(1)
    py-spy locals on 4426: db_skipped == 1  — exactly ONE failed DB op, ever

The mechanism, in `ConsciousnessDB._route_write`:

    self._conn.execute(sql, params)   # sqlite3 auto-BEGINs before DML;
                                      # in WAL mode that takes a READ-MARK first,
                                      # then goes for the write lock -> "database
                                      # is locked" raises here
    self._conn.commit()               # never reached — and NOTHING rolls back

The implicit transaction is left OPEN on the long-lived connection, so its
read-mark is held forever. SQLite can never backfill past the oldest held
read-mark, so checkpointing dies permanently and the WAL grows without bound.
One transient lock contention permanently disabled checkpointing on mainnet.

A single failed write must not be able to do that. These tests fail if a write
error ever again leaves a transaction open.
"""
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
    """Force the exact T1 failure: a write that hits 'database is locked'.

    A second connection holds an EXCLUSIVE transaction, so our INSERT takes its
    read-mark and then fails to get the write lock — the 2026-08-13 07:27:14
    condition, reproduced.
    """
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
        blocker.rollback()   # contention was TRANSIENT on T1 too
        blocker.close()


def test_failed_write_then_read_does_not_pin_a_read_mark(tmp_path):
    """THE FALSIFIER — the faithful sequence, and the ordering is everything.

    Checking straight after the failed write is NOT enough: SQLite releases
    that read-mark when the blocker goes away, so a test that stops there
    passes even with the bug present (mine did, first time round).

    The pin needs the NEXT READ. `sqlite3` leaves `in_transaction == True`
    after the failed write, so the following SELECT opens its read transaction
    *inside* that never-committed transaction — and nothing ever commits or
    rolls back, so the read-mark is held forever. That is the T1 state: the
    contention at 07:27:14 was transient; the pin it created was not.
    """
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
    """The OUTCOME that actually matters — an artefact, not a call.

    A pinned read-mark is only harmful because it kills checkpointing. Assert
    the real consequence directly: after a failed write, a checkpoint must
    still be able to drain the WAL completely.
    """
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
