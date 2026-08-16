"""WAL read-mark invariant for ConsciousnessDB — BUG-CONSCIOUSNESS-WAL-READMARK-PIN-20260816.

**What is proven, and what is not — read this before trusting the file.**

PROVEN `[V]` on live T1 (2026-08-16):
  * The holder: `/proc/locks` shows PID 4426 (`corrective_events_persistence`)
    holding a READ lock on byte 124 of `consciousness.db-shm` = WAL_READ_LOCK(1),
    matching `aReadMark[1]=186` and `nBackfill=186` of 463,907 frames.
  * The mechanism CLASS, reproduced standalone: a live cursor kept alive by a
    retained traceback keeps the read transaction open, and releasing the
    traceback releases the read-mark.

NOT PROVEN `[I]`:
  * That any *current* `ConsciousnessDB` method can produce that state. A probe
    of every read method found no held read-mark, and under CPython refcounting
    a bare `conn.execute(...).fetchall()` releases its temporary cursor exactly
    as `closing()` does — the two are behaviourally equivalent here, and SQLite
    additionally auto-resets a statement when a UDF raises. The `closing()`
    helpers are therefore DEFENSIVE hardening (explicit finalization, no
    reliance on refcount timing), **not** a demonstrated fix for the T1 pin.
    The pin most likely originated in a transient event on 2026-08-13 07:27
    that is not reproducible from the current code.

So this file does NOT pretend to be a falsifier for the fix. It is a
REGRESSION GUARD for the invariant that matters — *an idle ConsciousnessDB
holds no WAL read-mark* — asserted against the kernel's own view
(`/proc/locks`), which is the same evidence that identified PID 4426. If any
future method leaks a read transaction, `test_no_read_mark_held_while_idle`
goes red. Its positive control proves the detector is not blind.
"""
import os
import time

from titan_hcl.logic.consciousness import ConsciousnessDB, EpochRecord

# SQLite unix VFS shm lock bytes: 120=WRITE 121=CKPT 122=RECOVER
# 123..127 = WAL_READ_LOCK(0..4), 128 = dead-man switch (held by every conn).
_READ_LOCK_FIRST, _READ_LOCK_LAST = 123, 127


def _held_read_marks(db_path: str) -> list:
    """WAL read-mark locks THIS process holds on db_path's -shm file."""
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


def _seed(db, n=25):
    for i in range(n):
        db.insert_epoch(EpochRecord(
            epoch_id=i, timestamp=time.time(), block_hash=f"h{i}",
            state_vector=[0.1] * 9, drift_vector=[0.0] * 9,
            trajectory_vector=[0.0] * 9, journey_point=(0.1, 0.2, 0.3),
            curvature=0.0, density=0.0, distillation="", anchored_tx="",
        ))


def test_detector_is_not_blind(tmp_path):
    """POSITIVE CONTROL — a guard that can never fire proves nothing.

    Leak a read transaction the way T1's holder does (an un-exhausted cursor
    kept alive) and assert the detector sees it. If this stops detecting, the
    idle-invariant test below is vacuous and must not be trusted.
    """
    path = str(tmp_path / "control.db")
    db = ConsciousnessDB(path)
    try:
        _seed(db)
        assert _held_read_marks(path) == [], "unexpected mark before the leak"

        cur = db._conn.execute("SELECT * FROM epochs")   # deliberately un-closed
        cur.fetchone()                                    # not exhausted
        assert _held_read_marks(path), (
            "detector is BLIND — it cannot see a deliberately leaked read "
            "transaction, so test_no_read_mark_held_while_idle proves nothing"
        )

        cur.close()
        assert _held_read_marks(path) == [], "mark not released after close()"
    finally:
        db.close()


def test_no_read_mark_held_while_idle(tmp_path):
    """THE INVARIANT: after exercising every read path, nothing is pinned.

    This is what actually went wrong on T1 — not a specific line of code, but
    the *state* of holding a read-mark while idle. Any future method that
    leaks a read transaction fails here, whatever the mechanism.
    """
    path = str(tmp_path / "idle.db")
    db = ConsciousnessDB(path)
    try:
        _seed(db)
        db.get_epoch_count()
        db.get_recent_epochs(10)
        db.get_all_journey_points()
        db.get_recent_journey_points(10)
        db.recent_trinity_corrective_events(limit=5)
        db.recent_trinity_journey_gifts(limit=5)
        db.insert_trinity_corrective_event(
            timestamp=time.time(), titan_id="t", source_part="body", side="hi",
            dominant_dim_idx=1, dominant_dim_value=0.9, polarity_at_fire=0.5,
            polarity_sign=1, duration_ticks=3, sigma_multiplier=2.0,
            lifetime_event_count=1)
        db.update_corrective_nudge_fields(
            source_part="body", side="hi", dominant_dim_idx=1, nudge_value=0.1,
            nudge_intensity=0.2, nudge_ts=time.time())

        assert _held_read_marks(path) == [], (
            "ConsciousnessDB holds a WAL read-mark while idle — checkpoint "
            "backfill will freeze at that frame and the WAL will grow without "
            "bound (T1: 1.82 GB, +118 MB/day, nBackfill stuck at 186)"
        )
    finally:
        db.close()


def test_read_helpers_finalize_their_statement(tmp_path):
    """`_read_all`/`_read_one` must not leave a statement open on return.

    `_read_one` is the interesting one: it reads a single row from a
    multi-row query, so the statement is NOT exhausted and only explicit
    finalization ends the read transaction.
    """
    path = str(tmp_path / "helpers.db")
    db = ConsciousnessDB(path)
    try:
        _seed(db)
        rows = db._read_all("SELECT epoch_id FROM epochs")
        assert len(rows) == 25
        assert _held_read_marks(path) == [], "_read_all left a statement open"

        row = db._read_one("SELECT epoch_id FROM epochs ORDER BY epoch_id")
        assert row is not None
        assert _held_read_marks(path) == [], (
            "_read_one left an un-exhausted statement open — the read "
            "transaction is still live and pins a WAL read-mark"
        )
    finally:
        db.close()
