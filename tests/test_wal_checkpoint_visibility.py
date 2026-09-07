""""""
import sqlite3

import pytest

from titan_hcl.persistence.wal_checkpoint import (
    CheckpointResult,
    WalCheckpointIncomplete,
    checkpoint_wal,
)
from titan_hcl.utils.silent_swallow import SILENT_SWALLOW_COUNTERS

_ROW_PAD = "x" * 400


def _make_wal_db(path, rows=2000):
    """A WAL-mode db with enough frames that a checkpoint has real work to do."""
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")  # we drive checkpoints explicitly
    conn.execute("PRAGMA busy_timeout=100")      # keep the test fast when blocked
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, blob TEXT)")
    conn.commit()
    conn.executemany(
        "INSERT INTO t (blob) VALUES (?)", [(_ROW_PAD,) for _ in range(rows)]
    )
    conn.commit()
    return conn


def _pin_reader(path):
    """Hold an OPEN read transaction — reproduces the live PID-4426 pin."""
    reader = sqlite3.connect(str(path), isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM t").fetchone()
    return reader


def test_unblocked_checkpoint_reports_complete(tmp_path):
    """Baseline: with no reader pinning the WAL, the checkpoint completes."""
    db = tmp_path / "clean.db"
    conn = _make_wal_db(db)
    try:
        res = checkpoint_wal(conn, "TRUNCATE", label="[test] clean",
                             key="test.wal.clean")
        assert isinstance(res, CheckpointResult)
        assert res.complete is True, f"expected a complete checkpoint, got {res}"
        assert res.busy is False
    finally:
        conn.close()


def test_pinned_reader_makes_checkpoint_report_incomplete(tmp_path):
    """THE FALSIFIER: a pinned read-mark must produce a NOT-complete result."""
    db = tmp_path / "pinned.db"
    conn = _make_wal_db(db)
    reader = _pin_reader(db)
    try:
        # Grow the WAL past the reader's read-mark so backfill is genuinely blocked.
        conn.executemany(
            "INSERT INTO t (blob) VALUES (?)", [(_ROW_PAD,) for _ in range(2000)]
        )
        conn.commit()

        res = checkpoint_wal(conn, "TRUNCATE", label="[test] pinned",
                             key="test.wal.pinned")

        assert res.complete is False, (
            "a checkpoint blocked by a pinned reader reported success — this is "
            f"the exact false green the bug rode in on: {res}"
        )
    finally:
        reader.close()
        conn.close()


def test_passive_checkpoint_partial_backfill_is_not_complete(tmp_path):
    """"""
    db = tmp_path / "passive.db"
    conn = _make_wal_db(db)
    reader = _pin_reader(db)
    try:
        conn.executemany(
            "INSERT INTO t (blob) VALUES (?)", [(_ROW_PAD,) for _ in range(2000)]
        )
        conn.commit()

        res = checkpoint_wal(conn, "PASSIVE", label="[test] passive",
                             key="test.wal.passive")

        # The precise live shape: NOT busy, yet backfill is pinned short.
        assert res.busy is False, (
            f"expected the T1 shape (busy=0 with partial backfill), got {res}"
        )
        assert res.checkpointed < res.wal_pages, (
            f"reader did not pin the WAL — test cannot prove anything: {res}"
        )
        assert res.complete is False, (
            "busy=0 with partial backfill was reported COMPLETE — this is the "
            f"exact false green that let consciousness.db-wal reach 1.82 GB: {res}"
        )
    finally:
        reader.close()
        conn.close()


def test_blocked_checkpoint_is_surfaced_to_the_warning_monitor(tmp_path):
    """A blocked checkpoint must be COUNTED, not swallowed."""
    db = tmp_path / "counted.db"
    key = "test.wal.counted"
    SILENT_SWALLOW_COUNTERS.pop(key, None)

    conn = _make_wal_db(db)
    reader = _pin_reader(db)
    try:
        conn.executemany(
            "INSERT INTO t (blob) VALUES (?)", [(_ROW_PAD,) for _ in range(2000)]
        )
        conn.commit()

        checkpoint_wal(conn, "TRUNCATE", label="[test] counted", key=key)

        assert key in SILENT_SWALLOW_COUNTERS, (
            "blocked checkpoint was not recorded — it would be invisible on the "
            "warning monitor, exactly as it was on T1"
        )
        entry = SILENT_SWALLOW_COUNTERS[key]
        assert entry["count"] >= 1
        assert WalCheckpointIncomplete.__name__ in entry["exc_types"], (
            f"expected a WalCheckpointIncomplete record, got {dict(entry['exc_types'])}"
        )
    finally:
        reader.close()
        conn.close()
        SILENT_SWALLOW_COUNTERS.pop(key, None)


def test_rejects_unknown_mode(tmp_path):
    """Fail closed: an unrecognised mode is a programming error, not a no-op."""
    db = tmp_path / "mode.db"
    conn = _make_wal_db(db, rows=10)
    try:
        with pytest.raises(ValueError):
            checkpoint_wal(conn, "SOMETIMES", label="[test] bad mode",
                           key="test.wal.badmode")
    finally:
        conn.close()
