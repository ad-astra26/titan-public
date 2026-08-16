"""Falsifier: `event_log` must be bounded.

It was append-only with NO retention and reached 12,418,808 rows / ~4.3 GB on
T1 — 94% of observatory.db, the single largest reclaimable item on a box at
93% disk (2026-08-16). Every reader takes only the newest rows
(`ORDER BY ts DESC LIMIT ...`), so the tail was pure dead weight.
"""
import sqlite3

import pytest

from titan_hcl.utils.observatory_db import ObservatoryDB


@pytest.fixture
def db(tmp_path):
    d = ObservatoryDB(str(tmp_path / "obs.db"))
    return d


def _seed(db, n):
    conn = sqlite3.connect(db._db_path)
    conn.executemany(
        "INSERT INTO event_log (ts, event_type, summary, details) VALUES (?,?,?,?)",
        [(1_700_000_000 + i, "t", f"s{i}", "{}") for i in range(n)],
    )
    conn.commit()
    conn.close()


def _count(db):
    conn = sqlite3.connect(db._db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM event_log").fetchone()[0]
    finally:
        conn.close()


def test_prune_bounds_the_table(db):
    _seed(db, 500)
    assert _count(db) == 500
    deleted = db.prune_event_log(keep_rows=100)
    assert deleted == 400, deleted
    assert _count(db) == 100


def test_prune_keeps_the_NEWEST_rows(db):
    """The half that matters: readers show newest-first, so keeping the wrong
    end would silently blank every surface while the row count looked fine."""
    _seed(db, 300)
    db.prune_event_log(keep_rows=50)
    conn = sqlite3.connect(db._db_path)
    try:
        rows = conn.execute(
            "SELECT summary FROM event_log ORDER BY ts DESC LIMIT 3").fetchall()
    finally:
        conn.close()
    assert [r[0] for r in rows] == ["s299", "s298", "s297"], rows


def test_prune_is_a_noop_below_the_threshold(db):
    _seed(db, 10)
    assert db.prune_event_log(keep_rows=100) == 0
    assert _count(db) == 10


def test_prune_on_empty_table_is_safe(db):
    assert db.prune_event_log(keep_rows=100) == 0
