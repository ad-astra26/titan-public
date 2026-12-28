"""His memory is written by a process of its own. When it is down, a backup reads the file itself; before, it
failed, and left behind a thread that knocked at the closed door for ever, one more with each try.
"""
import sqlite3
import threading
import time

from titan_hcl.logic import backup_sqlite_snapshot
from titan_hcl.logic.backup_sqlite_snapshot import snapshot_sqlite_sync


def test_a_backup_reads_the_memory_itself_when_the_writer_is_down(tmp_path, monkeypatch):
    memory = tmp_path / "inner_memory.db"
    db = sqlite3.connect(memory)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE words (word TEXT)")
    db.execute("INSERT INTO words VALUES ('snow')")
    db.commit()                                             # still in the WAL: this connection stays open
    section = {"enabled": True, "mode": "canonical", "db_path": str(memory), "socket_path": str(tmp_path / "nobody.sock"), "journal_dir": str(tmp_path)}
    sections = backup_sqlite_snapshot._iter_persistence_sections
    monkeypatch.setattr(backup_sqlite_snapshot, "_iter_persistence_sections", lambda full=None: sections({"persistence": section}))
    before = threading.active_count()
    snapshot_sqlite_sync(str(memory), str(tmp_path / "copy.db"))
    assert sqlite3.connect(tmp_path / "copy.db").execute("SELECT word FROM words").fetchall() == [("snow",)]
    for _ in range(40):
        if threading.active_count() <= before:
            break
        time.sleep(0.1)
    assert threading.active_count() <= before, [t.name for t in threading.enumerate()]
    db.close()
