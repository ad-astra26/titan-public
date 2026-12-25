"""He says a word he does not have yet: while it is kept, everybody else can still write to his database."""
import sqlite3

import titan_hcl.persistence as persistence
from titan_hcl.logic.inner_memory import InnerMemoryStore
from titan_hcl.logic.language_pipeline import update_vocabulary_after_speak


class Writer:
    """Writes the way the writer process does: on a connection of its own. A lock is an error at once, not after 30
    s.
    """

    def __init__(self, path):
        self.path, self.locked = path, []

    def write(self, sql, params=(), *, table, **_):
        con = sqlite3.connect(self.path, timeout=0.05)
        try:
            con.execute(sql, params)
            con.commit()
        except sqlite3.OperationalError as e:
            self.locked.append((params[-1], str(e)))
        finally:
            con.close()


def test_a_new_word_before_a_known_one_leaves_the_database_free(tmp_path, monkeypatch):
    path = str(tmp_path / "inner_memory.db")
    store = InnerMemoryStore(db_path=path)
    for word in ("quiet", "glow"):
        store.store_word(word, "adjective", felt_tensor=[0.5] * 130)
    con = sqlite3.connect(path)
    before = dict(con.execute("SELECT word, times_produced FROM vocabulary"))
    writer = Writer(path)
    monkeypatch.setattr(persistence, "get_client", lambda *a, **k: writer)

    changed, words = update_vocabulary_after_speak(path, None, "I feel quiet so I want to glow")

    assert writer.locked == []
    after = dict(con.execute("SELECT word, times_produced FROM vocabulary"))
    assert after["quiet"] == before["quiet"] + 1 and after["glow"] == before["glow"] + 1  # known words are counted
    assert after["feel"] == after["want"] == 1                                             # new words are kept
    assert changed == len(words) and {"feel", "quiet", "want", "glow"} <= set(words)
