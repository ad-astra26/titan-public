"""`sqlite3.connect(path)` makes an empty database where there is none. The API only reads: its vocabulary thread
left an empty `inner_memory.db` in every folder it was started in, and a new Titan's memory began as an empty
file made by his web page.
"""
import re
import sqlite3
from pathlib import Path

import pytest

from titan_hcl.api import dashboard

API = Path(dashboard.__file__).parent


def test_every_database_the_api_opens_is_opened_for_reading():
    found = [f"{p.name}: {m[0][:90]}" for p in sorted(API.glob("*.py")) for m in re.finditer(r"^(?!\s*#).*sqlite3\.connect\((?:[^()]|\([^()]*\))*\)", p.read_text(), re.M)
             if "mode=ro" not in m[0]]
    assert not found, found


def test_no_words_yet_is_an_empty_list_and_no_file(tmp_path, monkeypatch):
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path))
    assert dashboard._build_vocabulary_snapshot_sync() == {"words": [], "total": 0, "grounded": 0}
    assert not list(tmp_path.iterdir())


def test_his_words_are_read(tmp_path, monkeypatch):
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path))
    from titan_hcl.core.shadow_data_dir import resolve_data_path
    path = Path(resolve_data_path("data/inner_memory.db"))
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE vocabulary (word, word_type, confidence, felt_tensor, hormone_pattern, times_encountered, times_produced, learning_phase, "
                "sensory_context, created_at, last_encountered, meaning_contexts, cross_modal_conf)")
    con.execute("INSERT INTO vocabulary (word, word_type, confidence, times_encountered, times_produced, learning_phase) VALUES ('sky', 'noun', 0.7, 3, 1, 'grounded')")
    con.commit()
    said = dashboard._build_vocabulary_snapshot_sync()
    con.close()
    assert [w["word"] for w in said["words"]] == ["sky"]
    with pytest.raises(sqlite3.OperationalError):
        sqlite3.connect(f"file:{tmp_path}/none.db?mode=ro", uri=True).execute("SELECT 1 FROM sqlite_master")
