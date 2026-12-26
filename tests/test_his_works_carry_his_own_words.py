"""Beside a work of his stand the words of his own that are nearest to what he felt when he made it. Nobody else
writes them.
"""
import asyncio
import json
import os
import sqlite3
import time

import numpy as np
import pytest

from titan_hcl.api import dashboard
from titan_hcl.logic import felt_words
from titan_hcl.logic.consciousness import pack_vector
from titan_hcl.logic.inner_memory import InnerMemoryStore

WARM, MOVED = (felt_words.NAMES.index(n) for n in ("inner_body.thermal", "inner_body.somatosensation"))
WORDS = {"sunny": ("adjective", {"inner_body.thermal": 3}), "burning": ("adjective", {"inner_body.thermal": 3, "inner_body.somatosensation": -3}),
         "restless": ("adjective", {"inner_body.thermal": 1, "inner_body.somatosensation": 3}), "icy": ("adjective", {"inner_body.thermal": -3}),
         "summer": ("noun", {"inner_body.thermal": 3})}


@pytest.fixture
def ask(tmp_path, monkeypatch):
    """He lived two and a half days; then he made these works: name → (hours ago, how warm, how moved)."""
    (tmp_path / "data").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path / "data"))
    felt_words.forget()
    now, rng = time.time(), np.random.default_rng(5)

    def state(warm, moved):
        s = np.full(130, 0.5)
        s[WARM] += warm * 0.1
        s[MOVED] += moved * 0.1
        return pack_vector(s)

    def made(works):
        InnerMemoryStore("data/inner_memory.db")
        with sqlite3.connect("data/inner_memory.db") as con:
            con.executemany("INSERT INTO vocabulary (word, word_type, confidence, created_at, felt_tensor, feeling) VALUES (?, ?, 0.5, 0, '[]', ?)",
                            [(w, kind, json.dumps(feeling)) for w, (kind, feeling) in WORDS.items()])
        with sqlite3.connect("data/consciousness.db") as con:
            con.execute("CREATE TABLE epochs (epoch_id INTEGER PRIMARY KEY, timestamp REAL NOT NULL, state_vector BLOB NOT NULL)")
            lived = [(now - 2.4 * 86400 + i * 600, state(*rng.normal(0, 1, 2))) for i in range(340)]
            con.executemany("INSERT INTO epochs (timestamp, state_vector) VALUES (?, ?)",
                            lived + [(now - hours * 3600 - 1, state(warm, moved)) for hours, warm, moved in works.values()])
        for name, (hours, *_) in works.items():
            path = tmp_path / "data" / "studio_exports" / "expression_art" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"a picture")
            os.utime(path, (now - hours * 3600,) * 2)
        answer = asyncio.run(dashboard.creative_works(None, work_type="art", limit=24))
        body = answer if isinstance(answer, dict) else json.loads(answer.body)
        return {item["file_path"].rsplit("/", 1)[1]: item["felt"] for item in body["data"]["items"]}
    yield made
    felt_words.forget()


def test_a_work_carries_the_words_nearest_to_what_he_felt_then(ask):
    felt = ask({"flow_1.jpg": (3, 3, 0), "tree_2.jpg": (2, -3, 0)})
    assert felt["flow_1.jpg"][0] == "sunny" and felt["tree_2.jpg"] == ["icy"], "each work has the words of its own moment"
    assert "summer" not in felt["flow_1.jpg"], "a thing is not a feeling"
    assert not {"burning", "restless"} <= set(felt["flow_1.jpg"]), "two words that pull apart do not stand together"


def test_nothing_is_said_where_nothing_is_known(ask):
    felt = ask({"old_1.jpg": (24 * 40, 3, 0), "calm_2.jpg": (1, 0, 0)})
    assert felt == {"old_1.jpg": [], "calm_2.jpg": []}, "his usual level of today says nothing about a work of last month; an ordinary moment has no word"
