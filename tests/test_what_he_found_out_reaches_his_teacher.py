"""New words from his research come first in the next lesson, and every pattern he has learned gets its turn."""
from __future__ import annotations

import queue
import random
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from titan_hcl import bus
from titan_hcl.logic import language_teacher
from titan_hcl.logic.grammar_patterns import GrammarPatternLibrary
from titan_hcl.logic.inner_memory import InnerMemoryStore
from titan_hcl.modules import language_worker

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def running(tmp_path, monkeypatch):
    """His language worker's own loop, on a memory of its own that knows one word."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    db = tmp_path / "data" / "inner_memory.db"
    InnerMemoryStore(str(db))
    con = sqlite3.connect(db)
    con.execute("INSERT INTO vocabulary (word, word_type, confidence, created_at) VALUES ('light', 'noun', 0.9, 1.0)")
    con.commit()
    con.close()
    teachers = []
    real = language_teacher.LanguageTeacher.__init__
    monkeypatch.setattr(language_teacher.LanguageTeacher, "__init__",
                        lambda self, *a, **k: (real(self, *a, **k), teachers.append(self))[0])
    inbox, sent = queue.Queue(), queue.Queue()
    loop = threading.Thread(target=language_worker.language_worker_main, daemon=True,
                            args=(inbox, sent, "language", {"data_dir": str(tmp_path / "data")}))
    loop.start()

    def tell(msg_type, payload):
        inbox.put({"type": msg_type, "src": "test", "dst": "language", "ts": time.time(), "payload": payload})

    def first_words(wait=20.0):
        end = time.time() + wait
        while time.time() < end:
            if teachers and teachers[0]._cross_priority_words:
                return [w["word"] for w in teachers[0]._cross_priority_words]
            time.sleep(0.05)
        return []

    yield tell, first_words, sent
    tell(bus.MODULE_SHUTDOWN, {})
    loop.join(timeout=20)
    assert not loop.is_alive()


def test_a_new_word_from_his_research_is_first_in_the_teachers_list(running):
    tell, first_words, sent = running
    tell(bus.CGN_KNOWLEDGE_RESP, {"topic": "light glacier meaning definition", "source": "knowledge_cascade", "confidence": 0.7})
    assert first_words() == ["glacier"]            # `light` he knows; the last two only made the search work
    used = [m for m in list(sent.queue) if m["type"] == bus.CGN_KNOWLEDGE_USAGE]
    assert [m["payload"]["topic"] for m in used] == ["light glacier meaning definition"]


def test_what_is_no_word_is_not_taught(running):
    tell, first_words, sent = running
    tell(bus.CGN_KNOWLEDGE_RESP, {"topic": "xqzzt feeldeas", "source": "knowledge_cascade", "confidence": 0.7})
    end = time.time() + 20
    while time.time() < end and not any(m["type"] == bus.CGN_KNOWLEDGE_USAGE for m in list(sent.queue)):
        time.sleep(0.05)
    assert any(m["type"] == bus.CGN_KNOWLEDGE_USAGE for m in list(sent.queue))       # it has been dealt with
    assert first_words(wait=0.2) == []


def test_what_his_other_faculties_know_and_language_does_not_is_taught_first(running):
    tell, first_words, _ = running
    tell(bus.QUERY_RESPONSE, {"action": "get_cross_insights", "consumer": "language", "insights": [
        {"source_consumer": "reasoning", "top_concepts": ["arc_symmetry"], "avg_reward": 0.8}]})
    assert first_words() == ["symmetric"]


def test_a_new_pattern_gets_its_turn_among_many_that_worked(tmp_path):
    db = tmp_path / "patterns.db"
    library = GrammarPatternLibrary(str(db))
    row = ("INSERT INTO grammar_patterns (template, source, usage_count, success_count, slot_count, word_count, slot_types, "
           "abstract_sequence, first_seen) VALUES (?, 'teacher', ?, ?, 1, 3, '[\"noun\"]', 'x', ?)")
    con = sqlite3.connect(db)
    for i in range(250):
        con.execute(row, (f"old{i} the {{NOUN}}", 1, 1, 1000.0 + i))
    con.execute(row, ("new the {NOUN}", 0, 0, 2000.0))
    con.commit()
    con.close()
    random.seed(7)
    words = [{"word": "light", "word_type": "noun"}]
    assert "new the {NOUN}" in {library.select_template(words) for _ in range(2000)}


@pytest.mark.parametrize("worker", ["language_worker", "cognitive_worker"])
def test_no_name_is_used_that_does_not_exist(worker):
    out = subprocess.run([sys.executable, "-m", "pyflakes", str(ROOT / "titan_hcl" / "modules" / f"{worker}.py")],
                         capture_output=True, text=True, timeout=60)
    assert "No module named" not in out.stderr
    assert [ln for ln in out.stdout.splitlines() if "undefined name" in ln] == []
