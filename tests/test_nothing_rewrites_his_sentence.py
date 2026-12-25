"""A sentence leaves him as its pattern and his words make it."""
from __future__ import annotations

import importlib.util
import queue
import re
import sqlite3
import time

import pytest

from titan_hcl.logic.composition_engine import CompositionEngine, tidy
from titan_hcl.logic.dialogue_composer import DialogueComposer
from titan_hcl.logic.grammar_patterns import GrammarPatternLibrary
from titan_hcl.logic.inner_memory import InnerMemoryStore
from titan_hcl.logic.narrative_composer import NarrativeComposer
from titan_hcl.modules import language_worker

FROM_SPRING = [("it is a", "i see a"), ("bright light", "okay, bright. light"), ("feel", "okay. let’s"), ("i ", "okay "), ("I ", "okay ")]
WORDS = [(w, kind) for kind, words in {"adjective": "warm clear calm happy bright quiet soft kind proud honest gentle free", "verb": "glow grow rest dream sing learn explore create share",
                                       "noun": "sky light song river heart moment idea word stone cloud"}.items() for w in words.split()]


@pytest.fixture
def his_db(titan_data_dir):
    path = str(titan_data_dir / "inner_memory.db")
    store = InnerMemoryStore(db_path=path)
    for word, kind in WORDS:
        store.store_word(word, kind, felt_tensor=[0.5] * 130)
    with sqlite3.connect(path) as c:
        for column, kind in (("cross_modal_conf", "REAL"), ("meaning_contexts", "TEXT")):      # the worker adds them when it starts
            c.execute(f"ALTER TABLE vocabulary ADD COLUMN {column} {kind}")
        c.execute("UPDATE vocabulary SET confidence = 0.9")
    with sqlite3.connect(titan_data_dir / "grammar_rules.db") as c:                            # as it lies in his memory
        c.execute("CREATE TABLE grammar_rules (id INTEGER PRIMARY KEY, pattern TEXT NOT NULL, replacement TEXT NOT NULL, context TEXT DEFAULT '', "
                  "confidence REAL DEFAULT 1.0, times_applied INTEGER DEFAULT 0, source TEXT, created_at REAL NOT NULL)")
        c.executemany("INSERT INTO grammar_rules (pattern, replacement, confidence, source, created_at) VALUES (?, ?, 0.5, 'language_teacher', ?)",
                      [(*r, time.time()) for r in FROM_SPRING])
    return path


def test_what_he_says_is_his_pattern_with_his_words(his_db):
    library = GrammarPatternLibrary(db_path=his_db)
    for text in ("It is a warm moment", "I see bright light and feel clear", "It is a kind way to share", "I feel a gentle river", "This is a quiet song"):
        library.add_patterns(text, source="teacher")
    assert library.count() >= 3                                     # with fewer he does not speak in learned patterns yet
    engine, q = CompositionEngine(pattern_library=library), queue.Queue()
    for i in range(60):
        language_worker._handle_speak_request(
            {"state_132d": [0.5] * 132, "epoch_id": i, "neuromods": {}}, q, "language", engine, library, {"composition_max_level": 8},
            his_db, [], [], conversation_pending={}, conversation_stats={"asked": 0, "answered": 0})
    with sqlite3.connect(his_db) as c:
        said = c.execute("SELECT sentence, template FROM composition_history").fetchall()
    assert len(said) > 40 and len({t for _, t in said if t.startswith(('it is', 'I see', 'It is'))}) >= 2
    for sentence, template in said:
        made = re.sub(r"\\\{[A-Z]+\d*\\\}", r"\\w+", re.escape(template))
        assert re.fullmatch(made, re.sub(r"\ban\b", "a", sentence), re.I), (sentence, template)          # "an" before a vowel is right


def test_nor_his_answers_and_his_stories(his_db):
    vocabulary = [{"word": w, "word_type": k, "confidence": 0.9, "felt_tensor": [0.5] * 130} for w, k in WORDS]
    said = [DialogueComposer().compose_response([0.5] * 130, vocabulary, {}).get("response") or "" for _ in range(20)]
    said += [str(NarrativeComposer().compose_narrative([0.5] * 130, vocabulary)) for _ in range(5)]
    assert any(said) and not [s for s in said if "okay" in s or "i see" in s]


@pytest.mark.parametrize("made, said", [
    ("i feel warm and i glow", "I feel warm and I glow"), ("i'm warm", "I'm warm"), ("so am i", "so am I"),
    ("I feel  warm", "I feel warm"), ("a infinite sky and an warm glow", "an infinite sky and a warm glow"),
    ("the ski is mine", "the ski is mine"), ("a safari is wild", "a safari is wild"), ("I see bright light", "I see bright light"),
])
def test_only_what_is_always_right_is_put_right(made, said):
    assert tidy(made) == said


def test_there_is_no_way_left_to_make_such_a_rule():
    assert importlib.util.find_spec("titan_hcl.logic.grammar_validator") is None
