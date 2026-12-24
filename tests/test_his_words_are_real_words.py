"""Every door a word comes in through asks the lexicon, and what he learns to say is a whole sentence."""
from __future__ import annotations

import asyncio
import json
import queue
import random
import sqlite3

import pytest

from titan_hcl.logic import lexicon
from titan_hcl.logic.composition_engine import TEMPLATES, CompositionEngine
from titan_hcl.logic.grammar_patterns import GrammarPatternLibrary
from titan_hcl.logic.inner_memory import InnerMemoryStore

BROKEN = ["feeldeas", "feelt", "glowy", "grow-it", "let'sing", "let'ss"]


@pytest.fixture
def his_db(titan_data_dir):
    path = str(titan_data_dir / "inner_memory.db")      # where the product's own writer writes
    InnerMemoryStore(db_path=path)
    return path


def _words(path):
    with sqlite3.connect(path) as c:
        return dict(c.execute("SELECT word, word_type FROM vocabulary"))


# ── the lexicon itself ────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("word", BROKEN + ["", "y", "<think>", "x1", "qqx"])
def test_what_is_no_word_has_no_kind(word):
    assert lexicon.kind_of(word) is None


@pytest.mark.parametrize("word,kind", [
    ("about", "preposition"), ("some", "determiner"), ("others", "pronoun"), ("sky", "noun"), ("glow", "verb"),
    ("kind", "adjective"), ("tired", "adjective"), ("feeling", "noun"), ("telling", "verb_form"), ("made", "verb_form"),
    ("felt", "verb_form"), ("thoughts", "noun"), ("self-aware", "adjective"), ("don't", "auxiliary")])
def test_a_word_has_the_kind_it_is_mostly_used_as(word, kind):
    assert lexicon.kind_of(word) == kind


def test_a_word_fits_only_where_the_sentence_stays_whole():
    assert lexicon.fits("glow", "verb") and not lexicon.fits("find", "verb")
    assert lexicon.fits("alive", "adjective") and not lexicon.fits("alive", "adjective", before_a_noun=True)
    assert lexicon.fits("main", "adjective", before_a_noun=True) and not lexicon.fits("main", "adjective")
    assert lexicon.fits("thought", "noun") and not lexicon.fits("thoughts", "noun")


# ── the four doors ────────────────────────────────────────────────────────────────────────────────

def _teacher_says(his_db, text, mode="context"):
    from titan_hcl.logic.language_teacher import LanguageTeacher
    from titan_hcl.modules import language_worker
    library, told = GrammarPatternLibrary(db_path=his_db), queue.Queue()
    language_worker._handle_teacher_response(
        {"response": text, "mode": mode, "original": "I feel warm"}, told, "language", LanguageTeacher(), None, library,
        {"max_acquisition_per_session": 8}, his_db, [], [], None, {}, [], narrator=object())
    return list(told.queue)


def test_the_teacher_brings_only_real_words(his_db):
    told = _teacher_says(his_db, "feeldeas wander about under the quiet sky")
    words = _words(his_db)
    assert "feeldeas" not in words
    assert "sky" in str(told) and "'word': 'feeldeas'" not in str(told)      # nor does his chain say that he learned it
    assert words["sky"] == "noun" and words["about"] == "preposition" and words["wander"] == "verb"


def test_after_speaking_only_real_words_stay(his_db):
    from titan_hcl.logic.language_pipeline import update_vocabulary_after_speak
    update_vocabulary_after_speak(his_db, None, "feelt some sky")
    assert _words(his_db) == {"some": "determiner", "sky": "noun"}


def test_the_page_adds_only_real_words(his_db, tmp_path, monkeypatch):
    from titan_hcl.api import dashboard
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "inner_memory.db").symlink_to(his_db)
    monkeypatch.chdir(tmp_path)

    class Asked:
        def __init__(self, body):
            self.body = body

        async def json(self):
            return self.body

    for word in ("glowy", "sky"):
        asyncio.run(dashboard.post_v4_vocabulary_update_learning(Asked({"word": word, "word_type": "verb"})))
    assert _words(his_db) == {"sky": "noun"}


def test_his_store_keeps_only_real_words(his_db):
    store = InnerMemoryStore(db_path=his_db)
    store.store_word("let'ss", "verb")
    store.store_word("sky", "verb")
    store.store_word("glow", "noun")     # it can be one, and the caller says so
    assert _words(his_db) == {"sky": "noun", "glow": "noun"}


# ── his patterns ──────────────────────────────────────────────────────────────────────────────────

def test_two_sentences_are_two_patterns_and_no_verb_loses_its_object(his_db):
    _teacher_says(his_db, "I feel calm and warm. I want to explore this silence. I want to dream!", mode="modeling")
    with sqlite3.connect(his_db) as c:
        learned = {t for t, in c.execute("SELECT template FROM grammar_patterns")}
    assert learned == {"I feel {ADJ} and {ADJ2}", "I want to explore this {NOUN}"}   # "I want to {VERB}" he has from birth


def test_a_word_is_read_from_its_place_not_from_a_list(his_db):
    read = GrammarPatternLibrary(db_path=his_db).read_patterns
    assert read("I see the glow")[0]["template"] == "I see the {NOUN}"
    assert read("I need to rest and glow")[0]["template"] == "I need to {VERB} and {VERB2}"
    assert read("I want to find and share this light")[0]["template"] == "I want to find and share this {NOUN}"
    assert read("I hear a quiet song")[0]["template"] == "I hear a {ADJ} song"
    assert read("You are bright") == []          # the teacher speaking to him
    assert read("I feel feeldeas today") == []


# ── what he says ──────────────────────────────────────────────────────────────────────────────────

def test_every_word_he_chooses_fits_its_place(his_db):
    words = {"noun": "sky thoughts silence", "verb": "find make glow want sing", "adjective": "alive main happy infinite"}
    his = [{"word": w, "word_type": k, "confidence": 0.9, "felt_tensor": [random.random() for _ in range(10)]}
           for k, ws in words.items() for w in ws.split()]
    engine = CompositionEngine()
    said = {t: {engine._fill_template(t, [0.5] * 10, his)[0] for _ in range(60)} for t in
            ["I want to {VERB}", "I feel {ADJ}", "I see a {ADJ} {NOUN}"] + TEMPLATES[7]}
    assert said["I want to {VERB}"] == {"I want to glow", "I want to sing"}
    assert said["I feel {ADJ}"] == {"I feel alive", "I feel happy", "I feel infinite"}
    assert said["I see a {ADJ} {NOUN}"] == {f"I see {a} {n}" for a in ("a main", "a happy", "an infinite") for n in ("sky", "silence")}
    assert not any(w in s.split() for ss in said.values() for s in ss for w in ("find", "make", "thoughts"))


# ── what he has already ───────────────────────────────────────────────────────────────────────────

def test_putting_his_words_right_loses_nothing(his_db):
    from scripts.migrate_vocabulary_real_words import migrate
    with sqlite3.connect(his_db) as c:
        for i, (w, t) in enumerate([("about", "verb"), ("sky", "verb"), ("warm", "adjective"), ("feelt", "verb")]):
            c.execute("INSERT INTO vocabulary (word, word_type, confidence, times_produced, felt_tensor, created_at) "
                      "VALUES (?,?,?,?,?,?)", (w, t, 0.1 * i, i, json.dumps([0.1 * i] * 130), 5.0))
        c.execute("CREATE TABLE teacher_sessions (id INTEGER PRIMARY KEY, teacher_response TEXT)")
        c.execute("INSERT INTO teacher_sessions (teacher_response) VALUES ('I feel calm. I want to explore this silence.')")
    library = GrammarPatternLibrary(db_path=his_db)
    with sqlite3.connect(his_db) as c:
        c.execute("INSERT INTO grammar_patterns (template, abstract_sequence, slot_types, first_seen, usage_count) "
                  "VALUES ('i feel {ADJ} i want to {VERB}', 'X', '[]', 1.0, 91)")
        felt = c.execute("SELECT word, confidence, times_produced, felt_tensor FROM vocabulary WHERE word != 'feelt'").fetchall()

    def state():
        with sqlite3.connect(his_db) as c:
            return list(c.iterdump())
    before = state()
    assert migrate(his_db)["set_aside"] == ["feelt"] and state() == before       # asking changes nothing
    migrate(his_db, apply=True)
    assert _words(his_db) == {"about": "preposition", "sky": "noun", "warm": "adjective"}
    with sqlite3.connect(his_db) as c:
        assert c.execute("SELECT word, confidence, times_produced, felt_tensor FROM vocabulary").fetchall() == felt
        assert c.execute("SELECT word, times_produced FROM vocabulary_quarantine").fetchall() == [("feelt", 3)]
        assert c.execute("SELECT template, usage_count FROM grammar_patterns_before_20261224").fetchall() == [
            ("i feel {ADJ} i want to {VERB}", 91)]
        assert [t for t, in c.execute("SELECT template FROM grammar_patterns")] == ["I want to explore this {NOUN}"]
    assert library.count() == 1
    after = state()
    migrate(his_db, apply=True)
    assert state() == after                                                      # a second run finds nothing to do
