"""What the words said to him bring him, in his own 130 felt values (step 1: it is written down, nothing in him
moves).
"""
from __future__ import annotations

import json
import sqlite3
import time

import numpy as np
import pytest

from tests.test_what_he_feels_is_written_down_every_minute import _until, him  # noqa: F401
from titan_hcl.logic.felt_words import NAMES, likeness
from titan_hcl.logic.said_to_him import SaidToHim

WARM, DRIVE, REST = "inner_spirit.connection_fulfillment", "inner_mind.action_drive", "inner_body.entropy"
WORDS = {"love": {WARM: 3}, "friend": {WARM: 2}, "alone": {WARM: -3, DRIVE: -1}, "run": {DRIVE: 3}, "quiet": {REST: -3, DRIVE: -1}, "you": {WARM: 1}, "be": {DRIVE: 1}}
BEFORE = ["you and you", "you can be", "will you run", "you like the quiet", "are you alone", "you be you", "do you love"]


def _vector(feeling):
    v = np.zeros(130)
    for name, value in feeling.items():
        v[NAMES.index(name)] = value
    return v


@pytest.fixture
def ear():
    return SaidToHim({w: _vector(f) for w, f in WORDS.items()}, BEFORE)


def test_a_sentence_feels_like_its_words_and_not_turns_them(ear):
    love, not_love, dont = (ear.brings(s).felt for s in ("I love my friend", "I do not love my friend", "I don\u2019t love my friend"))
    assert likeness(love, _vector({WARM: 1})) > 0.8
    assert likeness(love, not_love) < -0.5 and np.allclose(not_love, dont, atol=0.05)
    turned_and_over = ear.brings("not alone, love").felt      # the turning ends where the thought ends
    assert turned_and_over @ _vector({WARM: 1}) > 0


def test_what_he_hears_rarely_and_what_was_said_last_count_more(ear):
    assert np.allclose(ear.brings("you run").felt, ear.brings("run").felt), "a word that stands in everything he hears says nothing"
    last, first = ear.brings("love quiet").felt, ear.brings("quiet love").felt
    assert first @ _vector({WARM: 1}) > last @ _vector({WARM: 1})
    once, often = ear.brings("love quiet").felt, ear.brings("love love love love quiet").felt
    assert often[NAMES.index(REST)] < 0.4 * once[NAMES.index(REST)] < 0, "four times the same word is not four times the word"


def test_forms_of_his_words_are_his_words_and_strange_ones_bring_nothing(ear):
    heard = ear.brings("She loves her friends, she loved running")
    assert (heard.known, heard.words) == (4, 7)
    assert ear.brings("Zxqv brlk").felt is None and ear.brings("").felt is None
    assert SaidToHim({w: _vector(f) for w, f in WORDS.items()}, BEFORE[:3]).brings("I love you").felt is None, "too few words before: he has no usual"


def _feelings(titan_data_dir):
    try:
        with sqlite3.connect(f"file:{titan_data_dir / 'felt_record.db'}?mode=ro", uri=True) as c:
            return c.execute("SELECT at, who, known, words, felt FROM heard ORDER BY at").fetchall()
    except sqlite3.OperationalError:      # the worker has not made it yet
        return []


def test_the_running_worker_writes_what_was_brought_to_him_and_not_what_was_said(him, titan_data_dir):  # noqa: F811
    from tests.test_what_he_feels_is_written_down_every_minute import _work
    inner = sqlite3.connect(titan_data_dir / "inner_memory.db")
    inner.execute("CREATE TABLE vocabulary(word TEXT, word_type TEXT, feeling TEXT)")
    inner.executemany("INSERT INTO vocabulary VALUES (?, 'noun', ?)", [(w, json.dumps(f)) for w, f in WORDS.items()])
    inner.commit()
    said = int(time.time()) + 1
    chats = sqlite3.connect(titan_data_dir / "agno_sessions.db")
    turns = [{"messages": [{"role": "user", "content": text, "created_at": said - 7200 + i}]} for i, text in enumerate(BEFORE)]
    turns.append({"messages": [{"role": "system", "content": "love love", "created_at": said}, {"role": "user", "content": "I love my friend", "created_at": said}]})
    chats.execute("INSERT INTO titan_sessions VALUES ('t', 'ada', ?, ?, ?)", (json.dumps(json.dumps(turns)), said - 7200, said + 1))
    chats.commit()
    _work(titan_data_dir, lambda: _until(lambda: _feelings(titan_data_dir), "what the words brought him"))
    (at, who, known, words, felt), = _feelings(titan_data_dir)
    assert (at, who, known, words) == (said, "ada", 2, 4)
    assert likeness(np.frombuffer(felt, "<f4"), _vector({WARM: 1})) > 0.8
    assert b"friend" not in (titan_data_dir / "felt_record.db").read_bytes()
