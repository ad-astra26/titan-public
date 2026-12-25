"""His feeling chooses his words, and no word of his is without a feeling, however it came to him."""
from __future__ import annotations

import collections
import json
import queue
import random
import sqlite3
import threading
import time

import numpy as np
import pytest

from titan_hcl import bus
from titan_hcl.api import dim_registry
from titan_hcl.logic import dream_state_reader, felt_words, language_pipeline, language_teacher, word_selector
from titan_hcl.logic.consciousness import pack_vector
from titan_hcl.logic.inner_memory import InnerMemoryStore
from titan_hcl.logic.lesson_book import LessonBook
from titan_hcl.modules import language_worker

NAMES = felt_words.NAMES
WARM, MOVED, SOCIAL = "inner_body.thermal", "inner_body.somatosensation", "outer_mind.social_temperature"
ALWAYS_HIGH = "inner_spirit.vitality"
SUNNY = {WARM: 3, SOCIAL: 2, MOVED: 1}
ICY = {WARM: -3, SOCIAL: -2, MOVED: -1}
RESTLESS = {MOVED: 3, WARM: 0.5}
MOVING = {WARM: 0.15, MOVED: 0.15, SOCIAL: 0.06, "inner_mind.action_drive": 0.05, "outer_body.entropy": 0.1, "inner_mind.social_will": 0.05}
ANSWER = json.dumps({WARM: 3, SOCIAL: 2, MOVED: 1, "inner_mind.action_drive": 1, "inner_mind.social_will": 9, "brightness": 3, ALWAYS_HIGH: "high"})


def _state(**moved):
    """One moment of him: his level (0.9 vitality, 0.5 the rest), with some values moved by so many spreads."""
    state = np.full(130, 0.5)
    state[NAMES.index(ALWAYS_HIGH)] = 0.9
    for name, by in moved.items():
        name = name.replace("__", ".")
        state[NAMES.index(name)] += by * MOVING[name]
    return state.tolist()


def _world(folder, words, states=300, days=2.5):
    (folder / "data").mkdir(exist_ok=True)
    db = folder / "data" / "inner_memory.db"
    InnerMemoryStore(str(db))
    con = sqlite3.connect(db)
    for i, (word, (kind, feeling)) in enumerate(words.items()):
        con.execute("INSERT INTO vocabulary (word, word_type, confidence, created_at, times_produced, felt_tensor, feeling) VALUES (?, ?, 0.5, ?, 0, ?, ?)",
                    (word, kind, float(i), json.dumps([0.5] * 130), json.dumps(feeling) if feeling else None))
    con.commit()
    con.close()
    rng = np.random.default_rng(5)
    con = sqlite3.connect(folder / "data" / "consciousness.db")
    con.execute("CREATE TABLE epochs (epoch_id INTEGER PRIMARY KEY, timestamp REAL NOT NULL, state_vector BLOB NOT NULL)")
    con.execute("CREATE INDEX idx_epochs_ts ON epochs(timestamp)")
    for i in range(states):
        state = np.array(_state())
        for name, spread in MOVING.items():
            state[NAMES.index(name)] += rng.normal(0, spread)
        con.execute("INSERT INTO epochs VALUES (?, ?, ?)", (i, 1e9 + i * days * 86400 / max(1, states), pack_vector(state)))
    con.commit()
    con.close()
    return db


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path / "data"))
    felt_words.forget()
    random.seed(3)
    yield tmp_path
    felt_words.forget()


def _column(db, word):
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT feeling FROM vocabulary WHERE word=?", (word,)).fetchone()[0]
    finally:
        con.close()


THREE = {"sunny": ("adjective", SUNNY), "icy": ("adjective", ICY), "restless": ("adjective", RESTLESS)}


def _chosen(state, words, times=60):
    """How often each word comes when each choice is his first of the day."""
    count = collections.Counter()
    for _ in range(times):
        count[word_selector.WordSelector().select("adjective", state, words)[0]] += 1
    return count


# ── his feeling chooses ─────────────────────────────────────────────────────────────────────────────

def test_the_same_words_and_another_feeling_bring_another_word(here):
    words = language_pipeline.load_vocabulary(str(_world(here, THREE)))
    warm, cold = _chosen(_state(inner_body__thermal=2, outer_mind__social_temperature=2), words), _chosen(_state(inner_body__thermal=-2), words)
    assert warm["sunny"] > 50 and cold["icy"] > 50
    assert _chosen(_state(inner_body__somatosensation=2.5), words)["restless"] > 50


def test_a_value_that_is_always_high_decides_nothing(here):
    """His vitality stands at 0.9 all day. That is no news, so the word that says "vitality" must not win every time."""
    words = language_pipeline.load_vocabulary(str(_world(here, {**THREE, "alive": ("adjective", {ALWAYS_HIGH: 3})})))
    assert _chosen(_state(inner_body__thermal=2, outer_mind__social_temperature=1), words)["sunny"] > 50


def test_every_word_gets_its_turn_and_the_feeling_still_decides(here):
    rng = random.Random(1)
    moving = list(MOVING)
    words = {f"w{i}": ("adjective", {n: rng.choice((-3, -2, -1, 1, 2, 3)) for n in rng.sample(moving, 4)}) for i in range(40)}
    vocabulary = language_pipeline.load_vocabulary(str(_world(here, words)))
    selector, better, seen = word_selector.WordSelector(), [], set()
    for _ in range(200):
        state = _state(**{n.replace(".", "__"): rng.gauss(0, 1.5) for n in moving})
        now = felt_words.now(state)
        word = selector.select("adjective", state, vocabulary)[0]
        fits = {v["word"]: felt_words.likeness(v["feeling"], now) for v in vocabulary}
        better.append(sum(f < fits[word] for f in fits.values()) / len(fits))
        seen.add(word)
    assert len(seen) == 40 and np.mean(better) > 0.85


def test_a_word_he_used_before_still_comes_when_it_fits_much_better(here):
    words = language_pipeline.load_vocabulary(str(_world(here, THREE)))
    came = 0
    for _ in range(60):
        selector = word_selector.WordSelector()
        selector._word_usage["sunny"] = 3
        came += selector.select("adjective", _state(inner_body__thermal=2, outer_mind__social_temperature=2), words)[0] == "sunny"
    assert came > 50


def test_without_a_level_of_his_own_yet_curiosity_chooses(here):
    words = language_pipeline.load_vocabulary(str(_world(here, THREE, states=20)))
    assert felt_words.now(_state(inner_body__thermal=3)) is None
    assert min(_chosen(_state(inner_body__thermal=3), words, 90).values()) > 10


def test_a_word_without_a_feeling_is_neither_near_nor_far(here):
    words = language_pipeline.load_vocabulary(str(_world(here, {**THREE, "new": ("adjective", None)})))
    now = felt_words.now(_state(inner_body__thermal=2))
    fits = {w["word"]: felt_words.likeness(w["feeling"], now) for w in words}
    assert fits["icy"] < -0.5 < fits["new"] == 0.0 < 0.5 < fits["sunny"]


def test_his_usual_level_is_that_of_his_last_days(here):
    _world(here, THREE)
    con = sqlite3.connect(here / "data" / "consciousness.db")
    for i in range(400):                                            # long before: another life
        con.execute("INSERT INTO epochs VALUES (?, ?, ?)", (10_000 + i, 9e8 + i, pack_vector([0.1] * 130)))
    con.commit()
    con.close()
    usual = felt_words.usual()
    assert usual.mean[NAMES.index(ALWAYS_HIGH)] == pytest.approx(0.9, abs=0.01)
    assert usual.spread[NAMES.index(WARM)] == pytest.approx(0.15, abs=0.03)
    assert set(felt_words.moving()) == set(MOVING)


def test_all_his_words_are_in_reach_and_an_old_memory_can_still_be_read(here):
    db = _world(here, {f"w{i}": ("noun", None) for i in range(400)})
    assert len(language_pipeline.load_vocabulary(str(db))) == 400
    con = sqlite3.connect(db)
    con.execute("ALTER TABLE vocabulary DROP COLUMN feeling")       # his memory before the language worker started with this code
    con.commit()
    con.close()
    words = language_pipeline.load_vocabulary(str(db))
    assert len(words) == 400 and words[0]["feeling"] is None


def test_reading_his_words_makes_no_memory_where_there_is_none(here):
    assert language_pipeline.load_vocabulary(str(here / "inner_memory.db")) == [] and felt_words.usual() is None
    assert list(here.iterdir()) == []


def test_many_new_words_do_not_throw_him_back_to_simple_sentences(here):
    from titan_hcl.logic.composition_engine import CompositionEngine

    class Patterns:
        count = staticmethod(lambda: 50)

    engine = CompositionEngine(pattern_library=Patterns())
    sure = [{"word": f"a{i}", "word_type": ("adjective", "verb", "noun")[i % 3], "confidence": 0.9} for i in range(130)]
    new = [{"word": f"b{i}", "word_type": "noun", "confidence": 0.15} for i in range(500)]
    assert engine._determine_level(sure + new, 9) == engine._determine_level(sure, 9) == 8


@pytest.mark.asyncio
async def test_what_he_offers_to_the_chat_is_chosen_from_the_same_words(here):
    from titan_hcl.llm_pipeline import state_gather
    db = _world(here, {**THREE, **{f"w{i}": ("noun", None) for i in range(300)}})
    state, words = await state_gather.gather_felt_state_and_vocab(str(here / "data" / "consciousness.db"), str(db))
    assert len(state) == 130 and len(words) == 303
    assert next(w for w in words if w["word"] == "sunny")["feeling"] is not None


def test_a_question_his_meaning_cannot_answer_is_answered_from_the_feeling(here):
    db = _world(here, {"hot": ("adjective", {**SUNNY, WARM: 2}), **THREE})
    con = sqlite3.connect(db)
    con.execute("ALTER TABLE vocabulary ADD COLUMN meaning_contexts TEXT DEFAULT '[]'")
    con.commit()
    con.close()
    asked = {"kind": "relative", "candidates": ["icy", "restless", "sunny"], "expected": "sunny", "text": None}
    assert LessonBook(str(db)).choose("hot", asked) == ("sunny", "feeling")


# ── every word has one ──────────────────────────────────────────────────────────────────────────────

def test_the_answer_lands_under_his_own_names_and_nothing_else_does(here):
    db = _world(here, {"sunny": ("adjective", None)})
    asked = felt_words.FeltWords(str(db))
    request = asked.request()
    assert (request["mode"], request["original"]) == ("felt_word", "sunny") and "'sunny' (adjective)" in request["prompt"]
    named = request["system"].split("The values: ")[1].split(", ")
    assert set(named) == set(MOVING)                                # only what really moves in him
    assert asked.accept("sunny", f"Here it is:\n```json\n{ANSWER}\n```")
    assert json.loads(_column(db, "sunny")) == {WARM: 3, "inner_mind.social_will": 3, SOCIAL: 2, MOVED: 1, "inner_mind.action_drive": 1}
    assert felt_words.FeltWords(str(db)).request() is None          # once in its life


def test_there_is_one_list_of_names(here):
    assert NAMES == [f"{block}.{name}" for (_, _, block), names in zip(dim_registry._BLOCKS, (
        dim_registry.INNER_BODY_DIM_NAMES, dim_registry.INNER_MIND_DIM_NAMES, dim_registry.INNER_SPIRIT_DIM_NAMES,
        dim_registry.OUTER_BODY_DIM_NAMES, dim_registry.OUTER_MIND_DIM_NAMES, dim_registry.OUTER_SPIRIT_DIM_NAMES)) for name in names]
    assert len(set(NAMES)) == 130
    assert not [x for x in vars(language_teacher.LanguageTeacher) if x.startswith("_DIM") or "embodied" in x.lower()]
    meaning = language_teacher.LanguageTeacher().build_prompt("meaning", [{"topic": "sunny"}], [{"word": "icy"}])
    assert "DIMENSIONS" not in meaning["system"] and "how it feels" not in meaning["system"]


@pytest.mark.parametrize("bad", ["I cannot say.", "{}", json.dumps({WARM: 2, SOCIAL: 1}), json.dumps({"warmth": 3, "tension": 1, "a": 1, "b": 1, "c": 2}), "{broken"])
def test_an_answer_that_says_too_little_is_not_taken_and_after_three_the_word_waits(here, bad, caplog):
    db = _world(here, {"other": ("noun", None), "sunny": ("adjective", None)})
    asked = felt_words.FeltWords(str(db))
    for _ in range(3):
        assert asked.request()["original"] == "sunny"               # the newest first
        assert asked.accept("sunny", bad) is None
    assert asked.request()["original"] == "other"
    assert _column(db, "sunny") is None and "sunny" in caplog.text


def test_no_answer_at_all_is_not_held_against_the_word(here):
    asked = felt_words.FeltWords(str(_world(here, {"sunny": ("adjective", None)})))
    for _ in range(5):
        assert asked.request()["original"] == "sunny"
        assert asked.accept("sunny", "") is None


# ── through his language worker's own loop ──────────────────────────────────────────────────────────

@pytest.fixture
def running(here, monkeypatch):
    db = _world(here, {**THREE, "stone": ("noun", None), "river": ("noun", None)})
    con = sqlite3.connect(db)                                       # his memory is older than this code: the worker adds the column
    con.execute("ALTER TABLE vocabulary DROP COLUMN feeling")
    con.commit()
    con.close()
    monkeypatch.setattr(dream_state_reader.DreamStateReader, "read", lambda self: {"is_dreaming": False, "cycle_count": 7})
    monkeypatch.setattr(language_pipeline, "should_bootstrap", lambda *a, **k: False)
    monkeypatch.setattr(language_worker, "CHECK_EVERY_S", 0.5)
    monkeypatch.setattr(language_worker, "TEACHER_CALLS_A_DAY", 0)      # describing a word is outside the day's calls
    inbox, sent = queue.Queue(), queue.Queue()
    loop = threading.Thread(target=language_worker.language_worker_main, daemon=True, args=(inbox, sent, "language", {"data_dir": str(here / "data")}))
    loop.start()

    def tell(msg_type, payload):
        inbox.put({"type": msg_type, "src": "test", "dst": "language", "ts": time.time(), "payload": payload})

    def asked(count, seconds=20.0):
        end = time.time() + seconds
        while time.time() < end:
            found = [m for m in list(sent.queue) if m["type"] == bus.LLM_TEACHER_REQUEST and m["payload"]["mode"] == "felt_word"]
            if len(found) >= count:
                return found
            time.sleep(0.05)
        return found

    yield tell, asked, db
    tell(bus.MODULE_SHUTDOWN, {})
    loop.join(timeout=20)
    assert not loop.is_alive()


def _answer(tell, word, response=ANSWER):
    tell(bus.LLM_TEACHER_RESPONSE, {"mode": "felt_word", "original": word, "response": response})


def test_the_worker_asks_for_every_word_without_a_feeling_one_after_the_other(running):
    tell, asked, db = running
    first = asked(1)
    assert [m["payload"]["original"] for m in first] == ["river"] and first[0]["dst"] == "llm"
    time.sleep(2.0)
    assert len(asked(1)) == 1                                       # one at a time
    _answer(tell, "river")
    order = ["river", "stone", "restless", "icy", "sunny"]
    for i, word in enumerate(order[1:], 2):
        assert [m["payload"]["original"] for m in asked(i)] == order[:i]
        _answer(tell, word)
    end = time.time() + 10
    while not _column(db, "sunny") and time.time() < end:
        time.sleep(0.05)
    assert all(WARM in _column(db, word) for word in order)
    time.sleep(1.0)                                                 # all are done, he rests
    con = sqlite3.connect(db)                                       # a word comes in by a way nobody thought of
    con.execute("INSERT INTO vocabulary (word, word_type, confidence, created_at) VALUES ('candle', 'noun', 0.15, 99.0)")
    con.commit()
    con.close()
    assert [m["payload"]["original"] for m in asked(6)] == [*order, "candle"]


def test_a_word_a_teacher_uses_is_felt_soon_after(running):
    tell, asked, db = running
    asked(1)
    tell(bus.LLM_TEACHER_RESPONSE, {"mode": "creative", "original": "I am icy", "response": "The meadow is sunny."})
    _answer(tell, "river")
    assert "meadow" in [m["payload"]["original"] for m in asked(2)][1:]


def test_a_teacher_who_does_not_answer_is_asked_again_later(running, monkeypatch):
    tell, asked, db = running
    monkeypatch.setattr(language_worker, "FELT_WORD_WAITS_S", 1.0)
    assert len(asked(1)) == 1
    assert [m["payload"]["original"] for m in asked(2, 10.0)][:2] == ["river", "river"]
