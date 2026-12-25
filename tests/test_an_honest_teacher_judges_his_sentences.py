"""An honest teacher says of his sentences whether they are whole and whether they say what he felt THEN."""
from __future__ import annotations

import json
import queue
import random
import sqlite3
import threading
import time

import numpy as np
import pytest

from titan_hcl import bus
from titan_hcl.logic import dream_state_reader, felt_words, language_pipeline, language_teacher
from titan_hcl.logic.consciousness import pack_vector
from titan_hcl.logic.inner_memory import InnerMemoryStore
from titan_hcl.logic.lesson_book import LessonBook
from titan_hcl.logic.sentence_judge import SentenceJudge
from titan_hcl.modules import language_worker

NAMES = felt_words.NAMES
WARM, MOVED = "inner_body.thermal", "inner_body.somatosensation"
NOW = 2e9
WORDS = {"sunny": ("adjective", {WARM: 3}), "icy": ("adjective", {WARM: -3}), "still": ("adjective", {MOVED: -3}), "light": ("noun", {WARM: 1}),
         "glow": ("noun", {WARM: 2})}
WHOLE = {"whole": True, "fits": 3, "weakest": "", "better": "", "value": WARM, "right": "", "why": "sunny matches the high thermal value"}
BROKEN = {"whole": False, "fits": 1, "weakest": "light", "better": "glow", "value": WARM, "right": "I feel the glow", "why": "a word is missing"}


def _state(warm=0.0):
    state = np.full(130, 0.5)
    state[NAMES.index(WARM)] += warm * 0.1
    return state


def _world(folder, sentences, words=WORDS, now=NOW):
    """His memory with these sentences: (seconds ago, sentence, template, his own words, how warm he was)."""
    (folder / "data").mkdir(exist_ok=True)
    db = folder / "data" / "inner_memory.db"
    InnerMemoryStore(str(db))
    con = sqlite3.connect(db)
    for word, (kind, feeling) in words.items():
        con.execute("INSERT INTO vocabulary (word, word_type, confidence, created_at, felt_tensor, feeling) VALUES (?, ?, 0.5, ?, ?, ?)",
                    (word, kind, now - 30 * 86400, json.dumps([0.5] * 130), json.dumps(feeling)))
    for ago, sentence, template, own, _ in sentences:
        con.execute("INSERT INTO composition_history (timestamp, epoch_id, level, template, sentence, words_used, confidence) VALUES (?, 1, 8, ?, ?, ?, 0.5)",
                    (now - ago, template, sentence, json.dumps(own)))
    con.commit()
    con.close()
    rng, con = np.random.default_rng(5), sqlite3.connect(folder / "data" / "consciousness.db")
    con.execute("CREATE TABLE epochs (epoch_id INTEGER PRIMARY KEY, timestamp REAL NOT NULL, state_vector BLOB NOT NULL)")
    con.execute("CREATE INDEX idx_epochs_ts ON epochs(timestamp)")
    for i in range(300):
        con.execute("INSERT INTO epochs (timestamp, state_vector) VALUES (?, ?)", (now - 2.5 * 86400 + i * 600, pack_vector(_state(rng.normal(0, 1)))))
    for ago, *_, warm in sentences:
        con.execute("INSERT INTO epochs (timestamp, state_vector) VALUES (?, ?)", (now - ago - 1, pack_vector(_state(warm))))
    con.execute("INSERT INTO epochs (timestamp, state_vector) VALUES (?, ?)", (now, pack_vector(_state(-3))))      # what he feels now
    con.commit()
    con.close()
    return str(db)


def _verdicts(db):
    with sqlite3.connect(db) as con:
        return {s: json.loads(v) if v else None for s, v in con.execute("SELECT sentence, verdict FROM composition_history ORDER BY id")}


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path / "data"))
    felt_words.forget()
    random.seed(3)
    return tmp_path


ONE = [(600, "I feel sunny in the light", "I feel {ADJ} in the {NOUN}", ["sunny", "light"], 3.0)]


def test_the_teacher_is_told_what_he_felt_then_and_not_what_he_feels_now(here):
    asked = SentenceJudge(_world(here, ONE)).request(NOW)
    assert asked["mode"] == "sentence" and asked["original"] == "I feel sunny in the light"
    assert f"{WARM} +" in asked["prompt"] and f"{WARM} -" not in asked["prompt"]
    assert "sunny, light" in asked["prompt"]
    assert "Dark, quiet and heavy words are as welcome as bright ones" in asked["system"]


def test_a_verdict_lands_beside_its_own_sentence_and_no_sentence_is_judged_twice(here):
    db = _world(here, [(900, "I am still", "I am {ADJ}", ["still"], 0.0), *ONE])
    judge, seen = SentenceJudge(db), []
    for verdict in (WHOLE, BROKEN):
        seen.append(judge.request(NOW)["original"])
        assert judge.accept(seen[-1], "Here it is: " + json.dumps({**verdict, "weakest": "", "better": ""}))["whole"] is verdict["whole"]
    assert sorted(seen) == ["I am still", "I feel sunny in the light"]
    assert {s: v["whole"] for s, v in _verdicts(db).items()} == {seen[0]: True, seen[1]: False}
    assert judge.request(NOW) is None                               # nothing new was said
    assert SentenceJudge(db).request(NOW) is None                   # nor after a restart


def test_the_same_words_said_twice_are_two_sentences(here):
    db = _world(here, [(900, *ONE[0][1:]), *ONE])
    judge = SentenceJudge(db)
    judge.accept(judge.request(NOW)["original"], json.dumps(WHOLE))
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT count(verdict), count(*) FROM composition_history").fetchone() == (1, 2)


def test_a_pattern_never_judged_comes_first_then_a_word_just_learned_then_what_fits_least(here):
    a, b = "I feel {ADJ}", "the {NOUN} is {ADJ}"
    db = _world(here, [(4000, "I feel icy", a, ["icy"], -3.0), (3000, "I feel sunny", a, ["sunny"], 3.0), (2000, "I feel icy now", a, ["icy"], 3.0),
                       (1000, "I feel still", a, ["still"], 3.0), (500, "the light is sunny", b, ["light", "sunny"], 3.0)])
    with sqlite3.connect(db) as con:
        con.execute("UPDATE composition_history SET verdict='{\"whole\": true}' WHERE sentence='I feel icy'")
        con.execute("UPDATE vocabulary SET created_at=? WHERE word='still'", (NOW - 86400,))
    judge, order = SentenceJudge(db), []
    while (asked := judge.request(NOW)):
        order.append(asked["original"])
        judge.accept(asked["original"], json.dumps({**WHOLE}))
    assert order == ["the light is sunny", "I feel still", "I feel icy now", "I feel sunny"]


def test_what_he_said_long_ago_is_not_taken_up_again(here):
    assert SentenceJudge(_world(here, [(4 * 3600, *ONE[0][1:])])).request(NOW) is None


def test_without_a_known_feeling_there_is_no_verdict(here):
    db = _world(here, ONE)
    with sqlite3.connect(here / "data" / "consciousness.db") as con:
        con.execute("DELETE FROM epochs WHERE timestamp > ? AND timestamp < ?", (NOW - 86400, NOW))      # nothing is known of that moment
    assert SentenceJudge(db).request(NOW) is None


@pytest.mark.parametrize("said, field, kept", [
    ({"weakest": "storm"}, "weakest", ""),                          # does not stand in his sentence
    ({"weakest": "storm"}, "better", ""),                           # so there is nothing to put in its place
    ({"value": "inner_body.brightness"}, "value", ""),              # he has no such value
    ({"value": "inner_mind.social_will"}, "value", ""),             # his, but it was not among what he felt
    ({"better": "light"}, "better", ""),                            # the word itself
    ({"better": "glowxy"}, "better", ""),                           # no word
    ({"better": "bright light"}, "better", ""),                     # not one word
    ({"better": "icy"}, "better", ""),                              # its own feeling is against what he felt
    ({"better": "warmth"}, "better", "warmth"),                     # he does not have it yet: it stays
    ({}, "better", "glow"),
    ({"fits": 7}, "fits", 3), ({"fits": "much"}, "fits", None), ({"fits": True}, "fits", None),
    ({"whole": True}, "right", ""),                                 # a whole sentence needs no correction
    ({}, "right", "I feel the glow"),
])
def test_what_cannot_be_true_is_not_kept(here, said, field, kept):
    db = _world(here, ONE)
    judge = SentenceJudge(db)
    judge.request(NOW)
    judge.accept(ONE[0][1], json.dumps({**BROKEN, **said}))
    assert _verdicts(db)[ONE[0][1]][field] == kept


@pytest.mark.parametrize("answer", ["", "It is a lovely sentence!", "[1, 2]", '{"fits": 3}', '{"whole": "yes"}', '{"whole": 1}'])
def test_an_answer_without_a_verdict_is_no_verdict(here, answer):
    db = _world(here, ONE)
    judge = SentenceJudge(db)
    judge.request(NOW)
    assert judge.accept(ONE[0][1], answer) is None
    assert _verdicts(db)[ONE[0][1]] is None and judge.request(NOW) is not None


def test_an_answer_nobody_waits_for_is_not_kept(here):
    db = _world(here, ONE)
    assert SentenceJudge(db).accept(ONE[0][1], json.dumps(WHOLE)) is None
    assert _verdicts(db)[ONE[0][1]] is None


def test_a_word_he_was_missing_twice_becomes_his_wish(here):
    db = _world(here, [*ONE, (500, "I am sunny", "I am {ADJ}", ["sunny"], 3.0)])
    book = LessonBook(db)
    with sqlite3.connect(db) as con:
        con.execute("ALTER TABLE vocabulary ADD COLUMN meaning_contexts TEXT DEFAULT '[]'")          # as the language worker does
        con.execute("UPDATE composition_history SET verdict=? WHERE id=1", (json.dumps({**WHOLE, "better": "cold"}),))
    assert (book._wish(book._words()) or {}).get("topic") != "cold"
    with sqlite3.connect(db) as con:
        con.execute("UPDATE composition_history SET verdict=? WHERE id=2", (json.dumps({**WHOLE, "better": "cold"}),))
    assert book._wish(book._words()) == {"topic": "cold", "why": "wish"}


def test_the_praise_is_gone():
    assert "grammar" not in language_teacher.ALL_MODES
    teacher = language_teacher.LanguageTeacher()
    queue_ = [{"sentence": "I want explore", "confidence": 0.1, "words_used": ["explore"], "template": "L4", "level": 4}]
    assert "grammar" not in {teacher.select_mode(queue_, [{"word": w, "confidence": 0.5} for w in WORDS], {}) for _ in range(300)}


# ── through his language worker's own loop ──────────────────────────────────────────────────────────

@pytest.fixture
def running(here, monkeypatch):
    db = _world(here, [(300, "I am still", "I am {ADJ}", ["still"], 0.0), *ONE], now=time.time())
    con = sqlite3.connect(db)                                       # his memory is older than this code: the worker adds the column
    if "verdict" in {r[1] for r in con.execute("PRAGMA table_info(composition_history)")}:
        con.execute("ALTER TABLE composition_history DROP COLUMN verdict")
    con.commit()
    con.close()
    monkeypatch.setattr(dream_state_reader.DreamStateReader, "read", lambda self: {"is_dreaming": False, "cycle_count": 7})
    monkeypatch.setattr(language_pipeline, "should_bootstrap", lambda *a, **k: False)
    monkeypatch.setattr(language_worker, "JUDGE_EVERY_S", 1.0)
    started = []

    def start():
        inbox, sent = queue.Queue(), queue.Queue()
        loop = threading.Thread(target=language_worker.language_worker_main, daemon=True, args=(inbox, sent, "language", {"data_dir": str(here / "data")}))
        loop.start()

        def tell(msg_type, payload):
            inbox.put({"type": msg_type, "src": "test", "dst": "language", "ts": time.time(), "payload": payload})

        def got(msg_type, mode, count=1, seconds=20.0):
            end, found = time.time() + seconds, []
            while time.time() < end and len(found) < count:
                found = [m for m in list(sent.queue) if m["type"] == msg_type and m["payload"].get("mode") == mode]
                time.sleep(0.05)
            return found
        started.append((tell, loop))
        return tell, got, db
    yield start
    for tell, loop in started:
        tell(bus.MODULE_SHUTDOWN, {})
        loop.join(timeout=20)
        assert not loop.is_alive()


def test_the_worker_has_his_sentences_judged_and_he_hears_it(running):
    tell, got, db = running()
    said = {"I am still": WHOLE, "I feel sunny in the light": BROKEN}
    for i in (1, 2):
        asked = got(bus.LLM_TEACHER_REQUEST, "sentence", i)
        assert len(asked) == i and asked[-1]["dst"] == "llm"
        original = asked[-1]["payload"]["original"]
        tell(bus.LLM_TEACHER_RESPONSE, {"mode": "sentence", "original": original, "response": json.dumps(said[original])})
        heard = got(bus.TEACHER_SIGNALS, "sentence", i)
        assert len(heard) == i and heard[-1]["dst"] == "cognitive_worker"
        assert [s["concept"] for s in heard[-1]["payload"]["msl_signals"]] == ["YES" if said[original]["whole"] else "NO"]
    assert {s: v["whole"] for s, v in _verdicts(db).items()} == {"I am still": True, "I feel sunny in the light": False}
    with sqlite3.connect(db) as con:                                # a call as every other: it counts for the day
        assert con.execute("SELECT count(*) FROM teacher_sessions WHERE mode='sentence'").fetchone() == (2,)
        assert con.execute("SELECT correction FROM teacher_sessions WHERE original_sentence='I feel sunny in the light'").fetchone() == ("I feel the glow",)
    assert len(got(bus.LLM_TEACHER_REQUEST, "sentence", 3, 6.0)) == 2


def test_what_he_says_after_a_silence_is_judged_soon(running, monkeypatch):
    monkeypatch.setattr(language_worker, "JUDGE_EVERY_S", 600.0)
    monkeypatch.setattr(language_worker, "CHECK_EVERY_S", 1.0)
    with sqlite3.connect("data/inner_memory.db") as con:
        con.execute("UPDATE composition_history SET sentence=''")
    _, got, db = running()
    assert got(bus.LLM_TEACHER_REQUEST, "sentence", 1, 7.0) == []
    with sqlite3.connect(db) as con:
        con.execute("UPDATE composition_history SET sentence='I am still' WHERE id=1")
    assert len(got(bus.LLM_TEACHER_REQUEST, "sentence")) == 1


def test_every_part_of_the_worker_starts(running, caplog):
    """A part that does not start is only a warning in the log, and the worker goes on a slower way."""
    _, got, _ = running()
    assert got(bus.LLM_TEACHER_REQUEST, "sentence")
    assert [r.getMessage() for r in caplog.records if "init failed" in r.getMessage()] == []


def test_whole_but_not_what_he_felt_is_neither_yes_nor_no(running):
    tell, got, db = running()
    original = got(bus.LLM_TEACHER_REQUEST, "sentence")[0]["payload"]["original"]
    tell(bus.LLM_TEACHER_RESPONSE, {"mode": "sentence", "original": original, "response": json.dumps({**WHOLE, "fits": 1})})
    assert [m["payload"]["msl_signals"] for m in got(bus.TEACHER_SIGNALS, "sentence", 1, 4.0)] == []
    assert _verdicts(db)[original]["fits"] == 1


def test_a_teacher_who_does_not_answer_is_not_asked_again_at_once(running, monkeypatch):
    monkeypatch.setattr(language_worker, "JUDGE_EVERY_S", 60.0)
    _, got, _ = running()
    assert len(got(bus.LLM_TEACHER_REQUEST, "sentence")) == 1
    assert len(got(bus.LLM_TEACHER_REQUEST, "sentence", 2, 12.0)) == 1


def test_at_the_days_ceiling_nobody_is_judged(running, monkeypatch):
    monkeypatch.setattr(language_worker, "TEACHER_CALLS_A_DAY", 0)
    _, got, _ = running()
    assert got(bus.LLM_TEACHER_REQUEST, "sentence", 1, 8.0) == []
