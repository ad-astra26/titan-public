"""A lesson about a word leaves its meaning behind, and he has only learned it when he finds a relative of the
word later, by himself.
"""
from __future__ import annotations

import json
import queue
import random
import sqlite3
import threading
import time

import pytest

from titan_hcl import bus
from titan_hcl.logic import dream_state_reader, language_pipeline, language_teacher, lexicon
from titan_hcl.logic.inner_memory import InnerMemoryStore
from titan_hcl.logic.lesson_book import DAY, LessonBook
from titan_hcl.modules import language_worker
from titan_hcl.utils import maker_notify

# word → (kind, what a lesson about it links it to)
WORDS = {
    "quiet": ("adjective", ["calm", "soft", "sleep"]), "still": ("adjective", ["calm", "sleep", "deep"]),
    "silent": ("adjective", ["calm", "soft", "deep"]), "sharp": ("adjective", ["knife", "cut"]), "wet": ("adjective", ["rain", "river"]),
    "sweet": ("adjective", ["honey", "fruit"]), "heavy": ("adjective", ["stone", "iron"]), "happy": ("adjective", ["smile", "joy"]),
    "big": ("adjective", []), "large": ("adjective", []), "calm": ("noun", []), "soft": ("adjective", []), "deep": ("adjective", []),
    "sleep": ("noun", []), "loud": ("adjective", []), "when": ("adverb", []), "there": ("adverb", []), "is": ("auxiliary", []),
}
LESSON = ("EXPLANATION: when there is calm sleep\nASSOCIATIONS: calm(SIMILAR), soft(SIMILAR), sleep(CAUSE_EFFECT), loud(OPPOSITE)\n"
          "CONTEXTS: a deep sleep | a calm river")


def _memory(folder, words=WORDS, confidence=0.4, but=()):
    (folder / "data").mkdir(exist_ok=True)
    db = folder / "data" / "inner_memory.db"
    InnerMemoryStore(str(db))
    con = sqlite3.connect(db)
    for column in ("sensory_context TEXT DEFAULT '[]'", "meaning_contexts TEXT DEFAULT '[]'", "cross_modal_conf REAL DEFAULT 0.0"):
        con.execute(f"ALTER TABLE vocabulary ADD COLUMN {column}")          # the worker adds these when it starts
    for i, (w, (kind, links)) in enumerate(words.items()):
        meaning = [{"associations": [[x, "SIMILAR"] for x in links]}] if links and w not in but else []
        con.execute("INSERT INTO vocabulary (word, word_type, confidence, created_at, times_produced, felt_tensor, meaning_contexts) "
                    "VALUES (?, ?, ?, 1.0, ?, ?, ?)", (w, kind, confidence, 100 - i, json.dumps([0.5] * 130), json.dumps(meaning)))
    con.commit()
    con.close()
    return db


def _row(db, sql, *args):
    con = sqlite3.connect(db)
    try:
        return con.execute(sql, args).fetchone()
    finally:
        con.close()


@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path / "data"))
    random.seed(3)
    return LessonBook(str(_memory(tmp_path, but=("quiet",))))


def _teach(book, word="quiet", answer=LESSON, now=1000.0):
    book.open = {"topic": word, "why": "need", "kind": "adjective"}
    return book.accept(word, answer, now=now)


RELATIVE = {"kind": "relative", "candidates": ["still", "sharp", "sweet", "heavy"], "expected": "still", "text": None}
# What the dictionary says about these words, in words he has.
SAYS = {"quiet": "free of noise when calm and in deep sleep", "sharp": "big and loud", "wet": "large and deep", "sweet": "happy and soft",
        "heavy": "big and large", "big": "calm sleep", "large": "a sweet sleep", "deep": "wet and heavy", "soft": "sweet and happy",
        "loud": "sharp and heavy"}


@pytest.fixture
def dictionary(monkeypatch):
    monkeypatch.setattr(lexicon, "explanations", lambda word, kind: (SAYS[word],) if word in SAYS else ())


def _after_a_dream(book, dream=100):
    """The minute look before the dream, and the one after it."""
    con = sqlite3.connect(book.db_path)
    con.execute("UPDATE lessons SET due_dream=NULL")
    con.commit()
    con.close()
    assert book.ask_due(now=5000.0, dream=dream) == []
    return book.ask_due(now=5000.0, dream=dream + 1)


# ── through his language worker's own loop ──────────────────────────────────────────────────────────

@pytest.fixture
def running(tmp_path, monkeypatch):
    """The worker as the product starts it: a lesson is due at once, and the teacher picks the lesson about a
    meaning.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path / "data"))
    db = _memory(tmp_path, but=("quiet",))
    dream = {"is_dreaming": False, "cycle_count": 7, "last_transition_ts": 0.0}
    monkeypatch.setattr(dream_state_reader.DreamStateReader, "read", lambda self: dict(dream))
    monkeypatch.setattr(language_teacher.LanguageTeacher, "select_mode", lambda self, *a, **k: "meaning")
    monkeypatch.setattr(language_pipeline, "should_bootstrap", lambda *a, **k: False)       # he is past his first words
    monkeypatch.setattr(language_worker, "CHECK_EVERY_S", 0.5)
    monkeypatch.setattr(language_worker, "WEEK_LOOKED_AT_EVERY_S", 0.5)
    monkeypatch.setattr(language_worker, "AGAIN_EVERY_S", 0.5)
    (tmp_path / "data" / "teacher_state.json").write_text(json.dumps({
        "compositions_since": 9, "last_fire_time": time.time() - 90000, "queue": [{"sentence": "I am quiet", "words_used": ["quiet"]}]}))
    inbox, sent = queue.Queue(), queue.Queue()
    loop = threading.Thread(target=language_worker.language_worker_main, daemon=True,
                            args=(inbox, sent, "language", {"data_dir": str(tmp_path / "data")}))
    loop.start()

    def tell(msg_type, payload):
        inbox.put({"type": msg_type, "src": "test", "dst": "language", "ts": time.time(), "payload": payload})

    def wait(what, seconds=20.0):
        end = time.time() + seconds
        while time.time() < end:
            if (found := what()):
                return found
            time.sleep(0.05)
        return None

    yield tell, wait, sent, db, dream
    tell(bus.MODULE_SHUTDOWN, {})
    loop.join(timeout=20)
    assert not loop.is_alive()


def test_a_lesson_leaves_a_meaning_and_only_a_dream_and_a_right_answer_make_it_learned(running):
    tell, wait, sent, db, dream = running
    request = wait(lambda: next((m["payload"] for m in list(sent.queue) if m["type"] == bus.LLM_TEACHER_REQUEST and m["payload"]["mode"] != "felt_word"), None))
    assert request["mode"] == "meaning"
    word = request["original"]
    assert word == "quiet" and "calm" in request["prompt"]          # used most, and a relative of words that have a meaning
    tell(bus.LLM_TEACHER_RESPONSE, {"mode": "meaning", "original": word, "response": LESSON})
    assert wait(lambda: _row(db, "SELECT 1 FROM lessons WHERE topic='quiet'"))
    meaning = json.loads(_row(db, "SELECT meaning_contexts FROM vocabulary WHERE word='quiet'")[0])[-1]
    assert ["calm", "SIMILAR"] in meaning["associations"] and meaning["explanation"] == "when there is calm sleep"

    dream["last_transition_ts"] = time.time() + 1                   # the dream worker started again: that is no dream
    assert wait(lambda: _row(db, "SELECT due_dream FROM lessons")[0] == 8)
    tell(bus.EPOCH_TICK, {})
    time.sleep(1.5)                                                 # awake all the time: nobody asks
    assert _row(db, "SELECT count(*) FROM lesson_checks")[0] == 0
    assert _row(db, "SELECT passed FROM lessons")[0] == 0
    before = _row(db, "SELECT confidence FROM vocabulary WHERE word='quiet'")[0]
    dream["cycle_count"] += 1                                       # he has slept and is awake again
    assert wait(lambda: _row(db, "SELECT count(*) FROM lesson_checks WHERE lesson_id IS NULL")[0])
    expected, answer, right, how = _row(db, "SELECT expected, answer, is_right, answered_by FROM lesson_checks WHERE topic='quiet'")
    assert (expected in ("still", "silent"), answer, right, how) == (True, expected, 1, "meaning")
    assert _row(db, "SELECT passed, state FROM lessons") == (1, "taught")
    assert _row(db, "SELECT confidence FROM vocabulary WHERE word='quiet'")[0] == pytest.approx(before + 0.3 * (1 - before))
    # the row is written first, the message is sent after it
    assert wait(lambda: any("YES" in str(m["payload"]["msl_signals"]) for m in list(sent.queue) if m["type"] == bus.TEACHER_SIGNALS))


def test_a_wrong_answer_brings_a_new_lesson_at_once_unless_the_days_calls_are_used_up(running, monkeypatch):
    tell, wait, sent, db, dream = running
    asked = lambda: [m["payload"] for m in list(sent.queue) if m["type"] == bus.LLM_TEACHER_REQUEST and m["payload"]["mode"] == "meaning"]
    assert wait(asked)
    monkeypatch.setattr(LessonBook, "choose", lambda self, word, asked: ("a wrong one", "meaning"))
    monkeypatch.setattr(language_worker, "TEACHER_CALLS_A_DAY", 1)
    tell(bus.LLM_TEACHER_RESPONSE, {"mode": "meaning", "original": "quiet", "response": LESSON})
    assert wait(lambda: _row(db, "SELECT due_dream FROM lessons WHERE due_dream=8"))
    dream["cycle_count"] += 1
    assert wait(lambda: _row(db, "SELECT 1 FROM lessons WHERE state='again'"))
    time.sleep(2.5)
    assert len(asked()) == 1                                        # this lesson was the one call of the day
    monkeypatch.setattr(language_worker, "TEACHER_CALLS_A_DAY", 150)
    assert wait(lambda: len(asked()) == 2, 5.0)                     # the next ordinary lesson would come in 20 minutes
    assert asked()[1]["original"] == "quiet" and "when there is calm sleep" in asked()[1]["prompt"]


def test_the_worker_sends_the_weekly_report_once_the_first_week_is_over(running, monkeypatch):
    _, wait, _, db, _ = running
    reports = []
    monkeypatch.setattr(maker_notify, "notify_maker", lambda *a, **k: reports.append((a, k)))
    assert wait(lambda: _row(db, "SELECT count(*) FROM sqlite_master WHERE name='lessons'")[0])
    con = sqlite3.connect(db)
    con.execute("INSERT INTO lessons (teacher, topic, why, taught_at, state) VALUES ('language', 'sharp', 'need', ?, 'kept')",
                (time.time() - 8 * DAY,))
    con.commit()
    con.close()
    assert wait(lambda: reports)
    (what, _, text), how = reports[0]
    assert what == "teachers_week" and "What I learned this week" in text and how["cooldown_s"] > 6.9 * DAY


# ── the book ────────────────────────────────────────────────────────────────────────────────────────

def test_what_the_lesson_said_directly_does_not_answer_the_question(book):
    """Else the check would only ask whether the lesson was written down."""
    assert _teach(book, answer="EXPLANATION: x\nASSOCIATIONS: still(SIMILAR), wet(COMPONENT), happy(COMPONENT)")
    assert book.choose("quiet", RELATIVE)[1] == "feeling"
    assert book.choose("silent", RELATIVE) == ("still", "meaning")      # these two share calm and deep


def test_a_word_nobody_taught_is_asked_beside_each_taught_one_and_is_not_changed_by_it(book):
    _teach(book)
    done = _after_a_dream(book)
    assert [d["taught"] for d in done] == [True, False]
    other = done[1]["topic"]
    assert other in ("big", "large")
    assert _row(book.db_path, "SELECT confidence FROM vocabulary WHERE word=?", other)[0] == 0.4


def test_every_question_has_four_words_of_one_kind_and_one_relative(book):
    _teach(book)
    for _ in range(40):
        q = book.question("quiet", taught=True)
        assert len(set(q["candidates"])) == 4 and q["expected"] in lexicon.close("quiet")
        assert [c for c in q["candidates"] if c in lexicon.close("quiet") | lexicon.opposite("quiet")] == [q["expected"]]


def test_he_is_asked_after_his_first_second_fourth_eighth_and_thirtieth_dream(book, dictionary):
    _teach(book)
    assert book.ask_due(now=1100.0, dream=100) == []                 # he has not slept yet
    asked = [n for n in range(1, 40) for again in (1, 2) if book.ask_due(now=1100.0 + n, dream=100 + n)]
    assert asked == [1, 2, 4, 8, 30]                                 # and never twice after one dream
    assert _row(book.db_path, "SELECT passed, state FROM lessons") == (5, "kept")


def test_each_question_about_a_word_is_of_another_kind_and_the_untaught_word_gets_the_same(book, dictionary):
    _teach(book)
    book.ask_due(now=1100.0, dream=100)
    con = sqlite3.connect(book.db_path)
    for n in (1, 2, 4, 8):
        assert len(book.ask_due(now=1100.0 + n, dream=100 + n)) == 2
    rows = con.execute("SELECT kind, expected, text, candidates, answered_by, is_right FROM lesson_checks WHERE lesson_id IS NOT NULL ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["relative", "opposite", "word", "explanation"]
    assert {rows[0][1], rows[1][1]} == {"still", "silent"}           # no opposite of it was taught: the other close word, not the same one
    assert rows[2][1:3] == ("quiet", SAYS["quiet"]) and rows[3][1] == SAYS["quiet"] and len(set(json.loads(rows[3][3]))) == 4
    assert all(r[4:] == ("meaning", 1) for r in rows)
    assert [k for k, in con.execute("SELECT kind FROM lesson_checks WHERE lesson_id IS NULL ORDER BY id")] == [r[0] for r in rows]
    con.close()


def test_the_second_question_is_its_opposite_when_he_was_taught_that_word(book, dictionary):
    _teach(book, "loud", LESSON)
    _teach(book, "soft", LESSON.replace("soft(SIMILAR)", "deep(COMPONENT)"))
    q = book.question("loud", True, kinds=("opposite",))
    assert q["expected"] == "soft"                                   # though the lesson called it something else


def test_a_close_word_he_already_found_is_not_asked_again_and_an_opposite_comes_before_a_close_word(book, dictionary, monkeypatch):
    _teach(book)
    found = frozenset({("relative", "still")})
    assert {book.question("quiet", True, kinds=("opposite",), had=found)["expected"] for _ in range(30)} == {"silent"}
    _teach(book, "loud", LESSON.replace("loud(OPPOSITE)", "deep(COMPONENT)"))
    monkeypatch.setattr(lexicon, "opposite", lambda word: frozenset({"loud"}) if word == "quiet" else frozenset())
    assert {book.question("quiet", True, kinds=("opposite",))["expected"] for _ in range(30)} == {"loud"}


def test_a_close_word_that_has_to_be_asked_again_is_not_counted_as_an_opposite(book):
    _teach(book)
    found = frozenset({("relative", "still"), ("relative", "silent")})
    q = book.question("quiet", True, kinds=("opposite", "relative"), had=found)
    assert q["kind"] == "relative" and q["expected"] in ("still", "silent")


def test_no_wrong_answer_stands_in_the_explanation_he_is_read(book, monkeypatch):
    says = {"quiet": ("calm sleep",)}
    monkeypatch.setattr(lexicon, "explanations", lambda word, kind: says.get(word, ()))
    _teach(book)
    ask = lambda: {c for _ in range(40) for c in LessonBook(book.db_path).question("quiet", True, kinds=("word",))["candidates"]}
    assert "sharp" in ask()
    says["quiet"] = ("not sharp in calm sleep",)
    assert "sharp" not in ask()


def test_a_repeat_whose_lesson_could_not_be_used_does_not_hold_up_the_next_one(book, monkeypatch):
    _teach(book)
    _teach(book, "loud", LESSON.replace("loud(OPPOSITE)", "deep(COMPONENT)"), now=2000.0)
    con = sqlite3.connect(book.db_path)
    con.execute("UPDATE lessons SET state='again'")
    con.commit()
    con.close()
    assert book.repeat()["topic"] == "quiet"
    assert not _teach(book, "quiet", "I do not know.")
    assert book.repeat()["topic"] == "loud"


def test_an_explanation_that_names_the_word_or_has_too_few_of_his_words_is_not_read_to_him(book, monkeypatch):
    says = {"quiet": ("quietly calm in deep sleep", "of a calm xylophone")}
    monkeypatch.setattr(lexicon, "explanations", lambda word, kind: says.get(word, (SAYS[word],) if word in SAYS else ()))
    _teach(book)
    assert book.question("quiet", True, kinds=("word", "explanation")) is None
    says["quiet"] += ("calm and deep",)
    book = LessonBook(book.db_path)
    assert book.question("quiet", True, kinds=("word",))["text"] == "calm and deep"


def test_a_word_without_a_close_relative_is_taught_and_asked_through_its_explanation(book, monkeypatch):
    says = SAYS
    monkeypatch.setattr(lexicon, "explanations", lambda word, kind: (says[word],) if word in says else ())
    monkeypatch.setattr(lexicon, "close", lambda word: frozenset())
    assert book.next_lesson()["topic"] == "quiet"
    _teach(book)
    assert _after_a_dream(book)[0]["kind"] == "word"


def test_the_dictionary_explains_his_words():
    assert "noise" in " ".join(lexicon.explanations("quiet", "adjective"))
    assert lexicon.explanations("sky", "adverb") == () and lexicon.explanations("xylophonish", "noun") == ()


def test_a_book_from_before_the_dreams_were_counted_goes_on(tmp_path, monkeypatch, book):
    con = sqlite3.connect(book.db_path)
    con.executescript("DROP TABLE lessons; DROP TABLE lesson_checks;"
                      "CREATE TABLE lessons (id INTEGER PRIMARY KEY AUTOINCREMENT, teacher TEXT NOT NULL, topic TEXT NOT NULL, why TEXT NOT NULL,"
                      " taught_at REAL NOT NULL, tries INTEGER NOT NULL DEFAULT 1, passed INTEGER NOT NULL DEFAULT 0,"
                      " state TEXT NOT NULL DEFAULT 'taught', explanation TEXT, UNIQUE (teacher, topic));"
                      "CREATE TABLE lesson_checks (id INTEGER PRIMARY KEY AUTOINCREMENT, lesson_id INTEGER, topic TEXT NOT NULL, round INTEGER NOT NULL,"
                      " asked_at REAL NOT NULL, candidates TEXT NOT NULL, expected TEXT NOT NULL, answer TEXT NOT NULL, is_right INTEGER NOT NULL,"
                      " answered_by TEXT NOT NULL);")
    con.close()
    again = LessonBook(book.db_path)
    _teach(again)
    assert _after_a_dream(again)[0]["right"]


def test_an_unknown_or_lost_number_of_dreams_stops_nothing_for_good(book):
    _teach(book)
    assert book.ask_due(now=1.0, dream=0) == [] and _row(book.db_path, "SELECT due_dream FROM lessons") == (None,)
    book.ask_due(now=1.0, dream=5000)
    assert book.ask_due(now=2.0, dream=3) == []                      # his state was lost and he counts from the start again
    assert book.ask_due(now=3.0, dream=4)


def test_a_miss_brings_the_word_back_keeps_what_was_passed_and_three_in_a_row_leave_it_stuck(book, monkeypatch):
    _teach(book)
    assert _after_a_dream(book)[0]["right"]
    monkeypatch.setattr(book, "choose", lambda word, asked: ("a wrong one", "meaning"))
    before = _row(book.db_path, "SELECT confidence FROM vocabulary WHERE word='quiet'")[0]
    for n in (1, 2, 3):
        done = _after_a_dream(book, 200 + 10 * n)
        assert (done[0]["right"], done[0]["round"]) == (False, 2)    # the round he missed, not the first one again
        assert _row(book.db_path, "SELECT passed FROM lessons") == (1,)
        if n < 3:
            assert book.repeat()["topic"] == book.next_lesson()["topic"] == "quiet"
            assert book.open["earlier"] == "when there is calm sleep"
            _teach(book, now=1000.0 * n)
    assert book.repeat() is None and book.next_lesson()["topic"] != "quiet"
    assert _row(book.db_path, "SELECT tries, state FROM lessons WHERE topic='quiet'") == (3, "stuck")
    assert _row(book.db_path, "SELECT confidence FROM vocabulary WHERE word='quiet'")[0] == pytest.approx(before * 0.7 ** 3)


def test_a_right_answer_forgets_the_misses_before_it(book, monkeypatch):
    _teach(book)
    right = book.choose
    for n in range(3):
        monkeypatch.setattr(book, "choose", lambda word, asked: ("a wrong one", "meaning"))
        assert _after_a_dream(book, 100 + 20 * n)[0]["right"] is False
        assert book.repeat()
        _teach(book)
        monkeypatch.setattr(book, "choose", right)
        assert _after_a_dream(book, 110 + 20 * n)[0]["right"]
    assert _row(book.db_path, "SELECT passed, state FROM lessons") == (3, "taught")


def test_a_teachers_explanation_is_checked_before_it_is_stored(book):
    _teach(book, answer="EXPLANATION: a hush without xylophones\nASSOCIATIONS: calm(SIMILAR), soft(SIMILAR), hush(SIMILAR), quiet(SIMILAR), "
                        "still(OPPOSITE), noisy(SIMILAR)")
    meaning = json.loads(_row(book.db_path, "SELECT meaning_contexts FROM vocabulary WHERE word='quiet'")[0])[-1]
    assert meaning["associations"] == [["calm", "SIMILAR"], ["soft", "SIMILAR"]] and meaning["explanation"] == ""
    assert _teach(book, "sweet", "ASSOCIATIONS: xylophone(SIMILAR), calm(SIMILAR)") is None          # too little is left: no lesson
    assert _row(book.db_path, "SELECT count(*) FROM lessons")[0] == 1


def test_every_third_lesson_is_a_word_he_met_and_did_not_know(book, tmp_path):
    con = sqlite3.connect(book.db_path)
    con.execute("CREATE TABLE IF NOT EXISTS knowledge_concepts (topic TEXT, summary TEXT)")
    con.execute("INSERT INTO knowledge_concepts VALUES ('x', 'an enormous house')")
    con.commit()
    con.close()
    con = sqlite3.connect(tmp_path / "data" / "memory_nodes.db")
    con.execute("CREATE TABLE memory_nodes (id INTEGER, user_prompt TEXT)")
    con.executemany("INSERT INTO memory_nodes VALUES (?, ?)", [(1, "Leo saw an enormous stone"), (2, "Leo has a big house"), (3, "a huge x")])
    con.commit()
    con.close()
    _teach(book, "quiet", now=1.0)
    _teach(book, "sweet", now=2.0)
    lesson = book.next_lesson()
    assert (lesson["topic"], lesson["why"]) == ("enormous", "wish")            # twice met; "leo" is a name
    new = book.accept("enormous", LESSON, now=3.0)
    assert new["new"] and _row(book.db_path, "SELECT word_type, confidence FROM vocabulary WHERE word='enormous'") == ("adjective", 0.15)
    assert book._wish(book._words()) is None                                   # "huge" he met only once
    assert book.next_lesson()["why"] == "need"


def test_a_question_that_cannot_be_asked_fairly_waits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path / "data"))
    few = {w: v for w, v in WORDS.items() if w not in ("sharp", "wet", "sweet")}
    book = LessonBook(str(_memory(tmp_path, few, but=("quiet",))))
    _teach(book)
    assert _after_a_dream(book) == []
    assert _row(book.db_path, "SELECT passed, tries, state FROM lessons") == (0, 1, "taught")
    assert "wait" in book.week(now=5000.0)


# ── use is not knowledge ────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("before, after", [(0.3, 0.32), (0.49, 0.5), (0.5, 0.5), (0.9, 0.9), (1.0, 1.0)])
def test_speaking_a_word_lifts_it_to_half_at_most(tmp_path, monkeypatch, before, after):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path / "data"))
    db = _memory(tmp_path, {"quiet": ("adjective", [])}, confidence=before)
    language_pipeline.update_vocabulary_after_speak(str(db), None, "quiet")
    assert _row(db, "SELECT confidence FROM vocabulary")[0] == pytest.approx(after)


@pytest.mark.parametrize("before, delta, after", [(0.3, 0.1, 0.4), (0.45, 0.1, 0.5), (0.3, -0.05, 0.25), (0.8, 0.1, 0.8), (0.8, -0.05, 0.8)])
def test_the_concept_network_moves_a_words_confidence_only_below_half(tmp_path, monkeypatch, before, delta, after):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path / "data"))
    db = _memory(tmp_path, {"quiet": ("adjective", [])}, confidence=before)
    action = type("Action", (), {"confidence_delta": delta, "tensor_plasticity": 0.0, "action_name": "reinforce"})()
    assert language_pipeline.apply_grounding_action_to_db(str(db), "quiet", action)
    assert _row(db, "SELECT confidence FROM vocabulary")[0] == pytest.approx(after)


# ── the week ────────────────────────────────────────────────────────────────────────────────────────

def test_the_weekly_report_shows_the_untaught_words_beside_the_taught_ones(book):
    _teach(book, now=1000.0)
    _after_a_dream(book)
    text = book.week(now=6000.0)
    assert "1 word" in text and "1 of 1" in text and "nobody taught" in text and "luck" in text and "quiet" in text
    assert book.week_is_over(now=6000.0) is False and book.week_is_over(now=1000.0 + 7 * DAY) is True
