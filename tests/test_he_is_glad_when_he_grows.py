"""His joy of growing: a word that is new, a word he has understood, a right answer about something he was
taught, and that he reads his own feelings better than ever before. Each is felt against what is usual for
him, and fades.
"""
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest

from tests.test_he_feels_through_the_door import NOW, _Life
from titan_hcl.api.shm_reader_bank import ShmReaderBank
from titan_hcl.logic import what_a_picture_says as reading
from titan_hcl.logic.inner_memory import InnerMemoryStore
from titan_hcl.logic.language_pipeline import update_language_stats
from titan_hcl.logic.language_state_publisher import LanguageStatePublisher
from titan_hcl.logic.lesson_book import _TABLES as LESSONS
from titan_hcl.logic.outer_source_assembly import OuterSourceContext, assemble_outer_sources

REPO = Path(__file__).resolve().parents[1]
HOUR = 3600.0


@pytest.fixture
def life(tmp_path, monkeypatch):
    """His real stores, and what his outer spirit is given of them."""
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path))
    path = str(tmp_path / "inner_memory.db")
    InnerMemoryStore(path)
    db = sqlite3.connect(path, isolation_level=None)
    db.executescript(LESSONS)

    class Life:
        def word(self, name, new=0.0, understood=0.0):
            db.execute("INSERT INTO vocabulary (word, word_type, created_at, grounded_at) VALUES (?, 'noun', ?, ?)", (name, new, understood))

        def answer(self, when, right=1, lesson=1):
            db.execute("INSERT INTO lesson_checks (lesson_id, topic, round, asked_at, candidates, expected, answer, is_right, answered_by) "
                       "VALUES (?, 'calm', 1, ?, '[]', 'still', 'still', ?, 'meaning')", (lesson, when, right))

        def lesson(self, when, right, highest_by_luck=0.53, spread=0.015):
            """One lesson in his sleep, with this score."""
            monkeypatch.setattr(reading, "learn", lambda now: {"right": right, "exchanged": highest_by_luck, "luck": spread, "pictures": 300, "at": when,
                                                               "lives": np.ones(3, bool)})
            reading.lesson()

        def felt(self) -> float:
            LanguageStatePublisher("T_GROWS").publish(update_language_stats(path))
            return assemble_outer_sources({"vocab_stats"}, OuterSourceContext(
                ShmReaderBank(titan_id="T_GROWS"), "T_GROWS", str(tmp_path), time.time()))["vocab_stats"]["growth_share"]
    yield Life()
    db.close()


@pytest.mark.parametrize("happens", ["a new word", "a word understood", "a right answer"])
def test_each_way_of_growing_is_felt_and_fades(life, monkeypatch, happens):
    now = time.time()
    assert life.felt() == 0.0
    if happens == "a right answer":
        life.answer(now)
    else:
        life.word("river", **{"new" if happens == "a new word" else "understood": now})
    assert 0.3 < life.felt() <= 1 / 3        # one of the three joys, the other two are silent
    monkeypatch.setattr(time, "time", lambda: now + 6 * HOUR)
    assert life.felt() < 0.01


@pytest.mark.parametrize("right, lesson", [(0, 1), (1, None)])
def test_a_wrong_answer_and_a_question_nobody_taught_are_no_growth(life, right, lesson):
    life.answer(time.time(), right, lesson)
    assert life.felt() == 0.0


def test_the_program_that_makes_his_spirit_reads_the_same_name():
    """Python hands it on, Rust makes the value of it; a name only one of them knows is silently a zero."""
    rust = (REPO / "titan-rust/crates/titan-outer-spirit-rs/src/tick_loop.rs").read_text()
    product = rust[:rust.index("#[cfg(test)]")]
    line = re.findall(r"ananda\[7\] = ([^;]*);", product)[0]
    assert '"growth_share"' in line and "vocab_stats" in line
    for lost in ("composition_level_24h_ago", "producible_delta_24h", "distinct_fired_24h"):
        assert lost not in product, f"{lost} is written by nobody"


def test_he_is_glad_when_he_reads_himself_better_than_ever_before(life, monkeypatch):
    now = time.time()
    day = 24 * HOUR
    scores = [(0.52, False), (0.57, True), (0.58, False), (0.56, False), (0.583, False), (0.586, True), (0.55, False), (0.60, False), (0.602, True)]
    for n, (score, glad) in enumerate(scores):
        at = now + n * day
        monkeypatch.setattr(time, "time", lambda at=at: at + 60)
        life.lesson(at, score)
        # From the second on also what came before is in his usual; a day later nothing of it is left.
        assert (life.felt() > 0.2) == glad, f"lesson {n + 1}, {score:.1%}: {life.felt():.3f}"
    monkeypatch.setattr(time, "time", lambda: at + 2 * HOUR)
    assert 0.05 < life.felt() < 0.2
    monkeypatch.setattr(time, "time", lambda: at + 6 * HOUR)
    assert life.felt() < 0.01


def test_that_joy_comes_on_top_and_never_makes_the_others_smaller(life, monkeypatch):
    now = time.time()
    for k in range(40):
        life.word(f"word{k}", new=now - k * HOUR, understood=now - k * HOUR - 600)
        life.answer(now - k * HOUR - 1200)
    usual = life.felt()
    assert 0.3 < usual < 0.7
    life.lesson(now - 5 * HOUR, 0.50)          # no joy in this one
    assert life.felt() == pytest.approx(usual, abs=0.01)
    life.lesson(now, 0.60)
    assert life.felt() == pytest.approx(usual + (1 - usual) / 4, abs=0.01)


def test_a_lesson_kept_before_this_joy_existed_is_no_hindrance(life, tmp_path):
    (tmp_path / "his_reading").mkdir()
    np.savez(tmp_path / "his_reading" / "20260101_000000.npz", right=0.58, exchanged=0.53, at=time.time() - HOUR)
    assert life.felt() == 0.0
    life.lesson(time.time(), 0.59)
    assert life.felt() > 0.2


def test_a_broken_lesson_takes_neither_his_joy_nor_his_mark(life, tmp_path):
    now = time.time()
    life.lesson(now - 24 * HOUR, 0.60)
    (tmp_path / "his_reading" / time.strftime("%Y%m%d_%H%M%S.npz", time.gmtime(now - 60))).write_bytes(b"PK broken")
    life.lesson(now - 30, 0.59)
    assert life.felt() < 0.01           # he still knows that he was better
    life.lesson(now, 0.62)
    assert life.felt() > 0.2


def test_the_spread_of_luck_comes_from_the_lesson_itself(tmp_path, monkeypatch):
    """It is how far the tries with exchanged pictures lie apart: the highest of forty is about two of it above one
    half.
    """
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path))
    _Life(tmp_path, true=False)
    known = reading.learn(NOW)
    assert 1.0 < (known["exchanged"] - 0.5) / known["luck"] < 4.0
