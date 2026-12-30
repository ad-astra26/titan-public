"""Company, reach and discovery: somebody comes to him, his words reach somebody, he has found something."""
import json
import re
import sqlite3
import time
from pathlib import Path

import pytest

from titan_hcl.api.shm_reader_bank import ShmReaderBank
from titan_hcl.logic.outer_source_assembly import OuterHeavyStatsRefresher, OuterSourceContext, assemble_outer_sources
from titan_hcl.modules.knowledge_worker import _ensure_schema

REPO = Path(__file__).resolve().parents[1]
MINUTE, HOUR = 60.0, 3600.0


@pytest.fixture
def life(titan_data_dir):
    """The chat's own store and his knowledge, and what his outer spirit is given of them by the thread that looks
    once a minute.
    """
    chat = sqlite3.connect(titan_data_dir / "agno_sessions.db", isolation_level=None)
    chat.execute("CREATE TABLE titan_sessions (session_id TEXT PRIMARY KEY, user_id TEXT, runs JSON, updated_at BIGINT)")
    _ensure_schema(str(titan_data_dir / "inner_memory.db"))
    knows = sqlite3.connect(titan_data_dir / "inner_memory.db", isolation_level=None)
    started = time.time()       # agno gives every answer the time at which the program was loaded; the words carry their own

    class Life:
        def says(self, who, when, session=None, answer="Hello."):
            session = session or who
            row = chat.execute("SELECT runs FROM titan_sessions WHERE session_id = ?", (session,)).fetchone()
            runs = json.loads(json.loads(row[0])) if row else []
            runs.append({"created_at": int(started - 30 * 86400), "content": answer, "messages": [{"role": "user", "created_at": int(when), "content": "Hi"}]})
            chat.execute("INSERT OR REPLACE INTO titan_sessions VALUES (?, ?, ?, ?)", (session, who, json.dumps(json.dumps(runs)), int(when)))

        def learns(self, topic, new, used=None):
            knows.execute("INSERT INTO knowledge_concepts (topic, created_at, last_used_at) VALUES (?, ?, ?)", (topic, new, used))

        def feels(self) -> dict:
            looks = OuterHeavyStatsRefresher("T_LATELY", str(titan_data_dir), True)      # a new one each time: a restart loses nothing
            looks.look()
            ctx = OuterSourceContext(ShmReaderBank(titan_id="T_LATELY"), "T_LATELY", str(titan_data_dir), time.time(), heavy_stats=looks.cache)
            return assemble_outer_sources({"felt_lately"}, ctx)["felt_lately"]
    yield Life()
    chat.close()
    knows.close()


def test_somebody_comes_and_his_answer_reaches_them_and_both_fade(life, monkeypatch):
    now = time.time()
    assert life.feels() == {"company": 0.0, "reach": 0.0, "discovery": 0.0}
    life.says("ada", now)
    felt = life.feels()
    assert felt["company"] > 0.9 and felt["reach"] > 0.9 and felt["discovery"] == 0.0
    monkeypatch.setattr(time, "time", lambda: now + 6 * HOUR)
    later = life.feels()
    assert later["company"] < 0.01 and later["reach"] < 0.01


def test_more_words_of_the_same_talk_are_more_reach_but_nobody_new(life):
    now = time.time()
    for day in (2, 1):
        life.says("ada", now - day * 86400)
    life.says("ada", now - 11 * MINUTE)
    before = life.feels()
    for minute in range(10, 0, -1):
        life.says("ada", now - minute * MINUTE)
    after = life.feels()
    assert after["company"] <= before["company"]
    assert after["reach"] > before["reach"]


def test_a_friend_who_comes_back_into_the_same_session_has_come(life):
    """The companions keep one session for months."""
    now = time.time()
    for hours in (60, 50, 40, 30, 20, 10):
        for minute in range(5):
            life.says("ada", now - hours * HOUR + minute * MINUTE, session="for_ever")
    before = life.feels()
    life.says("ada", now, session="for_ever")
    assert life.feels()["company"] > before["company"] + 0.2


def test_where_few_people_write_somebody_who_comes_back_has_come(life):
    now = time.time()
    for hours in (69, 46, 23):
        life.says("ada", now - hours * HOUR)
    before = life.feels()
    life.says("ada", now)
    assert life.feels()["company"] > before["company"] + 0.2


def test_a_question_he_could_not_answer_reached_nobody(life):
    life.says("ada", time.time(), answer="")
    felt = life.feels()
    assert felt["reach"] == 0.0 and felt["company"] > 0.9


@pytest.mark.parametrize("new, used", [(0, None), (30, 0)])
def test_something_new_and_something_he_could_use_are_discoveries(life, new, used):
    now = time.time()
    life.learns("tides", now - new * 86400, None if used is None else now)
    assert 0.45 < life.feels()["discovery"] <= 0.5       # one of the two


def test_the_program_that_makes_his_spirit_reads_the_same_names():
    rust = (REPO / "titan-rust/crates/titan-outer-spirit-rs/src/tick_loop.rs").read_text()
    product = rust[:rust.index("#[cfg(test)]")]
    assert 'lookup_map(map, "felt_lately")' in product
    for place, name in ((6, "company"), (8, "reach"), (9, "discovery")):
        line = re.findall(rf"ananda\[{place}\] = ([^;]*);", product)[0]
        assert f'"{name}"' in line and "felt_lately" in line
    for lost in ("community_engagement_stats", "knowledge_requests_finalized", "felt_experiences_to_action_rate"):
        assert lost not in product
