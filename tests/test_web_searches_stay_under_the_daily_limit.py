"""At most 40 searches in any 24 hours leave through the shared proxy account, counted across every process."""
from __future__ import annotations

import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from test_one_honest_web_search_client import _search, stand_in_world
from titan_hcl.logic import web_search_client as wsc

pytestmark = pytest.mark.usefixtures("titan_data_dir")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def world(monkeypatch):
    return stand_in_world(monkeypatch)


def _fill(n: int, age_s: float = 60.0) -> None:
    wsc._take_a_place()
    with sqlite3.connect(wsc._count_db()) as c:
        c.execute("DELETE FROM web_search_log")
        c.executemany("INSERT INTO web_search_log(ts) VALUES (?)", [(time.time() - age_s,)] * n)


def _count() -> int:
    with sqlite3.connect(wsc._count_db()) as c:
        return c.execute("SELECT COUNT(*) FROM web_search_log").fetchone()[0]


def test_each_search_is_counted_once(world):
    _search()
    _search()
    assert _count() == 2 == len(world.searches())


def test_the_41st_search_in_24_hours_is_not_sent_and_the_subjects_page_still_answers(world):
    _fill(wsc.SEARCHES_PER_DAY)
    answer = _search()
    assert world.searches() == [], "a search past the limit reached the search service"
    assert [r["title"] for r in answer.rows] == ["Charles Bridge"]
    assert "40 web searches" in answer.not_searched, "the answer hides that the web was not searched"
    assert _count() == wsc.SEARCHES_PER_DAY == 40


def test_past_the_limit_with_no_subject_the_reason_is_the_limit(world):
    _fill(wsc.SEARCHES_PER_DAY)
    world.subject = "NONE"
    with pytest.raises(wsc.CouldNotLook, match="40 web searches"):
        _search()


def test_a_search_older_than_24_hours_frees_its_place(world):
    _fill(wsc.SEARCHES_PER_DAY, age_s=24 * 3600 + 5)
    _search()
    assert len(world.searches()) == 1


def test_two_searches_that_meet_at_the_last_free_place_do_not_both_take_it(monkeypatch):
    """The collision is forced: a rival tries to take a place exactly between our look and our taking."""
    _fill(wsc.SEARCHES_PER_DAY - 1)
    real, rivals, took = sqlite3.connect, [], {}

    class MeetsARival(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql.startswith("INSERT") and not rivals:
                rivals.append(threading.Thread(target=lambda: took.update(rival=wsc._take_a_place())))
                rivals[0].start()
                rivals[0].join(timeout=0.5)     # it finishes here only if nothing holds it back
            return super().execute(sql, *args)

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: real(*a, **{**kw, "factory": MeetsARival}))
    took["ours"] = wsc._take_a_place()
    rivals[0].join(timeout=10)
    assert sorted(took.values()) == [False, True] and _count() == wsc.SEARCHES_PER_DAY, took


RACER = """
import sys, time
from titan_hcl.logic import web_search_client as wsc
time.sleep(max(0.0, float(sys.argv[1]) - time.time()))
print("took", sum(wsc._take_a_place() for _ in range(10)))
"""


def test_eight_processes_racing_never_take_more_than_the_limit():
    _fill(20)
    start = str(time.time() + 4)     # all are imported and waiting by then
    ps = [subprocess.Popen([sys.executable, "-c", RACER, start], cwd=ROOT, stdout=subprocess.PIPE, text=True)
          for _ in range(8)]
    got = [int(p.communicate(timeout=40)[0].rsplit("took", 1)[1]) for p in ps]
    assert sum(got) == 20 and _count() == 40, f"80 tries on 20 free places took {sum(got)}: {got}"
    assert sum(1 for g in got if g) > 1, f"only one process got a place — they never raced: {got}"


def test_a_count_that_cannot_be_kept_sends_nothing_and_says_so(world, monkeypatch, tmp_path):
    world.subject = "NONE"
    monkeypatch.setattr(wsc, "_count_db", lambda: str(tmp_path / "no" / "such" / "dir" / "c.db"))
    with pytest.raises(wsc.CouldNotLook, match="count"):
        _search()
    assert world.searches() == []


def test_the_research_cache_and_the_count_live_in_one_file_without_disturbing_each_other(world):
    from titan_hcl.logic.knowledge_cache import KnowledgeCache
    cache = KnowledgeCache(db_path=wsc._count_db(), size_cap=5)
    _search()
    cache.evict_expired()
    assert _count() == 1
