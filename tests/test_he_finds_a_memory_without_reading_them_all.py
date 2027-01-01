"""Before every answer he looks things up in his stores. The work of one look must not grow with all he has ever
lived.
"""
import logging
import re
import time
from pathlib import Path

import pytest

from titan_hcl.logic.chain_archive import ChainArchive
from titan_hcl.logic.episodic_memory import EpisodicMemory
from titan_hcl.logic.experience_orchestrator import ExperienceOrchestrator
from titan_hcl.logic.inner_memory import InnerMemoryStore
from titan_hcl.logic.verified_context_builder import ParsedQuery, StoreRouter

DAY, LIVED = 86400, 20000           # one thing in five minutes
STORES = {
    "chain_archive": ("inner_memory.db", lambda path: ChainArchive(path), "chain_archive",
                      "source, chain_sequence, chain_length, confidence, outcome_score, epoch_id, created_at", lambda score, at: ("main", "[]", 3, 0.5, score, 1, at)),
    "episodic_memory": ("episodic_memory.db", lambda path: EpisodicMemory(path), "episodic_memory",
                        "event_type, significance, created_at", lambda score, at: ("first_time", score, at)),
    "experience_records": ("experience_orchestrator.db", lambda path: ExperienceOrchestrator(db_path=path), "experience_records",
                           "domain, perception_key, inner_state_hash, inner_state, hormonal_snapshot, action_taken, outcome_score, created_at",
                           lambda score, at: ("d", "k", "h", "[]", "{}", "a", score, at)),
}


@pytest.mark.parametrize("when", ["a day", "ever"])
@pytest.mark.parametrize("store", STORES)
def test_one_look_does_not_read_everything(store, when, tmp_path):
    file, its_owner, table, columns, one = STORES[store]
    its_owner(str(tmp_path / file))
    router, now = StoreRouter(data_dir=str(tmp_path)), time.time()
    db = router._connect(file)
    lived = [(round(0.9 - 0.5 * k / LIVED, 1), now - 300 * (LIVED - k)) for k in range(LIVED)]
    db.executemany(f"INSERT INTO {table} ({columns}) VALUES ({','.join('?' * (columns.count(',') + 1))})", [one(*x) for x in lived])
    db.commit()
    asked = ParsedQuery(temporal_start=now - 2 * DAY, temporal_end=now - DAY) if when == "a day" else ParsedQuery()

    steps = []
    db.set_progress_handler(lambda: steps.append(1) and None, 100)
    found = router.query_store(store, asked, 5)
    db.set_progress_handler(None, 0)

    fitting = [x for x in lived if when == "ever" or now - 2 * DAY <= x[1] <= now - DAY]
    assert [r["timestamp"] for r in found] == [at for _, at in sorted(fitting, reverse=True)[:5]], "not his most important ones"
    assert 100 * len(steps) < LIVED, f"about {100 * len(steps)} steps for {LIVED} things lived"


HEAVY = {"chain_archive": ("observation_snapshot", "domain, strategy_label"), "episodic_memory": ("felt_state", "description"),
         "experience_records": ("context", "action_taken")}      # what lies beside the words, and where the words stand


@pytest.mark.parametrize("name", ["Nobody", "Somebody"])
@pytest.mark.parametrize("store", STORES)
def test_a_name_is_looked_for_in_the_words_alone(store, name, tmp_path):
    file, its_owner, table, columns, one = STORES[store]
    its_owner(str(tmp_path / file))
    (heavy, words), now, many = HEAVY[store], time.time(), 4000
    writer = StoreRouter(data_dir=str(tmp_path))._connect(file)
    given = dict.fromkeys(re.split(", ", columns))
    rows = []
    for k in range(many):
        row = {**dict(zip(given, one(0.5, now - 300 * k))), **dict.fromkeys(words.split(", "), "met Somebody" if k == many - 1 else "alone"), heavy: "x" * 2000}
        rows.append(tuple(row.values()))
    writer.executemany(f"INSERT INTO {table} ({','.join(row)}) VALUES ({','.join('?' * len(row))})", rows)
    writer.commit()
    writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def read_so_far() -> int:
        return int(re.search(r"rchar: (\d+)", Path("/proc/thread-self/io").read_text())[1])
    before = read_so_far()
    found = StoreRouter(data_dir=str(tmp_path)).query_store(store, ParsedQuery(entities=[name]), 5)
    read = read_so_far() - before

    assert [r["timestamp"] for r in found] == ([now - 300 * (many - 1)] if name == "Somebody" else [])
    assert read < (tmp_path / file).stat().st_size / 10, f"{read:,} bytes read of {(tmp_path / file).stat().st_size:,}"


def test_a_slow_look_says_which_store_it_was(tmp_path, monkeypatch, caplog):
    router = StoreRouter(data_dir=str(tmp_path))
    clock = iter([0.0, 2.5])
    monkeypatch.setattr("titan_hcl.logic.verified_context_builder.time.monotonic", lambda: next(clock))
    with caplog.at_level(logging.INFO):
        router.query_store("vocabulary", ParsedQuery(), 5)
    assert "vocabulary" in caplog.text and "2.5 s" in caplog.text


def test_a_question_about_yesterday_finds_whom_of_his_kin_he_met(tmp_path):
    """The table names its time otherwise than the others; the search failed and he knew of no meeting."""
    InnerMemoryStore(str(tmp_path / "inner_memory.db"))
    router, now = StoreRouter(data_dir=str(tmp_path)), time.time()
    db = router._connect("inner_memory.db")
    db.executemany("INSERT INTO kin_encounters (timestamp, kin_pubkey, resonance, my_emotion, kin_emotion, exchange_type, epoch_id) VALUES (?, ?, 0.5, 'a', 'b', 'c', 1)",
                   [(now - 3 * DAY, "early"), (now - 1.5 * DAY, "yesterday"), (now, "today")])
    db.commit()
    found = router.query_store("kin_encounters", ParsedQuery(temporal_start=now - 2 * DAY, temporal_end=now - DAY), 5)
    assert [r["timestamp"] for r in found] == [now - 1.5 * DAY]
