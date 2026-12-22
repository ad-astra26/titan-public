""""""
from __future__ import annotations

import sqlite3
import time

import pytest

from titan_hcl.logic.timechain import BlockPayload, TimeChain
from titan_hcl.logic.timechain_v2 import (
    AggregateQuery, CheckQuery, CompareQuery, RecallQuery, RuleEvaluator,
    TimeChainOrchestrator)

HOUR, DAY = 3600.0, 86400.0
MOODS = {"DA": .5, "ACh": .5, "NE": .5, "5HT": .5, "GABA": .2, "endorphin": .3}


@pytest.fixture
def world(tmp_path):
    tc = TimeChain(data_dir=str(tmp_path / "timechain"), titan_id="WINDOWS")
    tc.create_genesis(genesis_content={"born": "test"},
                      birth_timestamp=time.time() - 200 * DAY)
    orch = TimeChainOrchestrator(
        tc, str(tmp_path), api_port=1,
        config={"seal_max_txs": 10, "seal_max_time_s": 60, "aggregate_sources": [],
                "genesis_seal_on_meditation": True, "genesis_seal_fallback_hours": 6})
    orch._current_epoch = 600                   # the kernel booted a few minutes ago

    def add(age, beat, *, fork="episodic", source="diary", kind="episodic", content=None,
            refs=None):
        block = tc.commit_block(
            tc.resolve_fork_id(fork), beat,
            BlockPayload(thought_type=kind, source=source, content=content or {"n": beat},
                         significance=0.5),
            pot_nonce=1, chi_spent=0.001, neuromod_state=MOODS,
            timestamp=time.time() - age)
        assert block is not None
        return block.block_hash.hex()
    world = type("W", (), {})()
    world.tc, world.orch, world.add = tc, orch, add
    index = sqlite3.connect(tmp_path / "timechain" / "index.db", check_same_thread=False)
    world.rules = RuleEvaluator(index_db=index)  # as the chat and synthesis build it
    world.index = index
    yield world
    index.close()


def _before_and_after_a_restart(world, **kw):
    old = [world.add(40 * DAY - i, 2_000_000 + i, **kw) for i in range(5)]
    new = [world.add(3 * HOUR - i, 500 + i, **kw) for i in range(3)]
    return old, new


def _hashes(rows):
    return [r["block_hash"] for r in rows]


def test_chat_memory_reads_the_blocks_of_that_time(world):
    old, new = _before_and_after_a_restart(world)
    rows = world.rules._exec_fork_read(
        {"fork": "episodic", "since_hours": 24, "limit": 50}, {}, {})
    assert _hashes(rows) == new[::-1]


def test_chat_memory_takes_the_newest_when_there_are_too_many(world):
    old, new = _before_and_after_a_restart(world)
    rows = world.rules._exec_fork_read({"fork": "episodic", "limit": 3}, {}, {})
    assert _hashes(rows) == new[::-1]


def test_references_come_newest_first(world):
    old, new = _before_and_after_a_restart(world)
    world.index.execute("UPDATE block_index SET cross_refs = 'feed' WHERE epoch_id > 0")
    world.index.commit()
    rows = world.rules._exec_cross_ref({"tx_hash": "feed", "limit": 3}, {}, {})
    assert _hashes(rows) == new[::-1]


def test_recall_and_check_keep_to_the_hours(world):
    old, new = _before_and_after_a_restart(world)
    assert _hashes(world.orch.recall(
        RecallQuery(fork="episodic", since_hours=24, limit=50))) == new[::-1]
    assert world.orch.check(CheckQuery(fork="episodic", since_hours=24))
    assert not world.orch.check(CheckQuery(fork="episodic", since_hours=1))


def test_recall_without_a_window_is_ordered_by_time(world):
    old, new = _before_and_after_a_restart(world)
    assert _hashes(world.orch.recall(
        RecallQuery(fork="episodic", limit=50))) == new[::-1] + old[::-1]


def test_totals_count_only_those_hours(world):
    _before_and_after_a_restart(world)
    assert world.orch.aggregate(
        AggregateQuery(fork="episodic", op="count", since_hours=24)) == 3.0


def test_two_windows_are_compared_by_time(world):
    def genesis(age, beat, words):
        world.add(age, beat, fork="main", source="genesis", kind="genesis",
                  content={"state": {"vocab_size": words}})
    genesis(40 * DAY, 2_000_000, 900)           # long before both windows
    genesis(9 * HOUR, 1_999_000, 100)           # the older window, before the restart
    genesis(2 * HOUR, 300, 140)                 # the recent one, after it
    world.orch._current_epoch = 20_000
    result = world.orch.compare(
        CompareQuery(field="vocab_size", window_a_hours=6, window_b_hours=12))
    assert (result["a_value"], result["b_value"], result["direction"]) == (140, 100, "rising")
