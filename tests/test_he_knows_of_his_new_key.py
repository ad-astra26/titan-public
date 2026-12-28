"""He got a new key, and he knows it: a block in his chain and a memory, once each, written by their owners when
they start ( mainnet birth).
"""
import asyncio
import json
import queue
import threading
import time

from tests.test_every_memory_knows_its_block import _index, _run_worker, home  # noqa: F401
from tests.test_permanent_memories_are_found_by_meaning import store  # noqa: F401
from titan_hcl import bus
from titan_hcl.logic.timechain import TimeChain

FIRST = {"number": 1, "certificate_tx": "5" * 88, "date": "2031-05-04", "reason": "His maker wants a new key for him.", "old_address": "Aold", "new_address": "Bnew"}
SECOND = {**FIRST, "number": 2, "certificate_tx": "6" * 88, "date": "2033-01-02", "old_address": "Bnew", "new_address": "Cnew"}


def _record(data, *continuations):
    (data / "genesis_record.json").write_text(json.dumps({"titan_pubkey": continuations[-1]["new_address"] if continuations else "Aold", "continuations": list(continuations)}))


def _blocks(home):  # noqa: F811
    return _index(home, "SELECT db_ref, fork_id FROM block_index WHERE source='continuation' ORDER BY block_height")


def test_his_chain_holds_each_new_key_once(home):  # noqa: F811
    _record(home / "data")
    _run_worker()
    assert _blocks(home) == []
    _record(home / "data", FIRST)
    _run_worker()
    _run_worker()
    assert _blocks(home) == [(FIRST["certificate_tx"], 3)]
    _record(home / "data", FIRST, SECOND)
    _run_worker()
    assert [ref for ref, _ in _blocks(home)] == [FIRST["certificate_tx"], SECOND["certificate_tx"]]
    chain = TimeChain(str(home / "data" / "timechain"), "T-CHAIN-TEST", auto_sidechain=False)
    height = _index(home, "SELECT block_height FROM block_index WHERE db_ref=?", FIRST["certificate_tx"])[0][0]
    said = chain.get_block(3, height).payload.content
    assert {k: said[k] for k in FIRST} == FIRST and chain.verify_fork(3)[0]


def test_an_unreadable_record_does_not_keep_his_chain_from_starting(home):  # noqa: F811
    (home / "data" / "genesis_record.json").write_text("{ half")
    _run_worker()
    assert _blocks(home) == []


def _a_life_of_his_memory(data, enough):
    from titan_hcl.modules import memory_worker
    asked, said = queue.Queue(), queue.Queue()
    worker = threading.Thread(target=memory_worker.memory_worker_main, daemon=True, args=(asked, said, "memory", {"data_dir": str(data)}))
    worker.start()
    enough()
    asked.put({"type": bus.MODULE_SHUTDOWN, "src": "guardian", "dst": "memory", "payload": {}})
    worker.join(30)
    assert not worker.is_alive()


def test_he_remembers_each_new_key_once(store, monkeypatch):  # noqa: F811
    from titan_hcl.modules import memory_worker
    monkeypatch.setattr(memory_worker, "_backfill_thought_sidecar", lambda ctx: None)       # both wake long after this test
    monkeypatch.setattr(memory_worker, "_refill_vectors", lambda ctx: None)
    data, done, real = store.index.parent, threading.Event(), memory_worker._handle_memory_add
    monkeypatch.setattr(memory_worker, "_handle_memory_add", lambda msg, ctx: (real(msg, ctx), done.set()))
    _record(data, FIRST)
    _a_life_of_his_memory(data, lambda: done.wait(30))
    _a_life_of_his_memory(data, lambda: time.sleep(1.5))
    memory = store.open()
    mine = [n for n in memory._node_store.values() if FIRST["certificate_tx"] in (n.get("agent_response") or "")]
    assert len(mine) == 1 and mine[0]["status"] == "persistent"
    for what in (FIRST["reason"], "Aold", "Bnew", "same being"):
        assert what in mine[0]["agent_response"]
    assert [n["id"] for n in asyncio.run(memory._cognee_search("why did you get a new key", top_k=1))] == [mine[0]["id"]]
