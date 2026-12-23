"""From a memory to the block that sealed it, and one seal over the whole texts of the old memories."""
import contextlib
import multiprocessing
import queue
import socket
import sqlite3
import time

import pytest

from titan_hcl import bus, params
from titan_hcl.logic.timechain import BlockPayload, TimeChain, walk_chain_file
from titan_hcl.logic.tx_locator import TEXT_SEAL_SOURCE
from titan_hcl.modules import timechain_worker
from titan_hcl.synthesis.merkle import merkle_root_hex
from titan_hcl.synthesis.promotion_anchor import build_promotion_tx, stored_thought_hash
from titan_hcl.synthesis.thought_sidecar import ThoughtSidecar, ThoughtSidecarReader

T0 = 1_800_000_000.0


def _remember(home, number, version):
    """One memory as meditation leaves it: its row, and the message for the chain."""
    node = {"id": number, "user_prompt": f"question {number} " + "q" * 200, "agent_response": f"answer {number} " + "a" * 200}
    payload, tx_hash = build_promotion_tx(node, now=T0 + number, version=version)
    side = ThoughtSidecar(str(home / "data"))
    side.put(tx_hash=tx_hash, node_id=number, user_prompt=node["user_prompt"], agent_response=node["agent_response"],
             memory_type=payload["thought_type"], fork=payload["fork"], ts=T0 + number, hash_version=version)
    side.close()
    return tx_hash, payload


@pytest.fixture
def home(tmp_path, monkeypatch, titan_data_dir):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    chain = TimeChain(str(tmp_path / "data" / "timechain"), "T-CHAIN-TEST", auto_sidechain=False)
    chain.create_genesis({"titan_id": "T-CHAIN-TEST"})
    settings, nobody = params.get_params, socket.socket()
    nobody.bind(("127.0.0.1", 0))

    def section(name):
        got = dict(settings(name))
        if name == "api":
            got["port"] = nobody.getsockname()[1]
        if name == "timechain":
            got["v2"] = {**got.get("v2", {}), "enabled": True, "seal_significance_immediate": 0.5}
        return got
    monkeypatch.setattr(params, "get_params", section)
    yield tmp_path
    nobody.close()


def _run_worker(messages=()):
    """A whole life of the worker, in a process of its own as in a Titan: start, these messages, stop. In a thread of
    this process its heartbeat and publisher threads would live on and write into the tests that come after.
    """
    fork = multiprocessing.get_context("fork")
    inbox, sent = fork.Queue(), fork.Queue()
    for payload in messages:
        inbox.put({"type": bus.TIMECHAIN_COMMIT, "src": "memory", "dst": "timechain", "payload": payload, "ts": time.time()})
    inbox.put({"type": bus.MODULE_SHUTDOWN, "src": "test", "dst": "timechain", "payload": {}, "ts": time.time()})
    sent.cancel_join_thread()
    worker = fork.Process(target=timechain_worker.timechain_worker_main, args=(inbox, sent, "timechain", {}), daemon=True)
    worker.start()
    until = time.monotonic() + 90
    while worker.is_alive() and time.monotonic() < until:
        with contextlib.suppress(queue.Empty):  # a full pipe would keep it from ending
            sent.get(timeout=0.05)
    worker.join(1)
    assert worker.exitcode == 0


def _index(home, sql, *args):
    with sqlite3.connect(home / "data" / "timechain" / "index.db") as db:
        return db.execute(sql, args).fetchall()


def _where(home, tx_hash):
    return _index(home, "SELECT b.fork_id, b.block_height, b.file_offset, l.ref FROM tx_locator l "
                        "JOIN block_index b ON b.block_hash = l.block_hash WHERE l.tx_hash16 = ?", tx_hash[:16])


def test_a_memory_sealed_now_is_found_in_its_block(home):
    tx_hash, payload = _remember(home, 1, version=2)
    _run_worker([payload])
    [(fork, height, offset, ref)] = _where(home, tx_hash)
    assert ref == "memory_nodes:1"
    piece = next(walk_chain_file(home / "data" / "timechain" / "chain_episodic.bin", offset))
    assert piece.header.block_height == height
    assert tx_hash[:16] in str(piece.to_block().payload.content["tx_summaries"])


def _seal_as_it_was_before(home, payloads):
    """"""
    chain = TimeChain(str(home / "data" / "timechain"), "T-CHAIN-TEST", auto_sidechain=False)
    from titan_hcl.logic.timechain_v2 import Transaction
    for payload in payloads:
        short = Transaction.from_commit_payload(payload).tx_hash.hex()[:16]
        chain.commit_block(fork_id=chain.resolve_fork_id("episodic"), epoch_id=1, pot_nonce=1, chi_spent=0.0,
                           neuromod_state={}, payload=BlockPayload(
                               thought_type="episodic", source="v2_batch_time", tags=["v2_batch"],
                               content={"v2": True, "tx_summaries": [
                                   {"hash": short, "type": "episodic", "source": "memory_promotion", "sig": 0.5,
                                    "epoch": 0, "tags": []},
                                   {"hash": "f" * 16, "type": "episodic", "source": "expression_art", "sig": 0.1,
                                    "epoch": 0, "tags": []}]}))


def test_the_old_memories_are_found_too_and_again_when_the_index_is_gone(home):
    old = [_remember(home, n, version=1) for n in range(1, 6)]
    _seal_as_it_was_before(home, [payload for _, payload in old])
    _run_worker()
    first = [_where(home, tx) for tx, _ in old]
    assert [len(rows) for rows in first] == [1] * 5
    assert _where(home, "f" * 64) == [], "what nobody can ask for is not in the index"
    with sqlite3.connect(home / "data" / "timechain" / "index.db") as db:
        db.execute("DROP TABLE tx_locator")
        db.execute("DROP TABLE tx_locator_progress")
    _run_worker()
    assert [_where(home, tx) for tx, _ in old] == first


def test_stopped_in_the_middle_it_goes_on_from_there(home, monkeypatch):
    from titan_hcl.logic import tx_locator
    monkeypatch.setattr(tx_locator, "_BLOCKS_BETWEEN_HEARTBEATS", 2)
    old = [_remember(home, n, version=1) for n in range(1, 7)]
    _seal_as_it_was_before(home, [payload for _, payload in old])
    chain = TimeChain(str(home / "data" / "timechain"), "T-CHAIN-TEST", auto_sidechain=False)
    beats = []

    def stopped():
        beats.append(1)
        if len(beats) == 3:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        tx_locator.TxLocator(chain).catch_up(stopped)
    done = _index(home, "SELECT COUNT(*) FROM tx_locator")[0][0]
    assert 0 < done < 6
    result = tx_locator.TxLocator(chain).catch_up(lambda: None)
    assert result["waiting"] == 0 and 0 < result["blocks_read"] < 6
    assert all(len(_where(home, tx)) == 1 for tx, _ in old)


def test_the_whole_texts_of_the_old_memories_are_sealed_once(home):
    old = [_remember(home, n, version=1)[0] for n in range(1, 6)]
    new = _remember(home, 9, version=2)[0]
    _run_worker()
    _run_worker()
    blocks = _index(home, "SELECT file_offset FROM block_index WHERE source = ?", TEXT_SEAL_SOURCE)
    assert len(blocks) == 1
    sealed = next(walk_chain_file(home / "data" / "timechain" / "chain_main.bin", blocks[0][0])).to_block().payload.content
    assert sealed["count"] == 5
    reader = ThoughtSidecarReader(str(home / "data"))
    rows = [reader.get(tx) for tx in old]
    leaves = sorted(stored_thought_hash({**row, "hash_version": 2}) for row in rows)
    assert merkle_root_hex(leaves) == sealed["text_root"]
    rows[0]["user_prompt"] = rows[0]["user_prompt"][:150] + "Z" + rows[0]["user_prompt"][151:]
    assert stored_thought_hash({**rows[0], "hash_version": 2}) not in leaves
    assert new not in [r[0] for r in _index(home, "SELECT tx_hash FROM memory_text_seal")]


def test_a_memory_changed_after_the_seal_is_not_sealed_again(home):
    tx_hash, _ = _remember(home, 1, version=1)
    _run_worker()
    with sqlite3.connect(home / "data" / "thought_sidecar.db") as db:
        db.execute("UPDATE thought_content SET agent_response = agent_response || '!'")
    before = _index(home, "SELECT * FROM memory_text_seal")
    _run_worker()
    assert _index(home, "SELECT * FROM memory_text_seal") == before
    assert len(_index(home, "SELECT 1 FROM block_index WHERE source = ?", TEXT_SEAL_SOURCE)) == 1


def test_lost_lines_are_not_replaced_by_a_new_seal(home):
    _remember(home, 1, version=1)
    _run_worker()
    with sqlite3.connect(home / "data" / "timechain" / "index.db") as db:
        db.execute("DELETE FROM memory_text_seal")
    _run_worker()
    assert len(_index(home, "SELECT 1 FROM block_index WHERE source = ?", TEXT_SEAL_SOURCE)) == 1


def test_making_the_locator_writes_nothing(tmp_path, monkeypatch):
    """A test's stand-in for the chain must not leave a database behind, named after the stand-in."""
    from unittest.mock import MagicMock

    from titan_hcl.logic.tx_locator import TxLocator
    monkeypatch.chdir(tmp_path)
    TxLocator(MagicMock(_data_dir=str(tmp_path)))
    assert list(tmp_path.iterdir()) == []
