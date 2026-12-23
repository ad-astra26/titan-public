"""A memory's hash covers its whole text, and the block it is sealed in names it."""
import queue
import sqlite3
import threading
from types import SimpleNamespace

import pytest

from titan_hcl.logic.timechain import TimeChain
from titan_hcl.logic.timechain_v2 import BlockBuilder, Mempool, Transaction
from titan_hcl.modules.memory_worker import _anchor_promoted_node
from titan_hcl.synthesis.outer_memory_writer import OuterMemoryWriter
from titan_hcl.synthesis.promotion_anchor import stored_thought_hash
from titan_hcl.synthesis.thought_sidecar import ThoughtSidecar, ThoughtSidecarReader

QUESTION = "What did we see on the bridge? " + "x" * 200
ANSWER = "We saw the lights on the river. " + "y" * 200
NODE = {"id": 77, "user_prompt": QUESTION, "agent_response": ANSWER, "source_id": "chat"}


def _anchor(tmp_path, node=NODE, now=1_800_000_000.5):
    """What meditation does with one memory; returns its hash and what went to the chain's worker."""
    sent = queue.Queue()
    ctx = SimpleNamespace(send_queue=sent, name="memory", write_lock=threading.Lock(),
                          memory=SimpleNamespace(set_timechain_tx_hash=lambda *a: None))
    tx_hash = _anchor_promoted_node(node, now=now, sidecar=ThoughtSidecar(str(tmp_path)), ctx=ctx)
    return tx_hash, sent.get(timeout=5)["payload"]


def _seal(tmp_path, payloads, fork="episodic"):
    pool = Mempool(str(tmp_path), {"aggregate_sources": []})
    for payload in payloads:
        assert pool.submit(Transaction.from_commit_payload(payload)) == "queued"
    chain = TimeChain(str(tmp_path / "chain"), "T-TEST", auto_sidechain=False)
    chain.create_genesis({"birth": "t"}, birth_timestamp=1_699_000_000.0)
    BlockBuilder(chain, {}).seal_fork(pool, fork, "time", 10, None, "test")
    fork_id = chain.resolve_fork_id(fork)
    return chain.get_block(fork_id, chain.get_fork_tip(fork_id)[0]).payload.content["tx_summaries"]


@pytest.mark.parametrize("field", ["user_prompt", "agent_response"])
def test_one_changed_letter_far_into_the_text_is_noticed(tmp_path, field):
    tx_hash, _ = _anchor(tmp_path)
    row = ThoughtSidecarReader(str(tmp_path)).get(tx_hash)
    assert stored_thought_hash(row) == tx_hash
    row[field] = row[field][:150] + "Z" + row[field][151:]
    assert stored_thought_hash(row) != tx_hash


def test_a_memory_from_before_still_has_its_hash(tmp_path):
    """"""
    with sqlite3.connect(tmp_path / "thought_sidecar.db") as db:
        db.execute("CREATE TABLE thought_content (tx_hash TEXT PRIMARY KEY, node_id INTEGER, user_prompt TEXT,"
                   " agent_response TEXT, memory_type TEXT, fork TEXT, felt TEXT, ts DOUBLE)")
        # computed by the code of 8b61d74ce for exactly this node and time
        db.execute("INSERT INTO thought_content VALUES (?,?,?,?,?,?,?,?)",
                   (OLD_HASH, 77, QUESTION, ANSWER, "episodic", "episodic", None, 1_800_000_000.5))
    ThoughtSidecar(str(tmp_path)).close()  # the new writer opens the old file
    row = ThoughtSidecarReader(str(tmp_path)).get(OLD_HASH)
    assert row["hash_version"] == 1
    assert stored_thought_hash(row) == OLD_HASH


def test_the_block_names_the_memory_it_seals(tmp_path):
    tx_hash, payload = _anchor(tmp_path)
    [sealed] = _seal(tmp_path, [payload])
    assert sealed["ref"] == "memory_nodes:77"
    assert sealed["hash"] == tx_hash[:16]
    assert sealed["content"] == Transaction.from_commit_payload(payload).content_hash().hex()
    assert len(sealed["content"]) == 64


def test_a_meeting_is_found_in_its_block_by_the_key_he_keeps(tmp_path):
    sent = queue.Queue()
    key = OuterMemoryWriter(sent, "synthesis").write_presence_interaction(
        person_id="p1", person_ref="", evidence_strength="asserted_identity", channel="chat", age_epochs=5)
    [sealed] = _seal(tmp_path, [sent.get(timeout=5)["payload"]])
    assert sealed["content"] == key
    assert sealed["ref"].startswith("presence_interaction:")


def test_what_nobody_can_ask_for_takes_no_more_room(tmp_path):
    [sealed] = _seal(tmp_path, [{"fork": "episodic", "source": "expression_art", "significance": 0.5,
                                 "thought_type": "episodic", "content": {"composite": "SING"}, "timestamp": 1.0}])
    assert set(sealed) == {"hash", "type", "source", "sig", "epoch", "tags"}


OLD_HASH = "e4425e56e82db448ce103ed0e66f3dc748f2ce0715c11b3362a9a83283f1b415"
