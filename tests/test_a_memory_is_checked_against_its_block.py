"""Every memory shown to the model is hashed again and compared with the block that sealed it."""
import asyncio
import json
import shutil
import sqlite3
import time

import pytest

from titan_hcl.synthesis.memory_proof import CHANGED, NO_RECORD, PROVEN, WAITING, MemoryProof
from tests.test_every_memory_knows_its_block import _index, _remember, _run_worker, home  # noqa: F401


_sealed_once: dict = {}


@pytest.fixture
def lived(home, tmp_path_factory):  # noqa: F811
    """Two memories of the old kind, two of the new, all sealed. Their keys by number. Sealed once, copied for each
    test.
    """
    if not _sealed_once:
        made = {n: _remember(home, n, version=1 if n < 3 else 2) for n in (1, 2, 3, 4)}
        _run_worker([payload for _, payload in made.values()])
        kept = tmp_path_factory.mktemp("sealed") / "data"
        shutil.copytree(home / "data", kept)
        _sealed_once.update(kept=kept, keys={n: tx for n, (tx, _) in made.items()})
    shutil.rmtree(home / "data")
    shutil.copytree(_sealed_once["kept"], home / "data")
    return home, _sealed_once["keys"]


def _check(home, ref, text=None):  # noqa: F811
    proofs = MemoryProof(str(home / "data"))
    try:
        return proofs.check([(ref, text)])[0]
    finally:
        proofs.close()


def _edit(home, sql, *args):  # noqa: F811
    with sqlite3.connect(home / "data" / "thought_sidecar.db") as db:
        db.execute(sql, args)


def _text(number):
    return f"question {number} " + "q" * 200, f"answer {number} " + "a" * 200


def test_an_untouched_memory_is_proven_by_its_block(lived):
    home, keys = lived  # noqa: F811
    for number, key in keys.items():
        [(height, sealed_at)] = _index(home, "SELECT b.block_height, b.timestamp FROM tx_locator l JOIN block_index b "
                                             "ON b.block_hash = l.block_hash WHERE l.tx_hash16 = ?", key[:16])
        for ref, text in ((key, None), (f"memory_nodes:{number}", _text(number))):
            proof = _check(home, ref, text)
            assert (proof.result, proof.block_height, proof.sealed_at) == (PROVEN, height, sealed_at), proof


def test_it_says_since_when_the_whole_text_is_covered(lived):
    home, keys = lived  # noqa: F811
    old, new = _check(home, keys[1]), _check(home, keys[3])
    [(text_sealed,)] = _index(home, "SELECT timestamp FROM block_index WHERE source = 'memory_text_seal'")
    assert old.text_covered_since == text_sealed
    assert new.text_covered_since == new.sealed_at


@pytest.mark.parametrize("number,where", [(1, 5), (1, 180), (3, 5), (3, 180)])
def test_one_changed_character_is_seen(lived, number, where):
    home, keys = lived  # noqa: F811
    prompt, response = _text(number)
    changed = response[:where] + "Z" + response[where + 1:]
    assert _check(home, f"memory_nodes:{number}", (prompt, changed)).result == CHANGED, "what is shown is not what was sealed"
    _edit(home, "UPDATE thought_content SET agent_response = ? WHERE node_id = ?", changed, number)
    assert _check(home, keys[number]).result == CHANGED


def test_a_made_up_memory_never_becomes_proven(lived):
    home, _ = lived  # noqa: F811
    tx_hash, _payload = _remember(home, 77, version=2)
    assert _check(home, tx_hash).result == NO_RECORD, "in no block, and older or younger than any seal takes"
    assert _check(home, "f" * 64).result == NO_RECORD
    assert _check(home, "memory_nodes:4711", ("I was there", "yes")).result == NO_RECORD
    assert _check(home, "vocabulary:sun", None).result == NO_RECORD


def test_a_memory_of_the_last_minutes_waits_for_its_block(lived, monkeypatch):
    from tests import test_every_memory_knows_its_block as made
    home, _ = lived  # noqa: F811
    monkeypatch.setattr(made, "T0", time.time() - 100)
    fresh, _payload = _remember(home, 60, version=2)
    monkeypatch.setattr(made, "T0", time.time() - 9000)
    stale, _payload = _remember(home, 61, version=2)
    assert _check(home, fresh).result == WAITING
    assert _check(home, stale).result == NO_RECORD


def _sealed_in(home, key):  # noqa: F811
    return _index(home, "SELECT b.file_offset, b.fork_id, b.block_hash FROM tx_locator l JOIN block_index b "
                        "ON b.block_hash = l.block_hash WHERE l.tx_hash16 = ?", key[:16])[0]


def _in_the_file(home, change):  # noqa: F811
    path = home / "data" / "timechain" / "chain_episodic.bin"
    path.write_bytes(change(path.read_bytes()))


def test_a_forged_memory_with_a_block_rewritten_to_fit_is_not_proven(lived):
    """The database, the index and the block all changed to agree with each other: the block's own hash gives it
    away.
    """
    from titan_hcl.logic.timechain_v2 import canonical_content_hash
    from titan_hcl.synthesis.promotion_anchor import stored_thought
    from titan_hcl.synthesis.thought_sidecar import ThoughtSidecarReader
    home, keys = lived  # noqa: F811
    true = ThoughtSidecarReader(str(home / "data")).get(keys[3])
    true_content = canonical_content_hash(stored_thought(true)[0]["content"]).hex()
    payload, forged_key = stored_thought({**true, "agent_response": "something that never happened"})
    forged_content = canonical_content_hash(payload["content"]).hex()
    _edit(home, "UPDATE thought_content SET agent_response = 'something that never happened', tx_hash = ? "
                "WHERE node_id = 3", forged_key)
    with sqlite3.connect(home / "data" / "timechain" / "index.db") as db:
        db.execute("UPDATE tx_locator SET tx_hash16 = ?, content_hash = ? WHERE tx_hash16 = ?",
                   (forged_key[:16], forged_content, keys[3][:16]))
    before = (home / "data" / "timechain" / "chain_episodic.bin").read_bytes()
    _in_the_file(home, lambda b: b.replace(keys[3][:16].encode(), forged_key[:16].encode())
                 .replace(true_content.encode(), forged_content.encode()))
    assert (home / "data" / "timechain" / "chain_episodic.bin").read_bytes() != before
    assert _check(home, forged_key).result == NO_RECORD


def test_a_block_that_does_not_hold_the_memory_proves_nothing(lived):
    home, keys = lived  # noqa: F811
    [(other,)] = _index(home, "SELECT block_hash FROM block_index WHERE source = 'memory_text_seal'")
    with sqlite3.connect(home / "data" / "timechain" / "index.db") as db:
        db.execute("UPDATE tx_locator SET block_hash = ? WHERE tx_hash16 = ?", (other, keys[3][:16]))
    assert _check(home, keys[3]).result == NO_RECORD, "the index says where to look; the block decides"


def test_a_missing_block_file_or_database_proves_nothing(lived):
    home, keys = lived  # noqa: F811
    offset = _sealed_in(home, keys[3])[0]
    _in_the_file(home, lambda b: b[:offset + 40])
    assert _check(home, keys[3]).result == NO_RECORD
    (home / "data" / "timechain" / "chain_episodic.bin").unlink()
    assert _check(home, keys[3]).result == NO_RECORD
    for name in ("timechain/index.db", "thought_sidecar.db"):
        for path in (home / "data").glob(name + "*"):
            path.unlink()
        assert _check(home, keys[3]).result == NO_RECORD


def test_a_locked_database_proves_nothing_and_does_not_hold_up_the_answer(lived):
    home, keys = lived  # noqa: F811
    for name in ("timechain/index.db", "thought_sidecar.db"):
        db = sqlite3.connect(home / "data" / name, isolation_level=None)
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("BEGIN EXCLUSIVE")
        proofs, start = MemoryProof(str(home / "data")), time.perf_counter()
        assert {p.result for p in proofs.check([(k, None) for k in keys.values()])} == {NO_RECORD}
        assert time.perf_counter() - start < 1.0
        proofs.close()
        db.execute("ROLLBACK")
        db.close()


def test_changed_lines_under_the_text_root_cover_nothing(lived):
    home, keys = lived  # noqa: F811
    prompt, response = _text(1)
    forged = (prompt, response[:150] + "Z" + response[151:])
    _edit(home, "UPDATE thought_content SET agent_response = ? WHERE node_id = 1", forged[1])
    from titan_hcl.synthesis.promotion_anchor import stored_thought_hash
    from titan_hcl.synthesis.thought_sidecar import ThoughtSidecarReader
    row = ThoughtSidecarReader(str(home / "data")).get(keys[1])
    with sqlite3.connect(home / "data" / "timechain" / "index.db") as db:
        db.execute("UPDATE memory_text_seal SET text_hash = ? WHERE tx_hash = ?",
                   (stored_thought_hash({**row, "hash_version": 2}), keys[1]))
    proof = _check(home, keys[1])
    assert proof.text_covered_since is None, "its first 100 characters are sealed, the rest is not covered by anything"


def test_twenty_checks_stay_within_fifty_milliseconds(lived):
    home, keys = lived  # noqa: F811
    proofs = MemoryProof(str(home / "data"))
    claims = [(keys[1 + n % 4], None) for n in range(20)]
    proofs.check(claims)
    took = []
    for _ in range(5):
        start = time.perf_counter()
        assert {p.result for p in proofs.check(claims)} == {PROVEN}
        took.append(time.perf_counter() - start)
    assert min(took) < 0.05


def test_the_page_about_checked_memories_answers_from_this_check(lived):
    from titan_hcl.api.dashboard import get_v4_timechain_verify_memories
    home, _ = lived  # noqa: F811
    _edit(home, "UPDATE thought_content SET user_prompt = 'a secret he was told' WHERE node_id = 4")
    answer = asyncio.run(get_v4_timechain_verify_memories(None))
    body = answer if isinstance(answer, dict) else json.loads(answer.body)
    data = body.get("data", body)
    assert data["checked"] == 4 and data[PROVEN] == 3 and data[CHANGED] == 1
    assert "secret" not in json.dumps(body), "it says which memory, never what it holds"
