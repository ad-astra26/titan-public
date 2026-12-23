"""Every permanent memory can be found by meaning, whatever happened to the index file."""
from __future__ import annotations

import asyncio
import hashlib
import queue
import threading
import time

import numpy as np
import pytest

from titan_hcl import bus
from titan_hcl.core import direct_memory
from titan_hcl.core.memory import TieredMemoryGraph


def _by_words(self, text):
    """Texts that share words are near each other."""
    v = np.zeros(384, dtype=np.float32)
    for word in text.lower().replace("?", " ").replace(".", " ").split():
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1
    return v / max(float(np.linalg.norm(v)), 1e-9)


TOPICS = ("vltava river bridge", "piano sonata tempo", "solana validator stake", "garden tomato soil",
          "comet orbit telescope", "bread yeast oven")


@pytest.fixture
def store(titan_data_dir, monkeypatch):
    monkeypatch.setattr(direct_memory.TitanVectorIndex, "embed", _by_words)

    class Store:
        index = titan_data_dir / "memory_vectors.faiss"
        ids = titan_data_dir / "memory_vectors.faiss.idmap.json"
        opened = None

        def open(self):
            self.close()
            self.opened = TieredMemoryGraph(config={"data_dir": str(titan_data_dir)})
            return self.opened

        def close(self):
            if self.opened:
                self.opened._duckdb.close()
                self.opened._graph.close()
                self.opened = None

        def filled(self):
            memory = self.open()
            nodes = {}
            for topic in TOPICS:
                nodes[topic] = asyncio.run(memory.add_to_mempool(topic, "an answer", "someone"))
                asyncio.run(memory.migrate_to_persistent(nodes[topic], "SIG", 5))
            return memory, nodes
    s = Store()
    yield s
    s.close()


def found(memory, topic):
    return [n["id"] for n in asyncio.run(memory._cognee_search(topic, top_k=1))]


def test_a_destroyed_index_is_filled_again_from_the_database(store):
    memory, nodes = store.filled()
    whole = store.index.read_bytes()
    store.close()
    store.index.write_bytes(whole[:len(whole) // 2])
    memory = store.open()
    assert found(memory, TOPICS[0]) == []
    assert memory.refill_vectors(rest=0) == len(TOPICS)
    assert {t: found(memory, t) for t in TOPICS} == {t: [n] for t, n in nodes.items()}
    memory = store.open()                                   # and it is saved
    assert memory._vectors.count == len(TOPICS)
    assert memory.refill_vectors(rest=0) == 0


def test_an_interrupted_save_leaves_the_last_good_index(store, monkeypatch):
    import faiss
    memory, nodes = store.filled()

    def breaks_off(index, path):
        with open(path, "wb") as f:
            f.write(b"half of")
        raise OSError("no space left on device")
    monkeypatch.setattr(faiss, "write_index", breaks_off)
    with pytest.raises(OSError):
        memory._vectors.save()
    monkeypatch.undo()
    monkeypatch.setattr(direct_memory.TitanVectorIndex, "embed", _by_words)
    monkeypatch.setenv("TITAN_DATA_DIR", str(store.index.parent))
    memory = store.open()
    assert memory._vectors.count == len(TOPICS)
    assert found(memory, TOPICS[3]) == [nodes[TOPICS[3]]]


@pytest.mark.parametrize("damage", ["ids lost", "more ids than vectors", "fewer ids than vectors"])
def test_ids_and_vectors_that_do_not_agree_are_put_right(store, damage):
    memory, nodes = store.filled()
    vectors = memory._vectors
    if damage == "more ids than vectors":                    # a save that ended between the two files
        before = store.index.read_bytes()
        nodes["late guest"] = asyncio.run(memory.add_to_mempool("late guest", "an answer", "someone"))
        asyncio.run(memory.migrate_to_persistent(nodes["late guest"], "SIG", 5))
        store.close()
        store.index.write_bytes(before)
    elif damage == "ids lost":
        store.close()
        store.ids.unlink()
    else:
        del vectors
        store.close()
        import json
        store.ids.write_text(json.dumps(json.loads(store.ids.read_text())[:2]))
    memory = store.open()
    if damage == "ids lost":                                 # no old vector is left to meet a new id
        assert not store.index.exists()
    memory.refill_vectors(rest=0)
    assert memory._vectors.count == len(nodes)
    assert {t: found(memory, t) for t in nodes} == {t: [n] for t, n in nodes.items()}


def test_a_memory_that_arrives_during_the_refill_is_in_the_index_once(store):
    memory, nodes = store.filled()
    store.close()
    store.index.unlink()
    memory = store.open()
    slow, late = memory._vectors.embed, []

    def embed(text):
        if not late:
            late.append(asyncio.run(memory.add_to_mempool("late guest", "an answer", "someone")))
            asyncio.run(memory.migrate_to_persistent(late[0], "SIG", 5))
            asyncio.run(memory._cognee_ingest(memory._node_store[nodes[TOPICS[-1]]]))
        return slow(text)
    memory._vectors.embed = embed
    memory.refill_vectors(rest=0)
    assert sorted(memory._vectors._id_map) == sorted([*nodes.values(), *late])


def test_an_empty_vector_is_not_written_as_if_it_were_one(store):
    memory, _ = store.filled()
    store.close()
    store.index.unlink()
    memory = store.open()
    memory._vectors.embed = lambda text: np.zeros(384, dtype=np.float32)
    with pytest.raises(ValueError):
        memory.refill_vectors(rest=0)
    assert memory._vectors.count == 0


def test_the_running_worker_refills_by_itself(store, monkeypatch):
    from titan_hcl.modules import memory_worker
    _, nodes = store.filled()
    store.close()
    store.index.unlink()
    store.ids.unlink()
    monkeypatch.setattr(memory_worker, "REFILL_AFTER_S", 0.0)
    asked, said = queue.Queue(), queue.Queue()
    # It wakes 45 s later, long after this test, and would then write under the repo's data/.
    monkeypatch.setattr(memory_worker, "_backfill_thought_sidecar", lambda ctx: None)
    worker = threading.Thread(target=memory_worker.memory_worker_main, daemon=True,
                              args=(asked, said, "memory", {"data_dir": str(store.index.parent)}))
    worker.start()
    end = time.monotonic() + 30
    import json
    while time.monotonic() < end and worker.is_alive():
        if store.ids.exists() and len(json.loads(store.ids.read_text() or "[]")) == len(nodes):
            break
        time.sleep(0.1)
    asked.put({"type": bus.MODULE_SHUTDOWN, "src": "guardian", "dst": "memory", "payload": {}})
    worker.join(20)
    assert not worker.is_alive()
    assert sorted(json.loads(store.ids.read_text())) == sorted(nodes.values())


def test_a_disputed_answer_that_is_already_permanent_is_let_go_at_the_next_start(store):
    memory, nodes = store.filled()
    wrong, good, silent, own = (nodes[t] for t in TOPICS[:4])
    for node, score in ((wrong, -1.4), (good, 1.0), (silent, 0.0)):
        memory._duckdb.update_node(node, tags='["acquired:research"]', confirmation_score=score)
    memory._duckdb.update_node(own, confirmation_score=-1.0)     # not researched: nobody was asked
    memory = store.open()
    status = {n["id"]: n["status"] for n in memory._duckdb.get_all_nodes()}
    assert status[wrong] == "pruned"
    assert [status[n] for n in (good, silent, own)] == ["persistent"] * 3
    assert found(memory, TOPICS[0]) != [wrong]
    assert memory._local_keyword_search("vltava") == []
