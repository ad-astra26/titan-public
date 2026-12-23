"""What a meditation makes permanent and what it writes on the chain about it, through the memory worker's real
handler.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading

import pytest

from titan_hcl import bus
from titan_hcl.core.memory import TieredMemoryGraph
from titan_hcl.logic.meditation import MeditationEpoch, memory_fingerprint
from titan_hcl.modules._memory_dispatch import InFlightRegistry, WorkerContext
from titan_hcl.modules.memory_worker import _handle_query


class _Kernel:
    """The worker's send queue; answers for the kernel, which alone may write to the chain."""

    def __init__(self, registry):
        self.registry, self.sent = registry, []

    def put_nowait(self, msg):
        self.sent.append(msg)
        if msg["type"] == bus.ANCHOR_REQUEST:
            self.registry.resolve({"type": bus.RESPONSE, "rid": msg["rid"],
                                   "payload": {"tx_signature": "SIG", "error": None}})

    put = put_nowait


@pytest.fixture
def titan(titan_data_dir, monkeypatch):
    scored = []

    async def likes_everything(_self, nodes):
        scored.extend(n["user_prompt"] for n in nodes)
        return 85.0, 7
    monkeypatch.setattr(MeditationEpoch, "get_hippocampus_score", likes_everything)
    memory = TieredMemoryGraph(config={"data_dir": str(titan_data_dir)})
    registry = InFlightRegistry()
    kernel = _Kernel(registry)
    ctx = WorkerContext(memory=memory, send_queue=kernel, name="memory", config={},
                        in_flight=registry, write_lock=threading.RLock())

    class Titan:
        def learns(self, prompt, *, research, says=None):
            node = asyncio.run(memory.add_to_mempool(
                prompt, "an answer", "someone",
                **({"tags": ["acquired:research"], "source": "searxng:x"} if research else {})))
            if says is not None:
                memory.reinforce_mempool_node(node, delta=says)
            return node

        def meditates(self):
            _handle_query({"payload": {"action": "run_meditation"}, "rid": "r1", "src": "meditation"}, ctx)
            return next(m["payload"] for m in kernel.sent if m["type"] == bus.RESPONSE)

        @staticmethod
        def anchored():
            return [m["payload"] for m in kernel.sent if m["type"] == bus.ANCHOR_REQUEST]

        @staticmethod
        def saved(tx):
            return [n for n in memory._duckdb.get_all_nodes() if n["on_chain_tx"] == tx]

        @staticmethod
        def status(node):
            return next(n["status"] for n in memory._duckdb.get_all_nodes() if n["id"] == node)
    Titan.scored = scored
    return Titan()


def test_a_disputed_answer_never_becomes_permanent(titan):
    wrong = titan.learns("When was the Charles Bridge finished?", research=True, says=-1.0)
    result = titan.meditates()
    assert result["success"] is True
    assert (result["promoted"], result["pruned"]) == (0, 1)
    assert titan.status(wrong) == "pruned"


def test_a_confirmed_or_unanswered_one_does_and_the_scorer_is_not_asked(titan):
    good = titan.learns("How tall is the Petrin tower?", research=True, says=1.0)
    silent = titan.learns("Which key is Vltava written in?", research=True)
    own = titan.learns("I would like to tell you about my grandmother", research=False)
    result = titan.meditates()
    assert result["promoted"] == 3, result
    assert [titan.status(n) for n in (good, silent, own)] == ["persistent"] * 3
    assert titan.scored == ["I would like to tell you about my grandmother"]


def test_the_chain_carries_a_fingerprint_that_the_saved_memories_give_again(titan):
    titan.learns("Řekni mi něco o Vltavě", research=False)
    titan.learns("I would like to tell you about my grandmother", research=False)
    titan.meditates()
    [anchor] = titan.anchored()
    saved = titan.saved("SIG")
    assert len(saved) == 2
    # Computed here from the rows alone, not with the product's own function.
    rows = [[n["id"], n["created_at"], n["user_prompt"], n["agent_response"]]
            for n in sorted(saved, key=lambda n: n["id"])]
    text = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    assert anchor["state_root"] == hashlib.sha256(text.encode()).hexdigest()


def test_a_changed_or_missing_memory_gives_another_fingerprint():
    a = {"id": 1, "created_at": 1797997057.0382848, "user_prompt": "q", "agent_response": "a"}
    b = {**a, "id": 2}
    whole = memory_fingerprint([a, b])
    assert memory_fingerprint([b, a]) == whole          # the order of a meditation does not matter
    assert memory_fingerprint([a]) != whole
    for field, value in (("created_at", 1797997057.0), ("user_prompt", "Q"), ("agent_response", "A"), ("id", 3)):
        assert memory_fingerprint([{**a, field: value}, b]) != whole, field
    assert len(memory_fingerprint([{**a, "user_prompt": "half a sign \ud83d"}])) == 64
