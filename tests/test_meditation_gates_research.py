"""What a meditation makes permanent, through the memory worker's real handler."""
from __future__ import annotations

import asyncio
import threading

import pytest

from titan_hcl import bus
from titan_hcl.core.memory import TieredMemoryGraph
from titan_hcl.logic.meditation import MeditationEpoch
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
