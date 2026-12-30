"""One thread writes his memories, eight others look through them. Python breaks off a walk over a dictionary
that grows meanwhile.
"""
import pytest

from titan_hcl.core.memory import TieredMemoryGraph


class Growing(dict):
    """A memory during whose reading another one is added, as the writing thread would."""
    store = None

    def get(self, *a):
        if self.store is not None:
            self.store[f"new-{len(self.store)}"] = {"type": "MemoryNode", "status": "mempool"}
        return super().get(*a)


@pytest.mark.parametrize("look", [
    lambda m: m.get_persistent_count(), lambda m: len(m.get_top_memories(3)), lambda m: len([k for k in m._node_store if m._node_store[k].get("type")]),
], ids=["count", "best", "names"])
def test_a_memory_may_come_while_others_are_counted(tmp_path, look):
    his = TieredMemoryGraph(config={"data_dir": str(tmp_path)})
    for n in range(3):
        his._node_store[n] = Growing(type="MemoryNode", status="persistent", effective_weight=1.0)
    for n in range(3):
        his._node_store[n].store = his._node_store
    assert look(his) == 3
