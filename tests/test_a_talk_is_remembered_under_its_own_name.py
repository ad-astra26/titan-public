"""What somebody said to him is remembered as theirs, in their words, never as another person's."""
from __future__ import annotations

import secrets
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from titan_hcl.api import maker
from titan_hcl.api.dashboard import _is_internal_injection
from titan_hcl.api.events import EventBus
from titan_hcl.core.kernel import KERNEL_RPC_EXPOSED_METHODS
from titan_hcl.core.kernel_rpc import KernelRPCClient, KernelRPCServer
from titan_hcl.core.memory import TieredMemoryGraph
from titan_hcl.modules import memory_worker


@pytest.fixture
def his(tmp_path, monkeypatch):
    memory = TieredMemoryGraph(config={"data_dir": str(tmp_path)})
    monkeypatch.setattr(memory, "_embed_text", lambda text: np.ones(8, np.float32))      # everything is about the same
    return memory


@pytest.fixture
def main_program(his):
    """What the API holds of him: a line into the main program, which has the memory."""
    name = "TEST_" + secrets.token_hex(4)
    server = KernelRPCServer(plugin_ref=SimpleNamespace(memory=his, event_bus=EventBus()), titan_id=name, exposed_methods=KERNEL_RPC_EXPOSED_METHODS)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    line = KernelRPCClient(titan_id=name, connect_timeout_s=5.0)
    line.connect()
    yield line.get_plugin_proxy()
    line.close()
    server.stop()


def _hears(memory, who, said, answer):
    """As the running memory module takes it from the chat."""
    memory_worker._handle_mempool_add({"payload": {"user_prompt": said, "agent_response": answer, "user_identifier": who}},
                                             SimpleNamespace(memory=memory, write_lock=threading.Lock()))


def _waiting(memory):
    return {n["source_id"]: n for n in memory.fetch_mempool_sync()}


def test_two_people_who_speak_of_the_same_are_two_memories(his):
    _hears(his, "@elara", "The sea was calm today.", "I like calm.")
    _hears(his, "@rio", "The sea sounds like a slow drum.", "A drum, yes.")
    waiting = _waiting(his)
    assert set(waiting) == {"identity_@elara", "identity_@rio"}
    assert waiting["identity_@rio"]["user_prompt"] == "The sea sounds like a slow drum." and "drum" not in waiting["identity_@elara"]["agent_response"]


def test_more_of_the_same_from_one_person_is_one_memory_with_all_that_was_said(his):
    _hears(his, "@elara", "The sea was calm today.", "I like calm.")
    _hears(his, "@elara", "And at night it shone.", "Like stars.")
    one, = his.fetch_mempool_sync()
    assert one["user_prompt"] == "The sea was calm today. | And at night it shone." and one["agent_response"] == "I like calm. | Like stars."
    assert one["mempool_reinforcements"] == 1


@pytest.mark.parametrize("sent, name", [({"source": "@elara_thinks"}, "identity_@elara_thinks"), ({}, "identity_maker")])
def test_what_is_put_into_his_memory_carries_the_name_of_who_gave_it(his, main_program, sent, name):
    app = FastAPI()
    app.state.titan_hcl = main_program
    app.include_router(maker.router)
    app.dependency_overrides = {d.dependency: (lambda: None) for d in maker.router.dependencies}
    before = set(his._node_store)
    assert TestClient(app).post(f"{maker.router.prefix}/inject-memory", json={"text": "We spoke of the sea.", "weight": 2.0, **sent}).json()["status"] == "ok"
    node, = [n for i, n in his._node_store.items() if i not in before and n["type"] == "MemoryNode"]
    assert node["source_id"] == name and _is_internal_injection(node["user_prompt"]), "the website shows talks, not what was put in"
