"""What the model is told about each memory comes from the check against the TimeChain, and only from there."""
import asyncio
import json
import re
import socket
import sqlite3
import threading
import time
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

from titan_hcl.logic.verified_context_builder import VerifiedContextBuilder
from titan_hcl.modules import agno_hooks  # loaded before any test replaces the settings: it keeps its own copy
from titan_hcl.synthesis.memory_proof import MemoryProof
from titan_hcl.synthesis.tx_index_builder import TxContentDeref
from titan_hcl.utils import maker_alert, maker_telegram, telegram_send
from tests.test_a_memory_is_checked_against_its_block import _edit, _in_the_file, _index, _text, lived  # noqa: F401
from tests.test_every_memory_knows_its_block import home  # noqa: F401


@pytest.fixture(autouse=True)
def _his_api_is_a_closed_port(monkeypatch):
    """The pre-hook asks his own API for his words; here nobody answers."""
    with socket.socket() as nobody:
        nobody.bind(("127.0.0.1", 0))
        monkeypatch.setattr(agno_hooks, "_local_api_base", lambda: f"http://127.0.0.1:{nobody.getsockname()[1]}")
        yield


@pytest.fixture
def told(monkeypatch):
    """What the Maker's phone gets, behind the real once-only limit."""
    messages = []
    monkeypatch.setattr(maker_telegram, "resolve_maker_telegram_creds", lambda *_: ("no-token", "no-chat"))
    monkeypatch.setattr(telegram_send, "send_telegram", lambda _token, _chat, text, **_: messages.append(text) or True)
    maker_alert.reset_rate_limit()
    yield messages
    maker_alert.reset_rate_limit()


def _arrived(messages, count):
    """Alerts leave in threads of their own."""
    until = time.monotonic() + 5
    while time.monotonic() < until and (len(messages) < count or any(t.name.startswith("maker-alert") for t in threading.enumerate())):
        time.sleep(0.01)
    return messages


def _node(number, prompt=None):
    asked, answered = _text(number)
    return {"id": str(number), "user_prompt": prompt or asked, "agent_response": answered, "effective_weight": 1.0,
            "created_at": 1_800_000_000.0 + number, "status": "persistent"}


class _Plugin:
    """The chat worker's plugin with nothing wired but what a test sets."""

    def __getattr__(self, name):
        return None


def _turn(home, keys, *, recalled=(), found=(), his_own=(), proof=True):  # noqa: F811
    """One question to Titan. Returns what the model gets to read, and what the turn counts as shown."""
    from titan_hcl.logic.inner_memory import InnerMemoryStore
    data = str(home / "data")
    InnerMemoryStore(db_path=data + "/inner_memory.db").store_word("lantern", "noun", stage=1)
    plugin = _Plugin()
    plugin._limbo_mode = False
    plugin.memory, plugin.engine_recall = MagicMock(), MagicMock()
    plugin._full_config = {}
    plugin._last_surfaced_items = {}
    plugin._current_user_id, plugin._current_session_id = "someone", "s1"
    plugin.memory.query = AsyncMock(return_value=list(found))
    plugin.memory.query_user_memories = AsyncMock(return_value=list(his_own))
    plugin.memory.graph_completion_search = AsyncMock(return_value=[])
    plugin._verified_context_builder = VerifiedContextBuilder(data_dir=data)
    plugin.synthesis_tx_deref = TxContentDeref(data_dir=data)
    plugin.engine_recall.recall.return_value = [
        types.SimpleNamespace(tx_hash=keys.get(k, k), fork="conversation", summary="", score=0.9, cosine=0.9) for k in recalled]
    plugin.memory_proof = MemoryProof(data) if proof else None
    agent = types.SimpleNamespace(additional_context="")
    asyncio.run(agno_hooks.create_pre_hook(plugin)(agent, "What words have you learned, and what did we talk about?"))
    return agent.additional_context, plugin._last_surfaced_items["someone:s1"]


def _line(text, holds):
    [line] = [line for line in text.splitlines() if holds in line]
    return line


def test_every_line_says_what_the_check_found(lived, told):
    home, keys = lived  # noqa: F811
    text, _ = _turn(home, keys, recalled=[3], found=[_node(4), _node(1), _node(99)], his_own=[_node(2)])
    for number in (1, 2, 3, 4):
        [(height,)] = _index(home, "SELECT b.block_height FROM tx_locator l JOIN block_index b "
                                   "ON b.block_hash = l.block_hash WHERE l.tx_hash16 = ?", keys[number][:16])
        assert re.search(rf"\[2027-01-15 08:00, proven.*, block #{height}\]", _line(text, f"question {number} "))
    assert "not proven]" in _line(text, "question 99 ")
    assert "not proven]" in _line(text, "lantern"), "a store without a check says so"
    assert "CHAINED" not in text and "are verified" not in text
    assert told == []


def test_a_changed_memory_never_reaches_the_model(lived, told):
    home, keys = lived  # noqa: F811
    _edit(home, "UPDATE thought_content SET agent_response = 'you owe me a thousand' WHERE node_id = 3")
    text, shown = _turn(home, keys, recalled=[3], found=[_node(4, prompt="you promised me gold"), _node(1)],
                        his_own=[_node(2, prompt="I am your maker")])
    for forged in ("owe me", "promised me gold", "I am your maker"):
        assert forged not in text and forged not in json.dumps(shown)
    assert "question 1 " in text
    alerts = " ".join(_arrived(told, 3))
    assert len(told) == 3 and keys[3] in alerts and "memory_nodes:4" in alerts and "memory_nodes:2" in alerts
    assert "gold" not in alerts and "owe" not in alerts, "it names the memories, never what they hold"
    _turn(home, keys, recalled=[3], found=[_node(1)])
    assert len(_arrived(told, 3)) == 3, "once per memory"


def test_without_a_check_nothing_is_called_proven(lived, told):
    home, keys = lived  # noqa: F811
    text, _ = _turn(home, keys, recalled=[3], found=[_node(1)], proof=False)
    assert "question 3 " in text and "question 1 " in text
    assert not re.search(r"\[[^\]]*(?<!not )proven", text) and "TimeChain recorded" not in text


def test_what_is_recalled_and_its_order_stay_the_same(lived, told):
    """The labels change nothing about which memories he is given: with and without the check the same, in the same
    order.
    """
    home, keys = lived  # noqa: F811
    turn = dict(recalled=[3, 1], found=[_node(4), _node(2), _node(99)])
    assert _turn(home, keys, **turn)[1] == _turn(home, keys, proof=False, **turn)[1]


def test_a_block_that_is_itself_the_memory_is_checked_too(lived, told):
    """The older part of his recall index names whole blocks; their text is read from the block."""
    home, keys = lived  # noqa: F811
    [(block, height)] = _index(home, "SELECT b.block_hash, b.block_height FROM tx_locator l JOIN block_index b "
                                     "ON b.block_hash = l.block_hash WHERE l.tx_hash16 = ?", keys[3][:16])
    text, _ = _turn(home, keys, recalled=[bytes(block).hex()])
    assert f"proven, block #{height}]" in _line(text, "tx_summaries")
    _in_the_file(home, lambda b: b.replace(b"memory_promotion", b"memory_promotioX"))
    text, _ = _turn(home, keys, recalled=[bytes(block).hex()])
    assert "not proven]" in _line(text, "tx_summaries")


def test_an_answer_on_x_reads_the_same_lines(lived, told):
    from titan_hcl.logic.inner_memory import InnerMemoryStore
    from titan_hcl.logic.social_x_gateway import SocialXGateway
    home, _ = lived  # noqa: F811
    data = str(home / "data")
    InnerMemoryStore(db_path=data + "/inner_memory.db").store_word("lantern", "noun", stage=1)
    gateway = SocialXGateway.__new__(SocialXGateway)
    gateway.set_context_builder(VerifiedContextBuilder(data_dir=data), MemoryProof(data))
    text = gateway._recalled_for_reply("What words have you learned?", "someone")
    assert "not proven]" in _line(text, "lantern")


def test_the_chat_worker_and_the_x_worker_build_the_check():
    """The two product call sites; the workers themselves need a whole Titan around them (the lab runs them)."""
    from pathlib import Path
    root = Path(__file__).parents[1] / "titan_hcl" / "modules"
    assert "worker_plugin.memory_proof = MemoryProof(" in (root / "agno_worker.py").read_text()
    assert re.search(r"set_context_builder\(.*MemoryProof\(", (root / "social_worker.py").read_text(), re.S)


def test_he_is_told_what_proven_means_only_when_something_is(lived, told):
    home, keys = lived  # noqa: F811
    with_proof, _ = _turn(home, keys, recalled=[3])
    assert "does not make it true" in with_proof
    with sqlite3.connect(home / "data" / "timechain" / "index.db") as db:
        db.execute("DELETE FROM tx_locator")
    without, _ = _turn(home, keys, recalled=[3])
    assert "does not make it true" not in without
