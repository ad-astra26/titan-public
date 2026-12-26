"""His public memory page tells what his memories are about, never what a person said to him."""
import asyncio
import json
import types

from titan_hcl.api import dashboard

SAID = "My name is Alena and my wallet makes me worry"
SMALL_TALK = "Good evening, Hana here"


def test_no_word_of_a_visitor_leaves_through_the_memory_page():
    memory = types.SimpleNamespace(
        fetch_mempool_for_observatory=lambda: [{"id": 2, "user_prompt": SMALL_TALK, "agent_response": "Good evening", "created_at": 5.0}],
        get_top_memories_for_observatory=lambda n: [{"id": 1, "user_prompt": SAID, "agent_response": "I hear you", "created_at": 4.0, "effective_weight": 1.5}])
    state = types.SimpleNamespace(memory=types.SimpleNamespace(get_memory_status=lambda: {"persistent_count": 1, "cognee_ready": True}))
    app = types.SimpleNamespace(state=types.SimpleNamespace(titan_hcl=types.SimpleNamespace(memory=memory), titan_state=state))
    answer = asyncio.run(dashboard.get_memory_status(types.SimpleNamespace(app=app, headers={})))
    body = answer if isinstance(answer, dict) else json.loads(answer.body)
    told = json.dumps(body)
    for word in ("Alena", "worry", "My name", "Hana", "evening", "hear you"):
        assert word not in told, word
    nodes = body["data"]["nodes"]
    assert [(n["id"], n["text"], n["tier"]) for n in nodes] == [("1", "Solana Architecture", "persistent"), ("2", "Conversation", "mempool")]
    assert body["data"]["top_memories"][0]["weight"] == 1.5 and all(n["hash"] for n in nodes), "the page still shows how his memory lives"
