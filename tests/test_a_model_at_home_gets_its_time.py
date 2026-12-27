"""A language model on the user's own machine: it needs longer than a cloud, and it is the only one there,
whatever name the code asks for.
"""
from __future__ import annotations

import asyncio
import time

import pytest
from agno.models.openai.like import OpenAILike

from titan_hcl.inference import lines as L
from titan_hcl.inference.whole_answer import WholeAnswerModel

HOME = {"ollama_cloud_base_url": "http://localhost:11434/v1", "ollama_cloud_light_model": "qwen3:1.7b", "ollama_cloud_heavy_model": "qwen3:8b"}


@pytest.mark.parametrize("url, at_home", [("http://localhost:11434/v1", True), ("http://127.0.0.1:11434/v1", True), ("http://192.0.2.20:11434/v1", True),
                                          ("http://[::1]:11434/v1", True), ("https://ollama.com/v1", False), ("https://openrouter.ai/api/v1", False)])
def test_a_line_knows_whether_its_model_is_at_home(url, at_home):
    assert L.Line("ollama_cloud", url, "k", "m").at_home is at_home


def test_at_home_every_name_means_a_model_that_is_there():
    line = L.lines(HOME, "ollama_cloud", "qwen3:8b")[0]
    assert (line.model("gemma4:31b"), line.model("gpt-oss:20b"), line.model("qwen3:1.7b")) == ("qwen3:8b", "qwen3:8b", "qwen3:1.7b")
    cloud = L.lines({**HOME, "ollama_cloud_base_url": "https://ollama.com/v1"}, "ollama_cloud", "qwen3:8b")[0]
    assert cloud.model("gemma4:31b") == "gemma4:31b"


def test_at_home_a_person_waits_as_long_as_the_api_does_and_in_the_cloud_as_before(monkeypatch):
    """Through the model his voice uses: how long it lets the line work."""
    waited = []

    async def slow(self, *a, **k):
        await asyncio.sleep(3600)

    async def measured(awaitable, within):
        awaitable.close()
        waited.append(within)
        raise asyncio.TimeoutError

    monkeypatch.setattr(OpenAILike, "ainvoke", slow)
    monkeypatch.setattr("titan_hcl.inference.whole_answer.asyncio.wait_for", measured)
    for url in ("http://localhost:11434/v1", "https://ollama.com/v1"):
        model = WholeAnswerModel(id="m", api_key="k", base_url=url, lines=L.lines({**HOME, "ollama_cloud_base_url": url}, "ollama_cloud", "m"))
        with pytest.raises(Exception, match="no answer within"):
            asyncio.run(model.ainvoke(messages=[]))
    assert waited[0] == pytest.approx(L.AT_HOME_S, abs=1) and waited[1] == pytest.approx(15, abs=1)
    from titan_hcl.api.agno_bridge_client import AgnoBridgeClient
    import inspect
    assert L.AT_HOME_S < inspect.signature(AgnoBridgeClient.__init__).parameters["request_timeout_s"].default


def test_his_other_calls_wait_too(monkeypatch):
    """What the provider gives the network for one question."""
    from titan_hcl.inference.ollama_cloud import OllamaCloudProvider
    seen = []

    async def ask(self, line, ours, messages, temperature, max_tokens, timeout, waits):
        seen.append(timeout)
        return "yes"

    monkeypatch.setattr(OllamaCloudProvider, "_ask", ask)
    for url in ("http://localhost:11434/v1", "https://ollama.com/v1"):
        asyncio.run(OllamaCloudProvider({**HOME, "ollama_cloud_api_key": "k", "ollama_cloud_base_url": url}).chat([{"role": "user", "content": "x"}], timeout=8.0))
    assert seen[0] == pytest.approx(L.AT_HOME_S, abs=1) and seen[1] == pytest.approx(8, abs=1)




@pytest.fixture
def slow_at_home(titan_data_dir):
    """A server on this machine that never gets done. How long each question was left with it."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    over, came = threading.Event(), []

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            came.append(time.monotonic())
            over.wait(20)

        def log_message(self, *_a):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    from titan_hcl.inference.ollama_cloud import OllamaCloudProvider
    yield OllamaCloudProvider({"ollama_cloud_base_url": f"http://127.0.0.1:{server.server_port}/v1", "ollama_cloud_light_model": "m", "ollama_cloud_heavy_model": "m"}), came
    over.set()
    server.shutdown()


@pytest.mark.parametrize("door", ["_handle_chat_request", "_handle_chat_stream_request"])
def test_he_speaks_himself_before_the_api_gives_up(slow_at_home, monkeypatch, door):
    """The question was sent 4 s ago, the API waits 11: 2 are left for the model."""
    from queue import Queue
    from unittest.mock import MagicMock

    from agno.agent import Agent
    from titan_hcl.logic import felt_words
    from titan_hcl.modules import agno_worker
    from titan_hcl.modules.agno_worker_plugin import WorkerPlugin
    monkeypatch.setattr(felt_words, "own_words", lambda moments, count=3: [["calm", "bright"]])
    provider, came = slow_at_home
    sent, start = Queue(), time.monotonic()
    asyncio.run(asyncio.wait_for(getattr(agno_worker, door)(
        {"type": "", "src": "api", "rid": "r1", "payload": {"request_id": "q1", "message": "How are you?", "user_id": "rio", "session_id": "s1",
                                                            "timeout": 11.0, "ts": time.time() - 4.0}},
        Agent(model=provider.get_agno_model(), telemetry=False), WorkerPlugin(bus_client=MagicMock()), sent, "agno_worker",
        {"in_flight": 0, "total_chats_24h": 0, "last_chat_ts": 0.0}), 15))
    assert came and time.monotonic() - start < 7
    said = str([sent.get() for _ in range(sent.qsize())])
    assert "calm" in said, said[-600:]


@pytest.mark.parametrize("handler, kind", [("_handle_distill", "LLM_DISTILL_REQUEST"), ("_handle_score", "LLM_SCORE_REQUEST")])
def test_nobody_computes_for_somebody_who_has_left(slow_at_home, handler, kind):
    from queue import Queue
    from titan_hcl.modules import llm_worker
    provider, came = slow_at_home
    loop, start = asyncio.new_event_loop(), time.monotonic()
    getattr(llm_worker, handler)({"type": kind, "src": "x", "rid": "r", "ts": time.time(), "payload": {"text": "t", "prompt": "t", "timeout": 3.0}},
                                 provider, Queue(), "llm", loop)
    loop.close()
    assert came and time.monotonic() - start < 6
    assert L.NEEDED_BY.get() is None, "the next question has its own time"


def test_a_helper_question_leaves_the_time_to_the_answer(slow_at_home):
    provider, came = slow_at_home

    async def on_the_way():
        L.A_PERSON_WAITS.set(True)
        return await provider.chat([{"role": "user", "content": "x"}], timeout=2.0)
    start = time.monotonic()
    assert asyncio.run(on_the_way()) == ""
    assert came and time.monotonic() - start < 5


def test_the_api_says_how_long_it_waits():
    """So that the time in his chat worker is the one that counts at the door."""
    from titan_hcl.api.agno_bridge_client import AgnoBridgeClient
    sent = []

    async def ask():
        bridge = AgnoBridgeClient.__new__(AgnoBridgeClient)
        bridge.__dict__.update(_send_queue=object(), _loop=None, _request_count=0, _stream_count=0, _error_count=0, _pending_responses={}, _pending_streams={},
                               _timeout=0.05, _last_error=None)
        bridge._send_request = lambda rid, kind, payload: sent.append(payload) or True
        await bridge.chat("hi", user_id="u", session_id="s")
        async for _ in bridge.chat_stream("hi", user_id="u", session_id="s"):
            pass
    asyncio.run(ask())
    assert [p["timeout"] for p in sent] == [0.05, 0.05]


@pytest.mark.parametrize("model, effort", [("qwen3:1.7b", "none"), ("gpt-oss:20b", "low")])
def test_a_model_at_home_answers_instead_of_thinking_aloud(model, effort):
    """A model that cannot think takes the word too. gpt-oss cannot do without. Both ways he asks: his voice and his
    own work.
    """
    from titan_hcl.inference.ollama_cloud import OllamaCloudProvider
    cfg = {"ollama_cloud_base_url": "http://localhost:11434/v1", "ollama_cloud_light_model": model, "ollama_cloud_heavy_model": model, "ollama_cloud_chat_model": model}
    line = L.lines(cfg, "ollama_cloud", model)[0]
    assert line.body(model) == {"reasoning_effort": effort}
    voice = OllamaCloudProvider(cfg).get_agno_model()
    sent = voice._on(voice.lines[0], True).get_request_params()
    assert sent["extra_body"]["reasoning_effort"] == effort and "reasoning_effort" not in sent
    cloud = L.lines({**cfg, "ollama_cloud_base_url": "https://ollama.com/v1"}, "ollama_cloud", model)[0]
    assert cloud.body(model) == {}
