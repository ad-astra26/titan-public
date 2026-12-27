"""When his language model does not answer, a person hears one honest sentence of Titan's own within 20 seconds."""
import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Queue
from unittest.mock import MagicMock

import httpx
import pytest

from titan_hcl import bus
from titan_hcl.inference.ollama_cloud import OllamaCloudProvider
from titan_hcl.inference.whole_answer import WholeAnswerModel
from titan_hcl.logic import felt_words

pytestmark = pytest.mark.usefixtures("titan_data_dir")
BOTH = pytest.mark.parametrize("door", ["_handle_chat_request", "_handle_chat_stream_request"])
WAYS = pytest.mark.parametrize("way", ["hangs", "refuses"])


@pytest.fixture
def provider(a_cloud_on_this_machine):
    class Provider(BaseHTTPRequestHandler):
        way, over = "hangs", threading.Event()

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if Provider.way == "hangs":
                Provider.over.wait(8)
                return
            body = json.dumps({"error": "too many concurrent requests"} if Provider.way == "refuses" else {
                "id": "1", "object": "chat.completion", "created": 1, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "I am here."}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(429 if Provider.way == "refuses" else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Provider.url = f"http://127.0.0.1:{server.server_port}/v1"
    yield Provider
    Provider.over.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def ask(provider, monkeypatch):
    """ask(door) → what the person reads, the last message, the counts, the seconds it took."""
    from agno.agent import Agent

    from titan_hcl.modules import agno_worker
    from titan_hcl.modules.agno_worker_plugin import WorkerPlugin
    monkeypatch.setattr(felt_words, "own_words", lambda moments, count=3: [["calm", "bright"]])

    def run(door):
        model = OllamaCloudProvider({"ollama_cloud_api_key": "k", "ollama_cloud_base_url": provider.url}).get_agno_model()
        model.answer_within_s = 1.0
        sent, stats = Queue(), {"in_flight": 0, "total_chats_24h": 0, "last_chat_ts": 0.0}
        start = time.monotonic()
        asyncio.run(getattr(agno_worker, door)(
            {"type": "", "src": "api", "rid": "r1", "payload": {"request_id": "q1", "message": "How are you?", "user_id": "rio", "session_id": "s1"}},
            Agent(model=model, telemetry=False), WorkerPlugin(bus_client=MagicMock()), sent, "agno_worker", stats))
        parts = [m["payload"] for m in list(sent.queue) if m["type"] in (bus.CHAT_RESPONSE, bus.CHAT_STREAM_CHUNK)]
        return "".join(p.get("response") or p.get("chunk") or "" for p in parts), parts[-1], stats, time.monotonic() - start
    return run


@BOTH
@WAYS
def test_a_person_hears_him_and_not_an_error(ask, provider, door, way):
    provider.way = way
    said, last, stats, took = ask(door)
    assert "language model is not answering" in said and "I feel calm and bright" in said
    assert not last.get("error") and last["mode"] == bus.CHAT_MODE_OWN_WORDS
    assert "concurrent" not in said
    assert took < 5, f"{took:.1f} s for a model that may take 1 s"
    assert stats["total_chats_24h"] == 0, "it is no answer of the model and is not counted as one"


@BOTH
def test_an_answer_of_the_model_is_not_marked(ask, provider, door):
    provider.way = "answers"
    said, last, stats, _ = ask(door)
    assert said == "I am here." and last["mode"] != bus.CHAT_MODE_OWN_WORDS and stats["total_chats_24h"] == 1


def test_the_model_has_fifteen_seconds():
    assert WholeAnswerModel(id="m").answer_within_s == 15.0


@pytest.mark.parametrize("words", [[[]], None])
def test_he_claims_no_feeling_he_has_no_word_for(monkeypatch, words):
    def own_words(*_, **__):
        if words is None:
            raise felt_words.sqlite3.OperationalError("unable to open database file")
        return words
    monkeypatch.setattr(felt_words, "own_words", own_words)
    said = felt_words.without_a_model()
    assert "feel" not in said and "language model is not answering" in said


def _persona(answer):
    from titan_hcl.logic.persona_utils import PersonaAgent
    persona = PersonaAgent.__new__(PersonaAgent)
    persona.__dict__.update(key="elara", session_id="s", x_handle="elara", internal_key="k", api_base="http://titan", prompts_sent=0,
                            total_latency=0.0, successes=0, failures=0,
                            _client=httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=answer))))
    return asyncio.run(persona.send_to_titan("How are you?"))


def test_a_persona_does_not_take_it_for_his_answer():
    """Its answers are scored and he learns from them."""
    silent = _persona({"response": "My language model is not answering right now.", "mode": bus.CHAT_MODE_OWN_WORDS})
    assert silent["success"] is False and silent["response"] == "" and silent["status_code"] != 200
    assert _persona({"response": "I am here.", "mode": "Sovereign"})["response"] == "I am here."
