"""What the model provider says when it fails is not what Titan says."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Queue
from unittest.mock import MagicMock

import pytest

from titan_hcl import bus
from titan_hcl.proxies.agno_proxy import _translate_reply

pytestmark = pytest.mark.usefixtures("titan_data_dir")
BILL = "your subscription payment is past due, please update your payment method"


@pytest.fixture
def provider():
    """``provider.fails`` → 402 with a bill; otherwise an ordinary answer."""
    class Provider(BaseHTTPRequestHandler):
        fails = True

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            said = {"error": {"message": BILL}} if Provider.fails else {
                "id": "1", "object": "chat.completion", "created": 1, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "I am Titan, and I am here."}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            body = json.dumps(said).encode()
            self.send_response(402 if Provider.fails else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Provider.url = f"http://127.0.0.1:{server.server_port}/v1"
    yield Provider
    server.shutdown()
    server.server_close()


def _ask(provider, handler_name, kind):
    from agno.agent import Agent
    from agno.models.openai.like import OpenAILike
    from titan_hcl.modules import agno_worker
    from titan_hcl.modules.agno_worker_plugin import WorkerPlugin
    agent = Agent(model=OpenAILike(id="m", api_key="none", base_url=provider.url, max_retries=0), telemetry=False)
    sent, stats = Queue(), {"in_flight": 0, "total_chats_24h": 0, "last_chat_ts": 0.0}
    msg = {"type": kind, "src": "api", "rid": "r1",
           "payload": {"request_id": "q1", "message": "How are you?", "user_id": "rio", "session_id": "s1"}}
    asyncio.run(getattr(agno_worker, handler_name)(
        msg, agent, WorkerPlugin(bus_client=MagicMock()), sent, "agno_worker", stats))
    return [m for m in list(sent.queue) if m["type"] in (bus.CHAT_RESPONSE, bus.CHAT_STREAM_CHUNK)], stats


def test_a_failed_model_is_said_in_his_own_words(provider, caplog):
    (reply,), stats = _ask(provider, "_handle_chat_request", bus.CHAT_REQUEST)
    http = _translate_reply(reply, "s1")
    assert "language model is not answering" in http["body"]["response"] and http["body"]["mode"] == bus.CHAT_MODE_OWN_WORDS
    assert "past due" not in json.dumps(http), "the visitor reads the provider's bill"
    assert BILL in caplog.text, "the operator must be able to read why"
    assert stats["total_chats_24h"] == 0


def test_the_same_for_the_streamed_chat(provider):
    parts, stats = _ask(provider, "_handle_chat_stream_request", bus.CHAT_STREAM_REQUEST)
    assert "past due" not in json.dumps([p["payload"] for p in parts])
    assert "language model is not answering" in "".join(p["payload"]["chunk"] for p in parts)
    assert parts[-1]["payload"]["done"] and parts[-1]["payload"]["mode"] == bus.CHAT_MODE_OWN_WORDS
    assert stats["total_chats_24h"] == 0


def test_an_answer_still_comes_through_both_ways(provider):
    provider.fails = False
    (reply,), _ = _ask(provider, "_handle_chat_request", bus.CHAT_REQUEST)
    assert reply["payload"]["response"] == "I am Titan, and I am here." and not reply["payload"]["error"]
    parts, _ = _ask(provider, "_handle_chat_stream_request", bus.CHAT_STREAM_REQUEST)
    assert "".join(p["payload"]["chunk"] for p in parts) == "I am Titan, and I am here."
