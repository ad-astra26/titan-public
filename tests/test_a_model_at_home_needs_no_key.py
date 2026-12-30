"""A language model on the user's own machine has no key, and nobody told the code: the chat ended with
"OPENAI_API_KEY not set", the list of models with "Illegal header value b'Bearer '", and the workers for
summaries, consolidation and teaching had no model at all. Found in the trial installation: a Titan at home
with Ollama could not say one word. Here a real server on this machine stands in for Ollama; it refuses a call
without a proper header.
"""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from titan_hcl.inference import get_provider, his_provider
from titan_hcl.inference.lines import lines


@pytest.fixture
def ollama(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def _say(self, what):
            body = json.dumps(what).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._say({"data": [{"id": "small"}]})

        def do_POST(self):
            asked.append(self.headers.get("Authorization"))
            self.rfile.read(int(self.headers["Content-Length"]))
            self._say({"id": "1", "object": "chat.completion", "created": 1, "model": "small", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                       "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "I am here."}}]})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    yield asked, {
        "ollama_cloud": {"inference_provider": "ollama_cloud", "ollama_cloud_base_url": url, "ollama_cloud_api_key": "", "ollama_cloud_chat_model": "small",
                         "ollama_cloud_light_model": "small", "ollama_cloud_heavy_model": "small"},
        "custom": {"inference_provider": "custom", "custom_base_url": url, "custom_llm_api_key": "", "custom_model_id": "small"},
    }
    server.shutdown()


@pytest.mark.parametrize("name", ["ollama_cloud", "custom"])
def test_he_talks_and_thinks_with_it(ollama, name, monkeypatch):
    asked, cfgs = ollama
    cfg = cfgs[name]
    monkeypatch.setattr("titan_hcl.params.get_params", lambda _section: cfg)
    assert his_provider(), "his workers would do without a model"
    provider = get_provider(name, cfg)
    assert asyncio.run(provider.chat(messages=[{"role": "user", "content": "hello"}], model="small", max_tokens=5))

    from agno.agent import Agent
    said = Agent(model=provider.get_agno_model(), telemetry=False).run("hello")
    assert "I am here." in str(said.content)
    assert len(asked) == 2 and all(a and a.split()[1:] for a in asked), asked


@pytest.mark.parametrize("cfg, has", [
    ({"inference_provider": "ollama_cloud"}, False),                                                          # the cloud wants a key
    ({"inference_provider": "ollama_cloud", "ollama_cloud_base_url": "https://ollama.com/v1"}, False),
    ({"inference_provider": "ollama_cloud", "ollama_cloud_api_key": "k"}, True),
    ({"inference_provider": "ollama_cloud", "ollama_cloud_base_url": "http://gpu-box:11434/v1"}, True),       # another computer in the house, by its name
    ({"inference_provider": "openrouter"}, False),
    ({"inference_provider": "openrouter", "ollama_cloud_api_key": "k"}, False),                               # a key for a house he does not ask
    ({"inference_provider": "openrouter", "inference_backup": "ollama_cloud", "ollama_cloud_api_key": "k"}, True),
    ({"inference_provider": "openrouter", "openrouter_api_key": "k"}, True),
    ({"inference_provider": "openrouter", "internal_inference_provider": "ollama_cloud", "openrouter_api_key": "k"}, False),
])
def test_who_has_a_model(cfg, has, monkeypatch):
    monkeypatch.setattr("titan_hcl.params.get_params", lambda _section: cfg)
    assert bool(his_provider()) is has


def test_an_empty_key_for_a_cloud_stays_empty():
    """So that he can say the key is missing, instead of sending a wrong one."""
    assert lines({"ollama_cloud_api_key": ""}, "ollama_cloud", "m")[0].key == ""
    assert lines({"openrouter_api_key": ""}, "openrouter", "m")[0].key == ""
