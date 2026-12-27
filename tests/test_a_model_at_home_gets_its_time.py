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


@pytest.mark.parametrize("url, at_home", [("http://localhost:11434/v1", True), ("http://127.0.0.1:11434/v1", True), ("http://203.0.113.10:11434/v1", True),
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
