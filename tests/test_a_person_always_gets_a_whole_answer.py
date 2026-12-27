"""Nobody who talks with Titan gets an empty message or half a sentence."""
import asyncio
import json
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from titan_hcl.inference.adaptive_router import AdaptiveRouter
from titan_hcl.inference.ollama_cloud import OllamaCloudProvider
from titan_hcl.modules import agno_worker
from titan_hcl.modules.agno_agent_factory import SharedChatCtx

MAIN, THINKING = "gemma4:31b", "gpt-oss:20b"
WHOLE = "The river is the Vltava. It runs under Charles Bridge."


class _Provider:
    """Answers each request with the next line of `script`: (content, finish_reason)."""

    def __init__(self, script):
        self.script, self.asked = list(script), []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.asked.append(asked)
                content, finish = outer.script.pop(0)
                body = json.dumps({
                    "id": "x", "object": "chat.completion", "created": 1, "model": asked["model"],
                    "choices": [{"index": 0, "finish_reason": finish,
                                 "message": {"role": "assistant", "content": content, "reasoning": "hm " * 50}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 600, "total_tokens": 601}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"


pytestmark = pytest.mark.usefixtures("a_cloud_on_this_machine")


class _Plugin(SimpleNamespace):
    def __getattr__(self, name):
        return None


@pytest.fixture
def talk(monkeypatch, tmp_path):
    """talk([what the provider says, ...]) → (what the person gets, what his guard read, what the provider was
    asked).
    """
    servers = []
    monkeypatch.setattr(agno_worker, "_adaptive_model_override", lambda plugin, tier: THINKING)
    monkeypatch.setattr(agno_worker, "_router_feedback", lambda *a, **k: None)

    def run(script):
        provider = _Provider(script)
        servers.append(provider.server)
        guard = []

        async def post_hook(run_output, **_):
            guard.append(run_output.content)

        inference = OllamaCloudProvider({"ollama_cloud_api_key": "k", "ollama_cloud_base_url": provider.url})
        ctx = SharedChatCtx(provider=inference, provider_name="stand-in", db=None, pre_hook=lambda **_: None,
                            post_hook=post_hook, guardrail=lambda **_: None, tools=None, skill_context="",
                            description="Titan", base_instructions=["Speak."], agno_kwargs={"telemetry": False})
        plugin = _Plugin(_chat_ctx=ctx, _inference_provider=inference, _dream_reader=SimpleNamespace(read=lambda: {}),
                         _full_config={"chat": {"tiers": [
                             {"name": "personal", "model_class": "heavy", "max_tokens": 600, "reply_guidance": "Short."}]}})
        sent = queue.Queue()
        asyncio.run(agno_worker._handle_chat_request(
            {"src": "api", "rid": "1", "payload": {"message": "Which river?", "user_id": "eva", "session_id": "s"}},
            None, plugin, sent, "agno_worker", {}))
        answers = [m["payload"] for m in list(sent.queue) if m["type"] == "CHAT_RESPONSE"]
        assert len(answers) == 1
        return answers[0], guard, provider.asked

    yield run
    for server in servers:
        server.shutdown()
        server.server_close()


def test_a_whole_answer_is_asked_for_once_and_the_thinking_is_kept_short(talk):
    answer, _, asked = talk([(WHOLE, "stop")])
    assert answer["response"] == WHOLE
    assert [a["model"] for a in asked] == [THINKING]
    assert asked[0]["reasoning_effort"] == "low"


@pytest.mark.parametrize("bad", [("", "length"), ("", "stop"), ("The river is the Vltava. It gathers the", "length")])
def test_an_empty_or_cut_answer_is_asked_for_again_from_the_main_model(talk, bad):
    answer, guard, asked = talk([bad, (WHOLE, "stop")])
    assert answer["response"] == WHOLE and answer["error"] is None
    assert guard == [WHOLE], "his guard and his memory must see the answer the person gets, and only that one"
    assert [a["model"] for a in asked] == [THINKING, MAIN]
    assert asked[1]["max_tokens"] > asked[0]["max_tokens"]
    assert "reasoning_effort" not in asked[1]


def test_cut_twice_ends_at_the_last_whole_sentence(talk):
    answer, _, asked = talk([("The river is", "length"), ("The river is the Vltava. It is long! It gathers the", "length")])
    assert answer["response"] == "The river is the Vltava. It is long!"
    assert len(asked) == 2


def test_the_second_try_failing_keeps_the_whole_part_of_the_first(talk):
    answer, _, _ = talk([("The river is the Vltava. It gathers the", "length"), ("", "stop")])
    assert answer["response"] == "The river is the Vltava."


def test_empty_twice_is_said_openly(talk, titan_data_dir):
    answer, guard, asked = talk([("", "length"), ("", "stop")])
    assert "language model is not answering" in answer["response"] and answer["mode"] == "own_words"
    assert guard == [] and len(asked) == 2


# ── the router without the keep-alive ping ─────────────────────────────────────────────────────────────────────

def _router(path, **cfg):
    return AdaptiveRouter({"model_ladder": [MAIN, THINKING], "router_state_path": str(path), "min_dwell_s": 20.0,
                           "min_samples": 2, "explore_eps": 0.0, "keepalive_enabled": False, **cfg})


def _away_since(router, seconds):
    router._current_arm, router._switched_at = THINKING, time.time() - seconds


def test_without_the_ping_he_returns_to_his_main_model(tmp_path):
    router = _router(tmp_path / "r.json")
    _away_since(router, 5)
    assert router._apply_dwell(MAIN) == THINKING, "held for min_dwell_s, as before"
    _away_since(router, 30)
    assert router._apply_dwell(MAIN) == MAIN


def test_with_the_ping_on_the_main_model_must_be_warm_first(tmp_path):
    router = _router(tmp_path / "r.json", keepalive_enabled=True)
    _away_since(router, 30)
    assert router._apply_dwell(MAIN) == THINKING
    router.monitor.record_warmth(MAIN, 2.0)
    assert router._apply_dwell(MAIN) == MAIN


def test_what_the_router_learns_is_saved_with_every_answer(tmp_path, monkeypatch):
    path = tmp_path / "r.json"
    monkeypatch.setattr(agno_worker, "_get_adaptive_router", lambda: _router(path))
    agno_worker._router_feedback(MAIN, 2.0, 1)
    assert json.loads(path.read_text())["buckets"]["low|light|chat"][MAIN]["n"] == 1


@pytest.mark.parametrize("days,chosen", [(0, THINKING), (60, MAIN)])
def test_old_lessons_are_learned_again_and_kept_aside(tmp_path, days, chosen):
    """In August the main model was slow; those numbers decided every short talk in December."""
    path = tmp_path / "r.json"
    old = {"schema": 2, "buckets": {"low|light|chat": {MAIN: {"r": 0.30, "n": 1609}, THINKING: {"r": 0.33, "n": 409}}},
           "quality_ema": {MAIN: 0.7}, "quality_n": {MAIN: 2963}}
    path.write_text(json.dumps(old))
    then = time.time() - days * 86400
    os.utime(path, (then, then))
    router = _router(path)
    assert router._bandit_choose(1, True) == chosen
    assert router._quality_ema == {MAIN: 0.7}
    kept = [json.loads(p.read_text()) for p in tmp_path.iterdir() if p != path]
    assert kept == ([old] if days else [])
