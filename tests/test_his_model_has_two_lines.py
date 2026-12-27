"""His language model has a second line: when the first is down, a person who waits is answered on the other, by
the same model.
"""
import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from agno.agent import Agent

from titan_hcl.inference import get_provider, lines


class _Service:
    def __init__(self):
        self.asked, self.way, self.over = [], "answers", threading.Event()
        me = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, status, what):
                body = json.dumps(what).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send(200, {"data": [{"id": "google/gemma-4-31b-it"}]})

            def do_POST(self):
                asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                me.asked.append({**asked, "key": self.headers["Authorization"],
                                 "called": [self.headers[h] for h in ("HTTP-Referer", "X-OpenRouter-Title", "X-OpenRouter-App-Visibility")]})
                if me.way == "hangs":
                    me.over.wait(8)
                    return
                if isinstance(me.way, int):
                    return self._send(me.way, {"error": {"message": "no", "code": me.way}})
                self._send(200, {"id": "x", "object": "chat.completion", "created": 1, "model": asked["model"],
                                 "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "I am here."}}],
                                 "usage": {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11, "cost": 0.00035}})

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"


@pytest.fixture
def two(a_cloud_on_this_machine):
    first, second = _Service(), _Service()
    yield first, second
    for s in (first, second):
        s.over.set()
        s.server.shutdown()
        s.server.server_close()


def _he(two, **more):
    first, second = two
    return get_provider("openrouter", {"openrouter_api_key": "one", "openrouter_base_url": first.url, "ollama_cloud_api_key": "two",
                                       "ollama_cloud_base_url": second.url, "inference_backup": "ollama_cloud", **more})


def _asks_in_the_background(he):
    return asyncio.run(he.complete("How are you?", max_tokens=20, timeout=5))


def _asks_for_a_person(he):
    async def ask():
        lines.A_PERSON_WAITS.set(True)
        return await he.chat([{"role": "user", "content": "How are you?"}], max_tokens=20, timeout=2)
    return asyncio.run(ask())


def _chats(he, within=2.0):
    model = he.get_agno_model()
    model.answer_within_s = within
    return asyncio.run(Agent(model=model, telemetry=False).arun("How are you?")).content


@pytest.mark.parametrize("ask", [_asks_in_the_background, _asks_for_a_person, _chats])
def test_the_first_line_answers_and_the_second_is_left_alone(two, ask):
    first, second = two
    assert (ask(_he(two), within=15.0) if ask is _chats else ask(_he(two))) == "I am here."      # not about time: the first call of a process loads a lot
    asked, = first.asked
    assert (asked["model"], asked["key"]) == ("google/gemma-4-31b-it", "Bearer one") and not second.asked
    assert asked["reasoning"] == {"enabled": False} and asked["provider"]["data_collection"] == "deny"
    assert asked["called"] == ["http://titan.localhost", "titan", "hidden"], "never without the last: it would make a public page"
    assert 0 < asked["provider"]["max_price"]["prompt"] <= 0.2, "no house that asks three times as much for the same"
    assert asked["max_tokens"] > 0


@pytest.mark.parametrize("ask", [_asks_for_a_person, _chats])
@pytest.mark.parametrize("way", [401, 402, 429, 503, "hangs"])
def test_a_person_is_answered_on_the_second_line(two, ask, way):
    first, second = two
    first.way = way
    he, start = _he(two), time.monotonic()
    assert ask(he) == "I am here." and time.monotonic() - start < 2.6
    asked, = second.asked
    assert (asked["model"], asked["key"]) == ("gemma4:31b", "Bearer two"), "the same model by its name there"
    assert "provider" not in asked and "reasoning" not in asked and asked["called"] == [None] * 3
    assert len(first.asked) == 1
    assert ask(he) == "I am here." and len(first.asked) == 1, "a line that has just failed is left alone for a moment"


@pytest.mark.parametrize("way", [402, 503])
def test_his_background_work_does_not_go_to_the_second_line(two, way):
    first, second = two
    first.way = way
    assert _asks_in_the_background(_he(two)) == "" and not second.asked


@pytest.mark.parametrize("ask", [_asks_for_a_person, _chats])
@pytest.mark.parametrize("way, answers", [(402, 2), (403, 2), (503, 4)])
def test_a_spent_first_line_does_not_run_on_at_the_shared_credit(two, ask, way, answers, monkeypatch):
    monkeypatch.setattr(lines, "ANSWERS_WHEN_SPENT", 2)
    from agno.exceptions import ModelProviderError
    first, second = two
    first.way = way
    he = _he(two)
    for _ in range(4):
        try:
            ask(he)
        except ModelProviderError:
            pass
    assert len(second.asked) == answers


def test_the_first_line_comes_back(two):
    first, second = two
    first.way = 503
    he = _he(two)
    _chats(he)
    he._lines[0].rests_until = 0.0
    first.way = "answers"
    assert _chats(he) == "I am here." and len(second.asked) == 1 and not he._lines[0].failures


def test_both_down_is_said_and_takes_no_longer_than_a_person_waits(two):
    two[0].way = two[1].way = "hangs"
    from agno.exceptions import ModelProviderError
    start = time.monotonic()
    said = None
    try:
        said = _chats(_he(two))
    except ModelProviderError:
        pass
    assert said != "I am here." and time.monotonic() - start < 3


def test_without_a_second_line_nothing_changes(two):
    first, second = two
    first.way = 503
    assert _asks_for_a_person(_he(two, inference_backup="")) == "" and not second.asked
    assert [ln.name for ln in _he(two, ollama_cloud_api_key="", ollama_cloud_base_url="https://ollama.com/v1")._lines] == ["openrouter"], "a cloud without a key is none"


def test_his_size_classes_are_found_at_the_first_line(two):
    assert _he(two, ollama_cloud_heavy_models=["gemma4:31b"]).resolve_model_class("heavy") == "gemma4:31b"
    assert _he(two, ollama_cloud_heavy_models=["google/gemma-4-31b-it"]).resolve_model_class("heavy") == "google/gemma-4-31b-it"


def test_each_call_says_what_it_cost(two, caplog):
    with caplog.at_level("INFO"):
        _chats(_he(two))
        _asks_in_the_background(_he(two))
    said = [r.getMessage() for r in caplog.records if r.getMessage().startswith("[Model]")]
    assert len(said) == 2 and all("line=openrouter" in s and "usd=0.000350" in s and "in=7 out=4" in s for s in said)
    assert "for=person" in said[0] and "for=background" in said[1]


def test_a_conversation_is_kept_and_goes_on(two, tmp_path):
    from agno.db.sqlite import AsyncSqliteDb

    async def turns():
        for text in ("My cat is called Mia.", "What is my cat called?"):        # a new agent each time, as in his chat: only the store connects them
            await Agent(model=_he(two).get_agno_model(), db=AsyncSqliteDb(db_file=str(tmp_path / "s.db")), add_history_to_context=True,
                        telemetry=False).arun(text, session_id="one", user_id="p")
    asyncio.run(turns())
    assert "My cat is called Mia." in str(two[0].asked[-1]["messages"])


@pytest.mark.parametrize("name", ["openrouter", "ollama_cloud", "custom", "venice"])
def test_no_chat_model_is_without_an_upper_length(name):
    model = get_provider(name, {f"{name}_api_key": "k", "custom_llm_api_key": "k"}).get_agno_model()
    assert model.max_tokens


def test_the_kernel_knows_every_setting_the_lines_read():
    import re
    import tomllib
    from pathlib import Path
    known = tomllib.loads((Path(lines.__file__).parents[1] / "config_schema.toml").read_text())
    known = {k for table in known.values() if isinstance(table, dict) for k in table} | set(known)
    read = set(re.findall(r'cfg\.get\("(\w+)"', Path(lines.__file__).read_text())) - {"api_key"}
    assert {"openrouter_base_url", "inference_backup"} <= read and {f"inference.{k}" for k in read} <= known, "the kernel refuses to boot on a setting its schema does not have"
