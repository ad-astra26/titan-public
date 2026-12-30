"""His language model, its address and its keys are changed while he runs: the next question already goes to the
new one.
"""
import ast
import asyncio
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import titan_hcl.params as params
from titan_hcl import bus
from tests.test_config_phaseb_get_params import _write_slot, shm  # noqa: F401
from tests.test_his_model_has_two_lines import two  # noqa: F401

HERE = Path(__file__).resolve().parents[1] / "titan_hcl"


@pytest.fixture
def settings(two, shm):  # noqa: F811
    first, second = two
    now = {"inference_provider": "ollama_cloud", "ollama_cloud_api_key": "one", "ollama_cloud_base_url": first.url,
           "ollama_cloud_chat_model": "voice-1", "ollama_cloud_light_model": "light-1",
           "ollama_cloud_heavy_model": "heavy-1", "openrouter_api_key": "router", "openrouter_base_url": second.url}
    slot = []

    def change(**what):
        import msgpack
        now.update(what)
        if not slot:
            slot.append(_write_slot(shm, "inference", now))
        else:
            slot[0].write_variable(msgpack.packb(now, use_bin_type=True))
        time.sleep(1.1)
    change()
    return SimpleNamespace(change=change, now=now, first=first, second=second)


def _asked(service):
    return [(a["key"], a["model"]) for a in service.asked]


NEW = {"address": lambda s: {"ollama_cloud_base_url": s.second.url, "ollama_cloud_api_key": "new", "ollama_cloud_chat_model": "voice-2",
                              "ollama_cloud_light_model": "light-2"},
       "provider": lambda s: {"inference_provider": "openrouter", "ollama_cloud_chat_model": "some/voice-2", "ollama_cloud_light_model": "some/light-2"}}


@pytest.mark.parametrize("what, then", [("address", ("Bearer new", "light-2")), ("provider", ("Bearer router", "some/light-2"))])
def test_his_own_work_asks_the_new_one(settings, what, then):
    from titan_hcl.modules.llm_worker import llm_worker_main
    to, back = queue.Queue(), queue.Queue()
    worker = threading.Thread(target=llm_worker_main, args=(to, back, "llm", dict(settings.now)), daemon=True)
    worker.start()

    def distill():
        to.put({"type": bus.LLM_DISTILL_REQUEST, "src": "me", "dst": "llm", "rid": "r", "ts": time.time(), "payload": {"text": "a page"}})
        until = time.monotonic() + 20
        while time.monotonic() < until:
            said = back.get(timeout=20)
            if said["type"] == bus.LLM_DISTILL_RESPONSE:
                return said["payload"]["result"]
    try:
        assert distill() and _asked(settings.first) == [("Bearer one", "light-1")]
        settings.change(**NEW[what](settings))
        assert distill() and _asked(settings.second) == [then]
        assert len(settings.first.asked) == 1
    finally:
        to.put({"type": bus.MODULE_SHUTDOWN, "payload": {}})
        worker.join(20)


@pytest.mark.parametrize("what, then", [("address", ("Bearer new", "voice-2")), ("provider", ("Bearer router", "some/voice-2"))])
def test_the_chat_asks_the_new_one(settings, what, then, tmp_path):
    from agno.models.message import Message
    from titan_hcl.modules.agno_agent_factory import build_shared_chat_context, make_agent
    # what he read at his start still lies in his plugin; it must not win over what is set now
    plugin = SimpleNamespace(_full_config={"inference": dict(settings.now)})
    ctx = build_shared_chat_context(plugin, {"session_db_path": str(tmp_path / "s.db")})

    def ask():
        return asyncio.run(make_agent(ctx).model.ainvoke(messages=[Message(role="user", content="How are you?")],
                                                         assistant_message=Message(role="assistant"))).content
    assert ask() and _asked(settings.first) == [("Bearer one", "voice-1")]
    settings.change(**NEW[what](settings))
    assert ask() and _asked(settings.second) == [then]


def test_a_model_for_one_kind_of_work(settings):
    from titan_hcl.inference import get_model_for_task
    assert get_model_for_task("research_distill") == "heavy-1"
    settings.change(ollama_cloud_heavy_model="heavy-2")
    assert get_model_for_task("research_distill") == "heavy-2"


def test_a_first_key_is_enough_and_a_wrong_name_leaves_the_old_one(settings):
    from titan_hcl.inference import his_provider
    settings.change(ollama_cloud_api_key="", ollama_cloud_base_url="https://ollama.com/v1")
    his = his_provider()
    assert not his                                                       # a cloud without a key: no model
    settings.change(ollama_cloud_api_key="one", ollama_cloud_base_url=settings.first.url)
    assert his and his.base_url == settings.first.url
    settings.change(inference_provider="opnrouter")
    assert his.base_url == settings.first.url and his                    # a typing mistake does not take his voice


def test_a_setting_that_is_not_about_the_model_builds_nothing_new(settings):
    from titan_hcl.inference import his_provider
    his = his_provider()
    before = his._now()
    settings.change(autoscale={"provider_max_concurrent": 3})
    assert his._now() is before


def test_nobody_keeps_a_model_of_his_own():
    """A provider that is built from the settings and kept is a second copy of them."""
    kept = [f"{p.relative_to(HERE)}:{n.lineno}" for p in HERE.rglob("*.py") if p.parent.name != "inference"
            for n in ast.walk(ast.parse(p.read_text())) if isinstance(n, ast.Call)
            and (getattr(n.func, "id", None) or getattr(n.func, "attr", None)) in ("get_provider", "_get_provider")]
    assert kept == []
