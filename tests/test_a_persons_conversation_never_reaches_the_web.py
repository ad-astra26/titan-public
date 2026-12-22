"""What a person tells Titan goes to the web only when it is a question for the web."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from test_one_honest_web_search_client import QUESTION, _researcher, stand_in_world
from titan_hcl import bus as titan_bus
from titan_hcl.logic import web_search_client as wsc
from titan_hcl.modules import agno_hooks

pytestmark = pytest.mark.usefixtures("titan_data_dir")
PRIVATE = ["I feel invisible at work and it's wearing me down.", "feeling invisible today", "lonely"]


@pytest.fixture
def world(monkeypatch):
    return stand_in_world(monkeypatch)


def _plugin():
    sent = []
    return SimpleNamespace(sage_researcher=_researcher(), bus=SimpleNamespace(publish=sent.append), sent=sent,
                           _full_config={"knowledge": {"agno_shared_cache_enabled": False}})


def _outside(world) -> list[str]:
    """Every request that left for anything but Titan's own model endpoint."""
    return [str(r.url) for r in world.requests if r.url.path != "/v4/llm-distill"]


@pytest.mark.parametrize("said", PRIVATE)      # long; short enough for a direct encyclopedia lookup; one dictionary word
def test_conversation_sends_nothing_outside(world, said):
    world.subject = "NONE"
    findings, reason = asyncio.run(agno_hooks._research_or_reason(_plugin(), said))
    assert _outside(world) == []
    assert findings == "" and reason == agno_hooks.NOT_FOR_THE_WEB


def test_when_nobody_can_tell_nothing_is_sent_and_it_says_so(world):
    world.subject = ""       # the model did not answer
    findings, reason = asyncio.run(agno_hooks._research_or_reason(_plugin(), PRIVATE[0]))
    assert _outside(world) == [] and findings == ""
    assert "could not tell" in reason and reason != agno_hooks.NOT_FOR_THE_WEB


@pytest.mark.parametrize("answer", ["Charles Bridge", "WEB"])
def test_a_question_for_the_web_is_searched_and_read_only_once(world, answer):
    world.subject = answer
    findings, reason = asyncio.run(agno_hooks._research_or_reason(_plugin(), QUESTION))
    assert findings and not reason and len(world.searches()) == 1
    asked = [r for r in world.requests if b"web_search_subject" in r.content]
    assert len(asked) == 1, "the same question was read twice"


def _background(plugin, prompt):
    async def turn():
        agno_hooks._request_background_knowledge(plugin, prompt, {"topic": "invisible work wearing",
                                                                  "requestor": "knowledge_enforcement"})
        await asyncio.gather(*agno_hooks._background_readings)
    asyncio.run(turn())
    return [m["payload"]["topic"] for m in plugin.sent if m["type"] == titan_bus.CGN_KNOWLEDGE_REQ]


def test_background_research_gets_the_subject_of_a_question_and_nothing_of_a_conversation(world):
    world.subject = "NONE"
    assert _background(_plugin(), PRIVATE[0]) == []
    world.subject = ""
    assert _background(_plugin(), PRIVATE[0]) == []
    world.subject = "Charles Bridge"
    assert _background(_plugin(), QUESTION) == ["Charles Bridge"]
    world.subject = "WEB"
    assert _background(_plugin(), "how do people learn to trust each other") == ["invisible work wearing"]


def test_the_chat_worker_has_no_other_road_to_background_research():
    src = open(agno_hooks.__file__, encoding="utf-8").read()
    body = src[src.index("def _request_background_knowledge("):]
    body = body[:body.index("\ndef ", 10)]
    assert src.count("CGN_KNOWLEDGE_REQ, \"pre_hook\"") == body.count("CGN_KNOWLEDGE_REQ, \"pre_hook\"") == 1


def test_titans_own_topics_are_not_held_back(world):
    """`shelter`, `emotion`: the same question calls them NONE. They are his, not a person's words."""
    world.subject = "NONE"
    assert asyncio.run(wsc.search("shelter", searxng_url="http://sx:8080")).rows
