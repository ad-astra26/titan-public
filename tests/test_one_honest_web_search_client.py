"""Titan searches the web through ONE client; it brings the subject's own page, and it says when it could not
look.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path

import httpx
import pytest

from titan_hcl.logic import web_search_client as wsc
from titan_hcl.logic.knowledge_cache import TTL_FAILURE, KnowledgeCache
from titan_hcl.logic.sage.researcher import StealthSageResearcher

pytestmark = pytest.mark.usefixtures("titan_data_dir")
ROOT = Path(__file__).resolve().parents[1]
QUESTION = "when was Charles Bridge in Prague completed and who commissioned it"
JUNK = [{"url": f"https://junk{i}.example", "title": f"Schwab {i}", "content": "Log in to your account " * 8,
         "engine": "bing"} for i in range(5)]
ALL_DOWN = [["bing", "timeout"], ["brave", "too many requests"], ["duckduckgo", "CAPTCHA"], ["google", "access denied"]]
BRIDGE = {"type": "standard", "title": "Charles Bridge", "extract": "Construction started in 1357 under King Charles IV.",
          "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Charles_Bridge"}}}


class World:
    """What the wire answers, and every request that reached it."""

    def __init__(self):
        self.search = {"results": JUNK, "infoboxes": [], "unresponsive_engines": []}
        self.search_status, self.subject, self.pages, self.delay = 200, "Charles Bridge", {"Charles Bridge": BRIDGE}, 0.0
        self.requests: list[httpx.Request] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        path = request.url.path
        if path == "/v4/llm-distill":
            asked = json.loads(request.content)
            text = self.subject if asked["consumer"] == "web_search_subject" else "The bridge was begun in 1357."
            return httpx.Response(200, json={"status": "ok", "text": text})
        if "wikipedia.org" in request.url.host:
            page = self.pages.get(path.rsplit("/", 1)[-1].replace("_", " ").replace("%20", " "))
            return httpx.Response(200, json=page) if page else httpx.Response(404)
        if path == "/search":
            if isinstance(self.search, Exception):
                raise self.search
            return httpx.Response(self.search_status, json=self.search)
        return httpx.Response(404)

    def searches(self):
        return [r for r in self.requests if r.url.path == "/search"]


def stand_in_world(monkeypatch) -> World:
    """Put `World` on the wire for the length of one test."""
    w = World()
    real = httpx.AsyncClient

    def client(*a, **kw):
        kw.pop("proxy", None)
        return real(*a, **{**kw, "transport": httpx.MockTransport(w)})

    monkeypatch.setattr(httpx, "AsyncClient", client)
    monkeypatch.setattr(wsc, "_api", lambda: ("http://127.0.0.1:7777", "test-key"))
    return w


@pytest.fixture
def world(monkeypatch):
    return stand_in_world(monkeypatch)


def _search(question=QUESTION, **kw):
    return asyncio.run(wsc.search(question, searxng_url="http://sx:8080", **kw))


def test_a_question_about_a_named_thing_brings_that_things_own_page_first(world):
    answer = _search()
    assert answer.rows[0]["title"] == "Charles Bridge" and "1357" in answer.rows[0]["content"]
    assert answer.subject == "Charles Bridge"
    assert len(answer.rows) > 1, "the ordinary search results must still be there"


@pytest.mark.parametrize("said,page", [
    ("NONE", None), ("NONE:", None), ("", None), ("Kamino Finance", None),
    ("Solana", {"type": "disambiguation", "title": "Solana", "extract": "Solana may refer to:"})])
def test_no_subject_or_no_real_page_adds_nothing_and_the_search_goes_on(world, said, page):
    world.subject, world.pages = said, ({said: page} if page else {})
    answer = _search()
    assert [r["engine"] for r in answer.rows] == ["bing"] * len(answer.rows) and answer.rows


def test_an_infobox_is_a_row(world):
    world.subject = "NONE"
    world.search["infoboxes"] = [{"id": "https://en.wikipedia.org/wiki/Zugspitze", "infobox": "Zugspitze",
                                  "content": "2,962 m above sea level", "engine": "wikipedia"}]
    assert "2,962" in _search().rows[0]["content"]


def test_every_engine_down_is_COULD_NOT_LOOK_by_name_never_an_empty_answer(world):
    world.subject, world.search = "NONE", {"results": [], "unresponsive_engines": ALL_DOWN}
    with pytest.raises(wsc.CouldNotLook) as e:
        _search()
    assert all(name in str(e.value) for name in ("bing", "brave", "duckduckgo", "google"))


def test_engines_that_answered_and_found_nothing_is_an_honest_empty(world):
    world.subject, world.search = "NONE", {"results": [], "unresponsive_engines": []}
    assert _search().rows == []


def test_the_subjects_page_still_answers_when_the_search_service_is_down(world):
    world.search = httpx.ConnectError("refused")
    answer = _search()
    assert answer.rows[0]["title"] == "Charles Bridge" and answer.engines_down == ["search service"]


def test_many_searches_run_at_the_same_time_and_each_gets_its_own_answer(world):
    world.delay = 0.2

    async def ten():
        return await asyncio.gather(*(wsc.search(f"{QUESTION} {i}", searxng_url="http://sx:8080") for i in range(10)))

    t0 = time.monotonic()
    answers = asyncio.run(ten())
    took = time.monotonic() - t0
    assert len(answers) == 10 and len(world.searches()) == 10
    assert took < 2.0, f"10 searches of ~0.4 s took {took:.1f} s — they waited for each other"


# ── through the product's own callers ───────────────────────────────

def _researcher():
    r = StealthSageResearcher({"searxng_host": "http://sx:8080", "snippet_min_chars": 60})
    r._llm_internal_key = "test-key"
    r._write_research_log = lambda **kw: None
    return r


def test_the_researcher_reads_the_subjects_page(world):
    out = asyncio.run(_researcher().research(QUESTION))
    distilled = [json.loads(r.content)["text"] for r in world.requests if r.url.path == "/v4/llm-distill"
                 and json.loads(r.content)["consumer"] != "web_search_subject"]
    assert out.startswith("[SAGE_RESEARCH_FINDINGS]") and "under King Charles IV" in distilled[0]


def test_the_dispatcher_does_not_keep_COULD_NOT_LOOK_as_an_answer(world, tmp_path):
    from titan_hcl.logic.knowledge_dispatcher import dispatch
    world.subject, world.search = "NONE", {"results": [], "unresponsive_engines": ALL_DOWN}
    cache = KnowledgeCache(db_path=str(tmp_path / "c.db"), size_cap=10)
    for kw in ({"sage": _researcher()}, {"raw_results": True, "searxng_url": "http://sx:8080"}):
        for _ in range(2):
            before = len(world.searches())
            out = asyncio.run(dispatch(topic="how do people learn to trust each other", cache=cache, **kw))
            assert not out.success and not out.cache_hit
            assert len(world.searches()) > before, f"{list(kw)[0]}: the second ask was answered from the cache: {out.attempts}"


def test_no_kind_of_could_not_look_has_a_cache_lifetime():
    assert {k: TTL_FAILURE.get(k, 0) for k in wsc.CouldNotLook.KINDS} == {k: 0 for k in wsc.CouldNotLook.KINDS}


def test_the_chat_lane_tells_the_reason_and_marks_nothing_as_learned(world):
    from types import SimpleNamespace

    from titan_hcl.modules import agno_hooks
    world.subject, world.search = "NONE", {"results": [], "unresponsive_engines": ALL_DOWN}
    plugin = SimpleNamespace(sage_researcher=_researcher(), _full_config={"knowledge": {"agno_shared_cache_enabled": False}})
    findings, reason = asyncio.run(agno_hooks._research_or_reason(plugin, "how do people learn to trust each other"))
    assert findings == "" and "could not look" in reason and "bing" in reason
    assert not getattr(plugin, "_acquired_research_source", None)
    assert len(world.searches()) == 1, "a failed look must not be repeated in the same turn"


def test_the_agencys_web_search_tool_uses_the_same_client(world, tmp_path):
    from titan_hcl.logic.agency.helpers.web_search import WebSearchHelper
    helper = WebSearchHelper(searxng_url="http://sx:8080", cache_db_path=str(tmp_path / "c.db"),
                             health_path=str(tmp_path / "h.json"), decision_log_path=str(tmp_path / "d.jsonl"))
    out = asyncio.run(helper.execute({"query": QUESTION}))
    assert out["success"] and "1357" in out["result"]


def test_every_caller_of_the_chat_research_handles_the_reason():
    src = {p: p.read_text(encoding="utf-8") for p in (ROOT / "titan_hcl").rglob("*.py")}
    direct = [str(p.relative_to(ROOT)) for p, s in src.items()
              if re.search(r"await _dispatch_knowledge_research\(", s) and p.name != "agno_hooks.py"]
    assert direct == [], f"these would lose 'could not look': {direct}"
    assert sum(len(re.findall(r"await _research_or_reason\(", s)) for s in src.values()) == 3


def test_nothing_else_in_the_product_asks_the_search_service():
    asks = re.compile(r"""["']q["']\s*:[^}]*["']format["']\s*:\s*["']json["']""", re.S)
    found = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "titan_hcl").rglob("*.py")
                   if asks.search(p.read_text(encoding="utf-8")))
    assert found == ["titan_hcl/logic/web_search_client.py"]
