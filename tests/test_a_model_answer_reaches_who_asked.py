"""An answer of the language model reaches the one who asked, and nobody is worked for who has already gone."""
import asyncio
import queue
import threading
import time
from types import SimpleNamespace

import pytest

from titan_hcl import bus
from titan_hcl.modules import llm_worker
from titan_hcl.proxies.llm_proxy import LLMProxy


class Model:
    def __init__(self):
        self.asked = []

    async def distill(self, text, timeout=60.0, **_):
        self.asked.append((text, timeout))
        wait = float(text.split()[-1])
        await asyncio.sleep(min(wait, timeout))
        return "" if wait > timeout else f"answer to {text}"

    async def score(self, prompt, timeout=60.0, **_):
        self.asked.append((prompt, timeout))
        return 0.7


@pytest.fixture
def asked_of(monkeypatch):
    """The main program's proxy on a real bus, and the model worker on the other side of it, one call after the other
    as in life.
    """
    lines = bus.DivineBus()
    model, inbox, out = Model(), lines.subscribe("llm"), queue.Queue()
    proxy = LLMProxy(lines, SimpleNamespace(start=lambda *_: True))
    monkeypatch.setattr(proxy, "_ensure_started", lambda: None)
    over = threading.Event()

    def worker():
        loop = asyncio.new_event_loop()
        while not over.is_set():
            try:
                msg = inbox.get(timeout=0.1)
            except queue.Empty:
                continue
            {bus.LLM_DISTILL_REQUEST: llm_worker._handle_distill, bus.LLM_SCORE_REQUEST: llm_worker._handle_score}[msg["type"]](msg, model, out, "llm", loop)
            while not out.empty():
                lines.publish(out.get())
        loop.close()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    yield SimpleNamespace(proxy=proxy, model=model, bus=lines)
    over.set()
    thread.join(5)


def test_two_kinds_at_once_both_get_theirs(asked_of):
    async def go():
        return await asyncio.gather(*(asked_of.proxy.distill(f"question {i} 0.05", timeout=5) for i in range(4)),
                                    *(asked_of.proxy.score(f"rate {i}", timeout=5) for i in range(4)))
    for _ in range(3):
        assert asyncio.run(go()) == [f"answer to question {i} 0.05" for i in range(4)] + [0.7] * 4


def test_a_busy_thread_pool_loses_no_answer(asked_of):
    """The kernel's loop shares its few threads with everything else that waits."""
    async def go():
        from concurrent.futures import ThreadPoolExecutor
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
        blocked = [asyncio.get_running_loop().run_in_executor(None, time.sleep, 0.7) for _ in range(3)]
        start = time.monotonic()
        said = await asked_of.proxy.distill("question 0.05", timeout=6)
        took = time.monotonic() - start
        await asyncio.gather(*blocked)
        return said, took
    said, took = asyncio.run(go())
    assert said == "answer to question 0.05" and took < 1.0, (said, took)


def test_the_model_may_think_only_as_long_as_somebody_waits(asked_of):
    async def go():
        slow = asyncio.create_task(asked_of.proxy.distill("slow 4", timeout=1.5))
        await asyncio.sleep(0.1)
        late = asyncio.create_task(asked_of.proxy.distill("late 0", timeout=1.9))
        await asyncio.sleep(0.1)
        start = time.monotonic()
        said = await asked_of.proxy.distill("patient 0", timeout=5)
        return await slow, await late, said, time.monotonic() - start
    slow, late, said, took = asyncio.run(go())
    assert (slow, late, said) == ("", "", "answer to patient 0")
    assert took < 2.0, f"the next one waited {took:.1f} s behind an asker who had gone"
    assert [text for text, _ in asked_of.model.asked] == ["slow 4", "patient 0"], "the model was asked for somebody with no time left"
    assert asked_of.model.asked[0][1] <= 1.5


def test_a_score_too_has_only_the_time_that_is_left(asked_of):
    async def go():
        await asked_of.proxy.score("rate", timeout=4)
    asyncio.run(go())
    assert 3.0 < asked_of.model.asked[0][1] < 4.0


def test_an_answer_after_its_time_disturbs_nobody(asked_of):
    asked_of.bus.publish(bus.make_msg(bus.LLM_DISTILL_RESPONSE, "llm", "llm_proxy", {"result": "too late"}, rid="nobody"))
    assert asyncio.run(asked_of.proxy.distill("question 0", timeout=5)) == "answer to question 0"


def test_answers_in_the_wrong_order_still_reach_the_right_asker(monkeypatch):
    """"""
    lines = bus.DivineBus()
    inbox = lines.subscribe("llm")
    proxy = LLMProxy(lines, SimpleNamespace(start=lambda *_: True))
    monkeypatch.setattr(proxy, "_ensure_started", lambda: None)

    def answer_backwards():
        for msg in reversed([inbox.get(timeout=5) for _ in range(3)]):
            lines.publish(bus.make_msg(bus.LLM_DISTILL_RESPONSE, "llm", "llm_proxy", {"result": "for " + msg["payload"]["text"]}, rid=msg["rid"]))
    threading.Thread(target=answer_backwards, daemon=True).start()

    async def go():
        return await asyncio.gather(*(proxy.distill(who, timeout=5) for who in ("the post", "the teacher", "the dream")))
    assert asyncio.run(go()) == ["for the post", "for the teacher", "for the dream"]
