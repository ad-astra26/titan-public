"""While a language model takes its time, the API must go on answering."""
import asyncio
import secrets
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from titan_hcl.api import llm_proxy_endpoints as doors
from titan_hcl.api.auth import verify_maker_auth
from titan_hcl.core.kernel_rpc import KernelRPCClient, KernelRPCServer

THINKS_S = 2.0


class LLMProxy:
    def __init__(self):
        self.asked, self.at_once, self.most_at_once = [], 0, 0

    async def distill(self, text, timeout, **_):
        self.asked.append(text)
        self.may_take = timeout
        self.at_once += 1
        self.most_at_once = max(self.most_at_once, self.at_once)
        await asyncio.sleep(THINKS_S)
        self.at_once -= 1
        return "thought about " + text

    async def score(self, prompt, **_):
        await asyncio.sleep(THINKS_S)
        return "0.5"


@pytest.fixture
def titan(monkeypatch):
    """The real line between two programs: a main program with a slow model, and the API's app in front of it."""
    llm = LLMProxy()
    main = SimpleNamespace(_proxies={"llm": llm}, guardian=SimpleNamespace(get_status=lambda: {"state": "running"}))
    name = "TEST_" + secrets.token_hex(4)
    server = KernelRPCServer(plugin_ref=main, titan_id=name, exposed_methods=frozenset({"guardian.get_status", "_proxies.get"}))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    line = KernelRPCClient(name, connect_timeout_s=5)
    line.connect()
    app = FastAPI()
    app.include_router(doors.router)
    app.dependency_overrides[verify_maker_auth] = lambda: None
    app.state.titan_hcl = line.get_plugin_proxy()

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/asks-the-main-program")
    async def asks():
        return app.state.titan_hcl.guardian.get_status()
    yield SimpleNamespace(app=app, llm=llm, line=line)
    line.close()
    server.stop()


def _run(titan, *requests):
    """Each request at its second; for each its answer and how long after that second it came (a stopped loop
    counts).
    """
    async def go():
        began = time.monotonic()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(titan.app), base_url="http://titan", timeout=30) as web:
            async def one(wait, method, path, body):
                await asyncio.sleep(wait)
                answer = await web.request(method, path, json=body)
                return answer.json(), time.monotonic() - began - wait
            return await asyncio.gather(*(one(*r) for r in requests))
    return asyncio.run(go())


@pytest.mark.parametrize("door, body", [("/v4/llm-distill", {"text": "a"}), ("/v4/llm-score", {"prompt": "a"})])
def test_everything_else_answers_at_once(titan, door, body):
    thought, health, status = _run(titan, (0, "POST", door, body), (0.4, "GET", "/health", None), (0.4, "GET", "/asks-the-main-program", None))
    assert thought[0]["status"] == "ok" and thought[1] >= THINKS_S
    assert health[0] == {"ok": True} and health[1] < 0.5, f"/health waited {health[1]:.1f} s for the model"
    assert status[0] == {"state": "running"} and status[1] < 0.5, f"the main program was reached after {status[1]:.1f} s"


def test_the_main_program_still_gets_one_model_call_at_a_time(titan):
    """The model worker makes one after the other; more would only wait there, and nobody could tell them that their
    time is over.
    """
    answers = _run(titan, (0, "POST", "/v4/llm-distill", {"text": "a"}), (0.1, "POST", "/v4/llm-distill", {"text": "b"}))
    assert [a[0]["text"] for a in answers] == ["thought about a", "thought about b"]
    assert titan.llm.most_at_once == 1
    assert titan.llm.may_take < 30 - THINKS_S + 0.5, "the second one may still take the time it has already spent waiting"


def test_nobody_is_asked_for_a_caller_who_has_already_gone(titan):
    first, late = _run(titan, (0, "POST", "/v4/llm-distill", {"text": "a"}), (0.1, "POST", "/v4/llm-distill", {"text": "late", "timeout_s": 1}))
    assert first[0]["status"] == "ok" and late[0]["status"] == "timeout"
    assert titan.llm.asked == ["a"], "a question whose time had run out went to the model all the same"


def test_a_main_program_without_a_model_is_said_plainly(titan):
    titan.app.state.titan_hcl._client.close()
    assert _run(titan, (0, "POST", "/v4/llm-distill", {"text": "a"}))[0][0]["status"] == "error"
