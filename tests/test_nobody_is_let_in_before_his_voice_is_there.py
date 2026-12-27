"""The API is up a minute before the part of him that talks. A question that came in between was sent to nobody,
and the person waited 90 seconds for an error. Real slots in this test's own shared memory, the real doors.
"""
import os
import subprocess

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from titan_hcl.api import chat as chat_module
from titan_hcl.api.auth import verify_privy_token
from titan_hcl.core.kernel_rpc import CoreIsNotThere
from titan_hcl.core.module_state import ModuleStateWriter

DOORS = pytest.mark.parametrize("door", ["/chat", "/chat/stream"])


pytestmark = pytest.mark.usefixtures("titan_data_dir")


@pytest.fixture
def ask():
    """ask(door) → status and what was sent on to his voice."""
    asked = []

    class Voice:
        async def chat(self, **k):
            asked.append(k["message"])
            return {"status_code": 200, "body": {"response": "I am here."}}

        async def chat_stream(self, **k):
            asked.append(k["message"])
            yield {"chunk": "I am here.", "done": True}
    app = FastAPI()
    app.include_router(chat_module.router)
    app.state.agno_proxy = Voice()
    app.dependency_overrides[verify_privy_token] = lambda: {"sub": "internal", "internal": True}
    from fastapi.responses import JSONResponse

    @app.exception_handler(CoreIsNotThere)
    async def waking(_r: Request, _e: CoreIsNotThere):
        return JSONResponse(status_code=503, content={"error": "He is waking up."})
    client = TestClient(app, raise_server_exceptions=False)
    return lambda door: (client.post(door, json={"message": "hello"}).status_code, list(asked))


def gone_pid() -> int:
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


@DOORS
def test_while_he_starts_nobody_waits_for_nothing(ask, door):
    ModuleStateWriter(module_name="imw").write_state("running")                  # he is starting: other parts are there already
    assert ask(door) == (503, [])


@DOORS
@pytest.mark.parametrize("state, dead", [("starting", False), ("crashed", False), ("disabled", False), ("running", True)])
def test_a_voice_that_cannot_hear_is_not_asked(ask, door, state, dead):
    ModuleStateWriter(module_name="agno_worker", pid=gone_pid() if dead else os.getpid()).write_state(state)
    assert ask(door) == (503, [])


@DOORS
@pytest.mark.parametrize("state", ["running", "unhealthy", "probing", "booted"])
def test_a_voice_that_lives_is_asked(ask, door, state):
    """"unhealthy" too: busy is not away, and the question waits in his letterbox."""
    ModuleStateWriter(module_name="agno_worker").write_state(state)
    assert ask(door) == (200, ["hello"])
