"""The installer says "ready" when he can talk, not when his web page answers."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from scripts.setup_titan import console, systemd_runner as sr

NOW = time.time


def _module(name, state="running", beat=0.0, error=None):
    return {"name": name, "state": state, "last_heartbeat": NOW() - beat, "last_error": error}


@pytest.fixture
def him():
    """His API: `/health` is fine all the time, `/v6/readiness` says what the test put there."""
    says = SimpleNamespace(modules=[], asked=0, after=0)

    class Door(BaseHTTPRequestHandler):
        def do_GET(self):
            says.asked += 1
            ready = self.path == "/v6/readiness"
            body = json.dumps({"ok": True, "modules": says.modules if says.asked > says.after else []} if ready else {}).encode()
            self.send_response(200 if ready or self.path == "/health" else 404)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Door)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    says.port = server.server_port
    yield says
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(sr, "HEALTH_INTERVAL_S", 0.02)
    monkeypatch.setattr(console, "CONSOLE_WAIT_S", 2)


@pytest.mark.parametrize("modules, why", [
    ([], "has not started"),
    ([_module("memory")], "has not started"),
    ([_module("agno_worker", "starting")], "starting"),
    ([_module("agno_worker", "crashed", error="No module named 'greenlet'")], "greenlet"),
    ([_module("agno_worker", beat=300)], "no sign of life"),
])
def test_a_web_page_without_the_part_that_talks_is_not_enough(him, modules, why):
    him.modules = modules
    said = sr.wait_until_he_can_talk(him.port, deadline_s=0.1)
    assert said and why in said


def test_he_is_ready_when_that_part_runs(him):
    him.modules, him.after = [_module("agno_worker")], 4
    assert sr.wait_until_he_can_talk(him.port, deadline_s=5) == ""
    assert him.asked > 4, "it waited for it"


def test_nothing_there_at_all():
    assert "does not answer" in sr.wait_until_he_can_talk(1, deadline_s=0.1)


@pytest.mark.parametrize("said, severity", [("", "ok"), ("the part that talks has not started", "fail")])
def test_the_installation_ends_the_way_he_is(monkeypatch, said, severity):
    monkeypatch.setattr(sr, "wait_until_he_can_talk", lambda *a, **k: said)
    result = sr.first_start_result(7777)
    assert result.severity == severity and said in result.detail


def test_the_console_gets_a_moment_to_come_up(monkeypatch):
    answers = iter([False, False, True])
    monkeypatch.setattr(console, "_health_ok", lambda port: next(answers))
    assert console.wait_for_console(7799)


def test_without_his_core_every_door_says_so(titan_data_dir, monkeypatch):
    """Not 500 without a word: whoever asks learns that he is waking up, and when to ask again."""
    from titan_hcl.api import create_app
    from titan_hcl.core.kernel_rpc import KernelRPCClient
    nobody = KernelRPCClient("nobody_listens_here")
    nobody._was_connected = True        # as after a restart of his core: the line is gone, a new one is tried

    class Core:
        def __getattr__(self, name):
            return nobody.call(name, [], {})
    app = create_app(SimpleNamespace(), None, {"data_dir": str(titan_data_dir)})
    app.state.titan_hcl = Core()
    r = TestClient(app, client=("127.0.0.1", 40000), raise_server_exceptions=False).post("/chat", json={"message": "hello"}, headers={"X-Titan-Internal-Key": "k"})
    assert r.status_code == 503 and "waking" in r.json()["error"] and int(r.headers["Retry-After"]) > 0
