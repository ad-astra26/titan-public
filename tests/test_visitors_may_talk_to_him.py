""""""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from titan_hcl.api.doors import every_door
from titan_hcl.bus import CHAT_MODE_OWN_WORDS
from titan_hcl.api import auth, create_app, visitors

KEY = "a-key-only-this-test-knows"
OUTSIDE, HERE = ("192.0.2.7", 40000), ("127.0.0.1", 40000)
NOON = datetime(2026, 12, 26, 12, tzinfo=timezone.utc).timestamp()


class Agno:
    """Stands where his chat worker answers; keeps what it was asked."""
    def __init__(self):
        self.asked, self.fails, self.during, self.mode = [], False, None, "Shadow"

    async def chat(self, **turn):
        self.asked.append(turn)
        if self.during:
            await self.during()
        if self.fails:
            return {"status_code": 500, "body": {"error": "the model is away"}}
        return {"status_code": 200, "body": {"response": "hello", "session_id": turn["session_id"], "mode": self.mode, "mood": "calm"}}

    async def chat_stream(self, **turn):
        self.asked.append(turn)
        if self.fails:
            yield {"error": "the model is away"}
            return
        yield {"chunk": "hello"}
        yield {"done": True, "mode": self.mode}


@pytest.fixture
def his(titan_data_dir, monkeypatch):
    async def keys(*_):
        return {}
    monkeypatch.setattr(auth, "_get_privy_jwks", keys)
    monkeypatch.setattr(auth, "_decode_privy_token", lambda token, jwks, app_id: {"sub": f"did:privy:{token}", "sid": "s", "iss": "privy.io"})
    clock = SimpleNamespace(now=NOON)
    monkeypatch.setattr(visitors, "_now", lambda: clock.now)
    plugin = SimpleNamespace(_full_config={"api": {"internal_key": KEY}, "frontend": {"privy_app_id": "app"}}, bus=None, guardian=None, soul=None, params={})

    def start():
        app = create_app(plugin, None, {"data_dir": str(titan_data_dir)})
        app.state.titan_hcl = plugin
        app.state.titan_state = SimpleNamespace(soul=SimpleNamespace(maker_pubkey="x"))
        monkeypatch.setattr("titan_hcl.api.chat._get_agno_proxy", lambda request: agno)
        return app
    agno = Agno()
    world = SimpleNamespace(agno=agno, clock=clock, start=start, app=start(), data=titan_data_dir)

    def say(who, text="hi", path="/chat", caller=OUTSIDE, session="web_1", **headers):
        if who:
            headers["Authorization"] = f"Bearer {who}"
        return TestClient(world.app, client=caller).post(path, json={"message": text, "session_id": session}, headers=headers)
    world.say = say
    world.left = lambda who=None: TestClient(world.app, client=OUTSIDE).get("/chat/limit", headers={"Authorization": f"Bearer {who}"} if who else {}).json()
    return world


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_a_visitor_has_so_many_messages_a_day_and_is_told(his, path):
    for used in range(visitors.PER_DAY):
        assert his.left("ann")["left"] == visitors.PER_DAY - used
        assert his.say("ann", path=path).status_code == 200
    refused = his.say("ann", path=path)
    assert refused.status_code == 429 and str(visitors.PER_DAY) in refused.json()["error"] and "00:00 UTC" in refused.json()["error"]
    assert len(his.agno.asked) == visitors.PER_DAY
    assert his.say("bob", path=path).status_code == 200, "one visitor's limit is not another's"


def test_everybody_together_has_a_limit_too(his, monkeypatch):
    monkeypatch.setattr(visitors, "ALL_PER_DAY", 3)
    assert [his.say(w).status_code for w in ("a", "b", "c", "d")] == [200, 200, 200, 429]
    assert his.left("e")["left"] == 0


def test_the_next_day_starts_anew(his):
    for _ in range(visitors.PER_DAY):
        his.say("ann")
    his.clock.now = NOON + 11 * 3600
    assert his.say("ann").status_code == 429
    his.clock.now = NOON + 12 * 3600 + 1
    assert his.say("ann").status_code == 200


def test_a_reload_of_the_api_does_not_give_the_day_back(his):
    his.say("ann")
    his.app = his.start()
    assert his.left("ann")["left"] == visitors.PER_DAY - 1


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_a_message_he_could_not_answer_does_not_count(his, path):
    his.agno.fails = True
    his.say("ann", path=path)
    assert his.left("ann")["left"] == visitors.PER_DAY


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_what_he_says_without_his_language_model_does_not_count(his, path):
    his.agno.mode = CHAT_MODE_OWN_WORDS
    assert "hello" in his.say("ann", path=path).text
    assert his.left("ann")["left"] == visitors.PER_DAY


def test_one_message_at_a_time(his):
    second = []

    async def meanwhile():
        his.agno.during = None
        import asyncio
        second.append(await asyncio.to_thread(his.say, "ann"))
    his.agno.during = meanwhile
    assert his.say("ann").status_code == 200
    assert second[0].status_code == 429 and "still" in second[0].json()["error"]
    assert his.say("ann").status_code == 200


def test_a_very_long_message_is_refused_and_does_not_count(his):
    assert his.say("ann", "x" * (visitors.LONGEST + 1)).status_code == 413
    assert his.left("ann")["left"] == visitors.PER_DAY and not his.agno.asked


def test_no_login_no_talk(his):
    assert his.say(None).status_code == 401 and not his.agno.asked


def test_the_limits_are_shown_before_anybody_logs_in(his):
    assert his.left() == {"per_day": visitors.PER_DAY, "left": None, "resets_at": "00:00 UTC", "no_limit": False}


def test_nobody_reaches_anothers_conversation_by_its_number(his):
    for who in ("ann", "bob"):
        his.say(who, session="web_same")
    his.say("ann", session="web_same", path="/chat/stream")
    ann, bob, ann_again = (t["session_id"] for t in his.agno.asked)
    assert ann != bob and ann == ann_again and "web_same" not in (ann, bob)


def test_the_page_gets_its_own_number_back(his):
    assert his.say("ann", session="web_same").json()["session_id"] == "web_same"


def test_on_his_own_machine_nothing_changes(his):
    for _ in range(visitors.PER_DAY + 5):
        assert his.say(None, caller=HERE, session="persona-1", **{"X-Titan-Internal-Key": KEY, "X-Titan-User-Id": "@persona"}).status_code == 200
    assert {t["session_id"] for t in his.agno.asked} == {"persona-1"}


def test_the_recognized_maker_has_no_limit(his, monkeypatch):
    from titan_hcl.logic.maker_engine import MakerPresence
    real = __import__("titan_hcl.api.chat", fromlist=["x"])._resolve_chat_presence
    monkeypatch.setattr("titan_hcl.api.chat._resolve_chat_presence", lambda r, c, u, ch: MakerPresence(**{**real(r, c, u, ch).__dict__, "is_maker": u == "did:privy:maker"}))
    for _ in range(visitors.PER_DAY + 2):
        assert his.say("maker").status_code == 200
    assert his.left("maker")["no_limit"] is True and his.left("ann")["no_limit"] is False


def test_the_count_names_nobody(his):
    his.say("ann")
    text = "".join(p.read_text() for p in his.data.glob("chat_visitors*"))
    assert json.loads(text)["all"] == 1 and "ann" not in text and "privy" not in text


@pytest.mark.parametrize("path", ["/v6/synthesis/buffers/list_chats", "/v6/synthesis/buffers/read", "/v6/synthesis/buffers/snapshot", "/v6/synthesis/buffers/recent_writes"])
def test_what_people_said_to_him_is_not_read_from_outside(his, path):
    assert TestClient(his.app, client=OUTSIDE).get(path).status_code == 401
    assert TestClient(his.app, client=HERE).get(path).status_code == 200


def test_the_public_feed_says_that_he_talked_not_what():
    import inspect
    from titan_hcl.modules import agno_hooks
    source = inspect.getsource(agno_hooks)
    said = source[source.index('emit("chat_message"'):][:300]
    assert "user_prompt" not in said and "response" not in said


PAGE = Path(__file__).resolve().parents[1] / "titan-observatory"
website = pytest.mark.skipif(not PAGE.exists(), reason="the public repository has no website")


@website
@pytest.mark.skipif(shutil.which("node") is None, reason="the site's own rules need node")
def test_every_address_of_the_chat_page_leads_to_a_door_he_has(his):
    """August to December 2026 the page asked for /api/chat and was passed on to an address he never had."""
    run = subprocess.run(["node", "--input-type=module", "-e", "const c=(await import(process.argv[1])).default; console.log(JSON.stringify(await c.rewrites()))",
                          str(PAGE / "next.config.mjs")], env={**os.environ, "TITAN_T1_INTERNAL_URL": "http://t1"}, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    rules = json.loads(run.stdout)

    def passed_on(address):
        for rule in rules:
            m = re.fullmatch(re.escape(rule["source"]).replace(re.escape(":path*"), "(.*)"), address)
            if m:
                return rule["destination"].replace(":path*", m[1] if m.groups() else "")
    chat, panel = (PAGE / "lib/chat.ts").read_text(), (PAGE / "components/chat/MakerPanel.tsx").read_text()
    asked = set(re.findall(r"chatPath\(\s*titanId,\s*'([^']+)'", chat + panel))
    assert asked == {"/chat", "/chat/stream", "/chat/limit", "/chat/maker/presence-nonce", "/chat/maker/verify-presence", "/v6/synthesis/turn_feedback"}
    doors = {r.path for r in every_door(his.app)}
    for address in asked:
        assert passed_on("/api" + address) == "http://t1" + address and address in doors, address
    assert not re.search(r"['\"`]/chat/", panel.replace("chatPath(titanId, '/chat/", "")), "the panel goes the same way"


@website
def test_the_site_waits_as_long_as_he_thinks_and_lets_the_stream_through(his):
    assert int(re.search(r"proxyTimeout: ([\d_]+)", (PAGE / "next.config.mjs").read_text())[1]) >= 180_000
    assert "no-transform" in his.say("ann", path="/chat/stream").headers["cache-control"]


@website
def test_the_page_has_no_numbers_of_its_own():
    window = (PAGE / "components/chat/ChatWindow.tsx").read_text()
    assert window.count('data-testid="chat-limit"') == 2 and "limit.per_day" in window and "limit.left" in window
    assert not re.search(r"\d+ (of \d+ )?messages", window)
