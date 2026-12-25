"""What a conversation signals reaches Titan: the concepts he used, that he used them together, and that he feels
relieved.
"""
from __future__ import annotations

import ast
import asyncio
import queue
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from titan_hcl import bus

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.usefixtures("titan_data_dir")


class Bus:
    """`request_async` of the API's bus client; a name nobody has registered never answers."""

    def __init__(self, workers):
        self.workers, self.takes, self.asked = workers, 0.0, []

    async def request_async(self, src, dst, payload, timeout=60.0):
        self.asked.append((dst, payload.get("action"), timeout))
        await asyncio.sleep(self.takes)
        if dst not in self.workers:
            return None
        sent = queue.Queue()
        self.workers[dst]({"type": bus.QUERY, "src": src, "dst": dst, "rid": "r1", "payload": payload}, sent)
        reply = sent.get_nowait()
        assert (reply["type"], reply["dst"], reply["rid"]) == (bus.RESPONSE, src, "r1")
        return reply


@pytest.fixture
def titan(tmp_path):
    from titan_hcl.api import create_app
    from titan_hcl.api.events import EventBus
    from titan_hcl.logic.msl import MultisensorySynthesisLayer
    from titan_hcl.logic.social_pressure import SocialPressureMeter
    from titan_hcl.modules import cognitive_worker, social_worker

    msl = MultisensorySynthesisLayer({"save_dir": str(tmp_path / "msl")})
    msl._tick_count = 500
    meter = SocialPressureMeter({"x_post_threshold": 50.0})
    meter.urge_accumulator = 40.0
    refs = {"msl": msl}
    line = Bus({
        "cognitive_worker": lambda msg, out: cognitive_worker._answer_query(refs, msg, out, "cognitive_worker"),
        "social_worker": lambda msg, out: social_worker._answer_query(meter, msg, out, "social_worker"),
    })
    core = SimpleNamespace(guardian=object())
    app = create_app(SimpleNamespace(v3_core=core), EventBus(), chat_bridge_bus=line,
                     config={"cors_origins": [], "data_dir": str(tmp_path), "request_timeout_s": 0.3})
    return SimpleNamespace(web=TestClient(app, client=("127.0.0.1", 40000)), msl=msl, meter=meter, bus=line, refs=refs)


def _post(titan, path, body):
    answer = titan.web.post(path, json=body)
    return answer.status_code, answer.json()


def test_a_good_conversation_relieves_the_urge_that_makes_him_post(titan):
    code, body = _post(titan, "/v6/social/relief", {"relief": 6.5})
    assert code == 200, body
    assert titan.meter.urge_accumulator == pytest.approx(33.5)
    assert body["data"]["result"]["urge_after"] == pytest.approx(33.5)


@pytest.mark.parametrize("concept", ["YES", "NO", "YOU", "WE", "THEY"])
def test_a_concept_he_used_grows(titan, concept):
    tracker = titan.msl.concept_grounder._trackers[concept]
    before = tracker._convergence_count
    code, body = _post(titan, "/v6/social/signal-concept", {"concept": concept, "quality": 0.6})
    assert code == 200, body
    assert tracker._convergence_count == before + 1
    event = body["data"]["event"]["event"]
    assert (event["concept"], event["epoch"]) == (concept, 500)


def test_his_I_grows(titan):
    before = titan.msl.confidence._convergence_count
    code, body = _post(titan, "/v6/social/signal-concept", {"concept": "I", "quality": 0.6})
    assert code == 200, body
    assert titan.msl.confidence._convergence_count == before + 1


def test_concepts_used_together_are_tied_together(titan):
    code, body = _post(titan, "/v6/social/signal-co-occurrence", {"concepts": ["YOU", "WE"]})
    assert code == 200, body
    matrix = titan.msl.concept_grounder._interaction_matrix  # I, YOU, YES, NO, WE, THEY
    assert matrix[1, 4] > 0 and matrix[4, 1] > 0
    assert matrix[2, 3] == 0


def test_his_attention_can_be_set_back_to_even(titan):
    homeo = titan.msl.policy.homeostatic
    homeo.setpoints[:] = [0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    code, body = _post(titan, "/v6/admin/msl/reset-homeostasis", {"reason": "test"})
    assert code == 200, body
    assert list(homeo.setpoints) == pytest.approx([1 / 7] * 7)


def test_a_busy_worker_is_waited_for(titan):
    """Every other route is cut off after `request_timeout_s`; these ask a worker, which may be busy."""
    titan.bus.takes = 0.6
    for path, body in (("/v6/social/relief", {"relief": 1.0}),
                       ("/v6/social/signal-concept", {"concept": "YES", "quality": 0.5}),
                       ("/v6/social/signal-co-occurrence", {"concepts": ["YES", "WE"]})):
        assert _post(titan, path, body)[0] == 200, path


def test_a_worker_that_cannot_do_it_is_no_success(titan):
    """Without this a lost signal looks exactly like one that arrived."""
    titan.refs["msl"] = None
    for path, body in (("/v6/social/signal-concept", {"concept": "YES", "quality": 0.5}),
                       ("/v6/social/signal-co-occurrence", {"concepts": ["YES", "WE"]})):
        code, answer = _post(titan, path, body)
        assert code >= 400 and answer["status"] == "error" and "not available" in answer["detail"], (path, answer)


@pytest.mark.parametrize("worker", ["cognitive_worker", "social_worker"])
def test_an_unknown_request_is_answered_and_not_swallowed(titan, worker):
    out = queue.Queue()
    titan.bus.workers[worker]({"type": bus.QUERY, "src": "api", "dst": worker, "rid": "r2",
                               "payload": {"action": "no_such_thing"}}, out)
    assert "no_such_thing" in out.get_nowait()["payload"]["error"]


def test_the_social_workers_own_loop_answers(titan):
    from titan_hcl.modules import social_worker
    inbox, out = queue.Queue(), queue.Queue()
    inbox.put({"type": bus.QUERY, "src": "api", "dst": "social_worker", "rid": "r3",
               "payload": {"action": "social_relief", "payload": {"relief": 4.0}}})
    inbox.put({"type": bus.MODULE_SHUTDOWN, "src": "guardian", "dst": "social_worker", "payload": {}})
    social_worker._main_loop(inbox, out, "social_worker", {"social_pressure_meter": titan.meter, "titan_id": "T-SIGNALS"}, {})
    answers = [m for m in (out.get_nowait() for _ in range(out.qsize())) if m["type"] == bus.RESPONSE]
    assert [(m["rid"], m["payload"]["urge_after"]) for m in answers] == [("r3", 36.0)]


def test_the_cognitive_workers_own_loop_answers():
    """Its loop starts only after the whole cognitive boot; the lab's persona case drives it for real."""
    tree = ast.parse((ROOT / "titan_hcl/modules/cognitive_worker.py").read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cognitive_worker_main")
    answered = [i for i in ast.walk(main) if isinstance(i, ast.If)
                and ast.unparse(i.test) == "msg_type == bus.QUERY" and "_answer_query(" in ast.unparse(i.body[0])]
    assert answered
