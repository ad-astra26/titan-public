"""One door through which the world answers him: what somebody brings, and what he made himself, is seen or heard
and kept beside the wish it belongs to (step A2, part 1). Nothing in him moves by it.
"""
import asyncio
import base64
import io
import sqlite3
import threading
import time
from queue import Queue
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from tests.test_he_makes_music_again import _asked, _Bus, _does, _feels, _fire, home, refs  # noqa: F401
from tests.test_what_he_feels_is_written_down_every_minute import _lines, _until, _work, him  # noqa: F401
from titan_hcl import bus
from titan_hcl.api import maker
from titan_hcl.api.command_sender import CommandSender
from titan_hcl.modules import outer_interface_worker as oiw


def _picture() -> str:
    picture = io.BytesIO()
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(picture, "PNG")
    return base64.b64encode(picture.getvalue()).decode()


@pytest.fixture
def door(home, titan_data_dir):  # noqa: F811
    """The door of the API and what it sends to the others."""
    app, sent = FastAPI(), Queue()
    app.state.titan_state = SimpleNamespace(commands=CommandSender(sent))
    app.include_router(maker.router)
    app.dependency_overrides = {d.dependency: (lambda: None) for d in maker.router.dependencies}
    return TestClient(app), sent


def _observed(refs, *messages) -> list:
    """What the outer interface makes of it. Whatever else it sent would be a way into him."""
    sent = _Bus()
    for m in messages:
        oiw._dispatch_msg(m, m["type"], refs, sent, "outer_interface_worker")
    assert {(m["type"], m["dst"]) for m in sent} <= {(bus.ANSWER_OBSERVED, "emot_cgn")}
    return list(sent)


def _answers(titan_data_dir) -> list[dict]:
    with sqlite3.connect(f"file:{titan_data_dir / 'felt_record.db'}?mode=ro", uri=True) as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("SELECT * FROM answers ORDER BY at")]


def _keep(titan_data_dir, messages, done) -> list[dict]:
    ears = Queue()

    def during():
        _until(lambda: _lines(titan_data_dir), "a first line")
        for m in messages:
            ears.put(m)
        _until(lambda: done(_answers(titan_data_dir)), "the answer in the record")
    _work(titan_data_dir, during, ears)
    return _answers(titan_data_dir)


def test_a_picture_brought_by_a_visitor_stands_beside_the_wish_it_answers(door, home, refs, him, titan_data_dir):  # noqa: F811
    client, sent = door
    longed = time.time() - 600
    came = bus.make_msg(bus.ACTION_RESULT, "expression_worker", "emot_cgn", {
        "wish": longed, "drive": "LONGING", "urge": 0.7, "because": longed + 60, "success": True, "helper": "@sable_paints", "ts": time.time() - 5})
    said = client.post("/maker/world-answered", json={"who": "@sable_paints", "ending": "png", "file": _picture(), "drive": "LONGING"}).json()
    assert said["status"] == "ok", said
    brought = sent.get_nowait()
    assert (brought["type"], brought["dst"]) == (bus.WORLD_ANSWERED, "outer_interface_worker")

    line, = _keep(titan_data_dir, [came, *_observed(refs, brought)], lambda a: a and a[0]["wish"])
    assert (line["who"], line["kind"], line["drive"], line["wish"]) == ("@sable_paints", "picture", "LONGING", longed)
    seen = np.frombuffer(line["measured"], "<f4")
    assert len(seen) == 43 and seen.std() > 0.05
    kept = titan_data_dir / line["file"]
    assert kept.read_bytes() == base64.b64decode(_picture()), "the work itself is kept"
    assert not list(titan_data_dir.rglob("media_queue/*")), "it must not come to him by the way of his own works"


def test_what_he_made_himself_goes_through_the_same_door(home, refs, him, titan_data_dir):  # noqa: F811
    _feels(home, 0.2, 0.3, 0.4)
    wish = _fire("MUSIC")
    ended = [m for ask in _asked(refs, wish) for m in _does(home, ask) if m["type"] == bus.ACTION_RESULT]
    line, = _keep(titan_data_dir, _observed(refs, *ended), lambda a: a)
    assert (line["who"], line["kind"], line["drive"], line["wish"]) == ("himself", "sound", "MUSIC", wish["payload"]["ts"])
    assert len(np.frombuffer(line["measured"], "<f4")) == 28, "one phrase, as his whole ear hears it"


def test_a_work_from_his_search_for_balance_stands_beside_what_was_out_of_balance(home, refs, him, titan_data_dir):  # noqa: F811
    """The main program tells of the act, the outer interface looks at the work, the record keeps both: under one
    name and one moment.
    """
    from titan_hcl.core.plugin import TitanHCL
    told, picture = _Bus(), titan_data_dir / "a.png"
    picture.write_bytes(base64.b64decode(_picture()))

    async def he_paints(intent):
        return {"helper": "art_generate", "success": True, "impulse_id": intent["impulse_id"], "posture": intent["posture"], "ts": time.time(), "work": str(picture)}
    he = SimpleNamespace(bus=told, _agency=SimpleNamespace(handle_intent=he_paints), _agency_assessment=None, _interface_advisor_reader=None, _expression_translator=None,
                         _feedback_router=None, _inner_memory=SimpleNamespace(record_action_chain=lambda **_: None, record_event=lambda *_, **__: None),
                         _write_down_work=lambda work: str(picture), _proxies={})
    impulse = bus.make_msg(bus.IMPULSE, "ns", "all", {"impulse_id": 7, "posture": "create", "urgency": 0.2, "source_layer": "mind", "source_dims": [["mind", 2]]})
    asyncio.run(TitanHCL._handle_impulse(he, impulse))
    ended = [m for m in told if m["type"] == bus.ACTION_RESULT]
    line, = _keep(titan_data_dir, [*ended, *_observed(refs, *ended)], lambda a: a)
    with sqlite3.connect(f"file:{titan_data_dir / 'felt_record.db'}?mode=ro", uri=True) as c:
        wish, = c.execute("SELECT asked_by, at FROM wishes")
    assert (line["drive"], line["wish"]) == wish == ("mind out of balance", impulse["ts"])


def test_a_photo_on_telegram_comes_through_the_same_door(door, home, monkeypatch, titan_data_dir):  # noqa: F811
    client, sent = door
    from titan_hcl import channels
    from titan_hcl.channels import telegram
    line = httpx.AsyncClient(transport=httpx.ASGITransport(client.app))
    monkeypatch.setattr(channels.httpx, "AsyncClient", lambda timeout: line)
    monkeypatch.setattr(telegram, "__file__", str(titan_data_dir.parent / "a/b/telegram.py"))     # it finds his folder from its own place
    photo, said = base64.b64decode(_picture()), []

    async def found(*_):
        async def content():
            return bytearray(photo)
        return SimpleNamespace(download_as_bytearray=content)

    async def answer(text):
        said.append(text)
    update = SimpleNamespace(effective_chat=SimpleNamespace(id=5), effective_user=SimpleNamespace(id=7), message=SimpleNamespace(
        photo=[SimpleNamespace(file_id="f", file_unique_id="u", width=64, height=64)], reply_text=answer, caption=None))
    bot = SimpleNamespace(titan_url="http://titan")
    asyncio.run(next(c for c in vars(telegram).values() if hasattr(c, "handle_photo")).handle_photo(bot, update, SimpleNamespace(bot=SimpleNamespace(get_file=found))))
    came = sent.get_nowait()
    assert (came["type"], came["payload"]["who"]) == (bus.WORLD_ANSWERED, "tg_7") and len(said) == 1
    assert (titan_data_dir / came["payload"]["file"]).read_bytes() == photo


@pytest.mark.parametrize("wrong", [{"who": ""}, {"ending": "py"}, {"ending": "../x.png"}, {"file": "no picture"}, {"file": ""}, {"file": "A" * 28_000_004}])
def test_the_door_takes_only_works_with_a_name(door, wrong, titan_data_dir):
    client, sent = door
    said = client.post("/maker/world-answered", json={"who": "@rio_rhythms", "ending": "png", "file": _picture(), **wrong}).json()
    assert said["status"] == "error" and sent.empty() and not list(titan_data_dir.rglob("*.png"))


def test_a_file_that_is_no_picture_is_kept_and_said_to_be_unreadable(door, home, refs):  # noqa: F811
    client, sent = door
    client.post("/maker/world-answered", json={"who": "@rio_rhythms", "ending": "png", "file": base64.b64encode(b"words").decode()})
    seen, = _observed(refs, sent.get_nowait())
    assert seen["payload"]["measured"] is None and seen["payload"]["file"]


def test_the_running_worker_looks_at_what_was_brought(door, home, monkeypatch):  # noqa: F811
    """"""
    client, sent = door
    client.post("/maker/world-answered", json={"who": "@sable_paints", "ending": "png", "file": _picture()})
    from titan_hcl.module_catalog import build_catalog
    from titan_hcl.orchestrator import Orchestrator
    all_ = bus.DivineBus()
    monkeypatch.setattr("titan_hcl.core.worker_bus_bootstrap.setup_worker_bus", lambda name, ears, mouth, topics=None, **_: (ears, mouth, None))
    modules = Orchestrator(all_, config={}, subscribe_guardian=False)
    build_catalog(all_, modules, titan_id="T_CATALOG_TEST")
    spec, ears, said = modules._modules["outer_interface_worker"].spec, Queue(), Queue()
    worker = threading.Thread(target=spec.entry_fn, args=(ears, said, spec.name, spec.config), daemon=True)
    worker.start()
    ears.put(sent.get_nowait())
    try:
        seen = None
        while seen is None:
            told = said.get(timeout=20)
            seen = told["payload"] if told["type"] == bus.ANSWER_OBSERVED else None
    finally:
        ears.put({"type": bus.MODULE_SHUTDOWN, "src": "test", "dst": spec.name, "payload": {}})
        worker.join(20)
    assert not worker.is_alive() and seen["who"] == "@sable_paints" and len(seen["measured"]) == 43


def test_the_outer_interface_is_told_what_came():
    """The broker brings a worker only what its entry in the catalogue names; the worker takes the same list."""
    import inspect

    from titan_hcl import module_catalog
    entry = inspect.getsource(module_catalog).split('name="outer_interface_worker"', 1)[1].split("ModuleSpec(", 1)[0]
    for told in ("ACTION_RESULT", "WORLD_ANSWERED"):
        assert f"_bus_constants.{told}" in entry and told in oiw._OUTER_INTERFACE_WORKER_SUBSCRIBE_TOPICS
