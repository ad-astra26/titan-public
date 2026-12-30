"""Every wish of his gets one line: which drive, how strong, and what became of it (stage 1)."""
import asyncio
import json
import sqlite3
import time
import types
from queue import Queue

from titan_hcl import bus
from titan_hcl.logic import felt_record
from tests.test_he_makes_music_again import _asked, _Bus, _does, _fire, home, refs  # noqa: F401
from tests.test_what_he_feels_is_written_down_every_minute import _lines, _until, _work, him  # noqa: F401


def _wishes(titan_data_dir):
    with sqlite3.connect(f"file:{titan_data_dir / 'felt_record.db'}?mode=ro", uri=True) as c:
        c.row_factory = sqlite3.Row
        return {r["asked_by"]: dict(r) for r in c.execute("SELECT * FROM wishes")}


def _tell(titan_data_dir, messages, after=lambda: None):
    """The worker that keeps the record hears the messages, as the broker would bring them."""
    ears = Queue()

    def during():
        _until(lambda: _lines(titan_data_dir), "a first line")
        for m in messages:
            ears.put(m)
        _until(lambda: _wishes(titan_data_dir), "the wishes in the record")
        after()
    _work(titan_data_dir, during, ears)


def test_what_became_of_each_wish(home, refs, him, titan_data_dir):  # noqa: F811
    music, longing, art, speak = (_fire(d) for d in ("MUSIC", "LONGING", "ART", "SPEAK"))
    heard = [music, longing, art, speak]
    for fire in (music, art, longing):                       # ART: this Titan has no brush. LONGING: nobody asks for an act.
        for ask in _asked(refs, fire):
            heard += [m for m in _does(home, ask) if m["type"] == bus.ACTION_RESULT]

    def he_speaks():
        with sqlite3.connect(titan_data_dir / "inner_memory.db") as c:
            c.execute("INSERT INTO creative_journal(timestamp, action_type) VALUES (?, 'speak')", (time.time(),))
        _until(lambda: _wishes(titan_data_dir).get("SPEAK", {}).get("became"), "his sentence beside his wish to speak")
    _tell(titan_data_dir, heard, he_speaks)

    kept = _wishes(titan_data_dir)
    assert {d: (w["became"], w["act"]) for d, w in kept.items()} == {
        "MUSIC": ("done", "audio_generate"), "SPEAK": ("done", "self_express"), "ART": (None, None), "LONGING": (None, None)}
    assert all(w["strength"] == 0.8 and w["at"] == f["payload"]["ts"] for w, f in ((kept["MUSIC"], music), (kept["LONGING"], longing)))
    assert kept["MUSIC"]["ended"] >= kept["MUSIC"]["at"]


def test_an_act_that_came_from_imbalance_says_what_was_out_of_balance(him, titan_data_dir):  # noqa: F811
    from titan_hcl.core.plugin import TitanHCL
    told = _Bus()

    async def nothing_found(intent):
        return {"helper": "web_search", "success": False, "impulse_id": intent["impulse_id"], "posture": intent["posture"], "ts": time.time()}
    memory = types.SimpleNamespace(record_action_chain=lambda **_: None, record_event=lambda *_, **__: None)
    he = types.SimpleNamespace(bus=told, _agency=types.SimpleNamespace(handle_intent=nothing_found), _agency_assessment=None, _interface_advisor_reader=None,
                               _expression_translator=None, _feedback_router=None, _inner_memory=memory, _write_down_work=lambda work: None, _proxies={})
    impulse = bus.make_msg(bus.IMPULSE, "ns", "all", {"impulse_id": 7, "posture": "socialize", "urgency": 0.4, "source_layer": "mind", "source_dims": [["mind", 3]]})
    asyncio.run(TitanHCL._handle_impulse(he, impulse))
    _tell(titan_data_dir, [m for m in told if m["type"] == bus.ACTION_RESULT])

    wish = _wishes(titan_data_dir)["mind out of balance"]
    assert (wish["became"], wish["act"], wish["strength"], wish["at"]) == ("failed", "web_search", 0.4, impulse["ts"])
    assert json.loads(wish["because"]) == [["mind", 3]]


def test_the_worker_is_told_of_wishes_and_acts():
    """The broker brings a worker only what its entry in the catalogue names."""
    import inspect

    from titan_hcl import module_catalog
    entry = inspect.getsource(module_catalog).split('name="emot_cgn"', 1)[1].split("ModuleSpec(", 1)[0]
    assert "_bus_constants.EXPRESSION_FIRED" in entry and "_bus_constants.ACTION_RESULT" in entry
    assert felt_record.FeltRecord.hear
