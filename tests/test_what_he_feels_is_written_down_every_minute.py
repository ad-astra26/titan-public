"""Once a minute one line says how each part of him stood, what came in from his senses and what he did."""
from __future__ import annotations

import importlib
import json
import sqlite3
import threading
import time
from queue import Queue

import msgpack
import numpy as np
import pytest

from titan_hcl.core import state_registry as reg
from titan_hcl.logic import felt_record

MINUTE = 1.0


def _slot(spec, value):
    w = reg.StateRegistryWriter(spec, reg.ensure_shm_root())
    w.write_variable(msgpack.packb(value, use_bin_type=True)) if spec.variable_size else w.write(np.asarray(value, spec.dtype).reshape(spec.shape))
    return w


def _sense(part):
    """The slot as its writer opens it: every part's has its own size."""
    at = importlib.import_module(f"titan_hcl.logic.{part}_sensor_refresh")
    return reg.RegistrySpec(name=at.SLOT_NAME, dtype=np.dtype("uint8"), shape=(at.MAX_PAYLOAD_BYTES,), schema_version=at.SCHEMA_VERSION, variable_size=True)


@pytest.fixture
def him(titan_data_dir, monkeypatch):
    """His slots and databases, as the product leaves them; yields a function that writes one act at a moment."""
    monkeypatch.setattr(felt_record, "MINUTE_S", MINUTE)
    monkeypatch.setattr(felt_record, "LOOK_S", 0.05)
    monkeypatch.setattr(felt_record, "SENSES_S", 0.1)
    monkeypatch.setattr(felt_record, "LATE_S", 0.6)
    keep = [_slot(getattr(reg, n), np.full(d, v)) for n, d, v in (("INNER_BODY_5D", 5, .9), ("INNER_MIND_15D", 15, .4), ("INNER_SPIRIT_45D", 45, .6),
                                                                  ("OUTER_BODY_5D", 5, .1), ("OUTER_MIND_15D", 15, .5), ("OUTER_SPIRIT_45D", 45, .3))]
    keep.append(_slot(reg.NEUROMOD_STATE, np.full(reg.NEUROMOD_STATE.shape, .55)))
    keep.append(_slot(reg.NNS_HORMONAL_STATE, np.full(reg.NNS_HORMONAL_STATE.shape, 1.5)))
    keep += [_slot(_sense(part), {"signal": 0.75}) for part in felt_record.PARTS if part != "outer_body"]
    keep.append(_slot(_sense("outer_body"), {
        "network_monitor_stats": {"ping_variance": 0.25}, "sol_balance": 0.006, "agency_stats": {"posture_history_digest": [{"success": 1}], "last_action_ts": 1.7e9},
        "helper_statuses": {"web_search": "available"}}))
    (titan_data_dir / "neuromodulator").mkdir()
    (titan_data_dir / "neuromodulator" / "neuromodulator_state.json").write_text(json.dumps(
        {n: {"level": .55, "setpoint": .5 + i / 100, "sensitivity": 1.0} for i, n in enumerate(felt_record.MESSENGERS)}))
    inner, episodic, conscious = (sqlite3.connect(titan_data_dir / f"{n}.db", check_same_thread=False) for n in ("inner_memory", "episodic_memory", "consciousness"))
    inner.executescript("""CREATE TABLE creative_works(id INTEGER PRIMARY KEY, timestamp REAL, work_type TEXT, assessment_score REAL);
        CREATE TABLE creative_journal(id INTEGER PRIMARY KEY, timestamp REAL, action_type TEXT);
        CREATE TABLE teacher_sessions(id INTEGER PRIMARY KEY, timestamp REAL, mode TEXT);
        CREATE TABLE action_chains(id INTEGER PRIMARY KEY, timestamp REAL, helper TEXT);
        CREATE TABLE knowledge_concepts(id INTEGER PRIMARY KEY, created_at REAL, topic TEXT);
        CREATE TABLE self_insights(id INTEGER PRIMARY KEY, timestamp REAL, sub_mode TEXT);
        CREATE TABLE coding_exercises(id INTEGER PRIMARY KEY, timestamp REAL, concept TEXT);""")
    episodic.execute("CREATE TABLE episodic_memory(id INTEGER PRIMARY KEY, created_at REAL, event_type TEXT, description TEXT, person_id TEXT)")
    chats = sqlite3.connect(titan_data_dir / "agno_sessions.db", check_same_thread=False)
    chats.execute("CREATE TABLE titan_sessions(session_id TEXT PRIMARY KEY, user_id TEXT, runs JSON, created_at INTEGER, updated_at INTEGER)")
    conscious.execute("CREATE TABLE epochs(epoch_id INTEGER PRIMARY KEY, timestamp REAL)")
    conscious.execute("INSERT INTO epochs VALUES (4711, ?)", (time.time() - 1,))
    for c in (inner, episodic, conscious):
        c.commit()

    def act(when):
        inner.execute("INSERT INTO creative_works(timestamp, work_type, assessment_score) VALUES (?, 'art', 0.9)", (when,))
        # A talk as the chat keeps it: text in text; the run's own moment is the start of the program, only the message knows when it was said.
        turns = [{"created_at": 1, "messages": [{"role": "system", "created_at": int(at)}, {"role": "user", "content": "a secret thing", "created_at": int(at)}]} for at in (when - 7200, when)]
        chats.execute("INSERT INTO titan_sessions VALUES ('s', 'person-7', ?, ?, ?)", (json.dumps(json.dumps(turns)), int(when) - 7200, int(when) + 1))
        # The judge writes about it later, not about every talk, and never about the maker's: his row is not the talk.
        episodic.execute("INSERT INTO episodic_memory(created_at, event_type, description, person_id) VALUES (?, 'conversation', 'Conversation with X', 'the judge')", (when,))
        inner.commit(), episodic.commit(), chats.commit()
    yield act
    for w in keep:
        w.close()


def _lines(titan_data_dir):
    db = titan_data_dir / "felt_record.db"
    if not db.exists():
        return []
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    try:
        return c.execute("SELECT * FROM record ORDER BY minute").fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        c.close()


def _until(true, what):
    """Wait for something to have happened, not for a clock: on a busy machine the worker starts late."""
    end = time.time() + 30
    while time.time() < end:
        if true():
            return
        time.sleep(0.05)
    raise AssertionError(f"waited 30 seconds in vain: {what}")


def _work(titan_data_dir, during, recv=None):
    """The product's worker runs while `during` does; then it is told to stop, as the product does. `recv`: what the
    bus brings it.
    """
    from titan_hcl.modules.emot_cgn_worker import emot_cgn_worker_main
    recv = Queue() if recv is None else recv
    t = threading.Thread(target=emot_cgn_worker_main, daemon=True, args=(recv, Queue(), "emot_cgn", {
        "titan_id": "T_TEST", "emot_cgn_save_dir": str(titan_data_dir / "emot_cgn"), "inner_memory_db_path": str(titan_data_dir / "inner_memory.db")}))
    t.start()
    try:
        during()
    finally:
        recv.put({"type": "MODULE_SHUTDOWN", "src": "guardian", "dst": "emot_cgn", "ts": time.time(), "payload": {}})
        t.join(timeout=30)
    assert not t.is_alive()


def _he_acts_and_it_is_written_down(him, titan_data_dir):
    """One act while the worker looks; returns the line of that minute once what he did stands in it."""
    before = len(_lines(titan_data_dir))
    _until(lambda: len(_lines(titan_data_dir)) > before, "a line")
    when = time.time() // 1 + 0.5       # the chat keeps whole seconds
    him(when)

    def line():
        return next((r for r in _lines(titan_data_dir) if r["minute"] <= when < r["minute"] + MINUTE and r["doing"] is not None), None)
    _until(line, "what he did in the line of its minute")
    return line()


def test_the_running_worker_writes_what_he_felt_sensed_and_did(him, titan_data_dir):
    found = []
    _work(titan_data_dir, lambda: found.append(_he_acts_and_it_is_written_down(him, titan_data_dir)))
    line = found[0]
    got = felt_record.unpack(titan_data_dir / "felt_record.db", line)
    assert line["epoch"] == 4711 and line["looks"] >= 1
    assert got["felt"]["inner_body.0"] == pytest.approx(.9) and len(got["felt"]) == 130 and got["swing"]["inner_body.0"] == pytest.approx(0, abs=1e-6)
    assert got["balance"]["outer_mind"] == pytest.approx(1.0)
    assert got["messengers"]["DA"] == pytest.approx(.55) and got["normal"]["5HT"] == pytest.approx(.51)
    assert got["hormones"]["CURIOSITY"] == pytest.approx(1.5) and got["threshold"]["CURIOSITY"] == pytest.approx(1.5)
    assert got["senses"]["outer_body.network_monitor_stats.ping_variance"] == pytest.approx(.25)
    assert {n: v for n, v in got["senses"].items() if n.endswith(".signal")} == {f"{part}.signal": .75 for part in felt_record.PARTS if part != "outer_body"}
    assert sorted(got["doing"]) == [["makes a picture", 0.9], ["talks", "person-7"]]


def test_nothing_that_was_said_and_no_copy_of_his_works_gets_in(him, titan_data_dir):
    _work(titan_data_dir, lambda: _he_acts_and_it_is_written_down(him, titan_data_dir))
    c = sqlite3.connect(titan_data_dir / "felt_record.db")
    everything = "\n".join(c.iterdump())
    c.close()
    assert "person-7" in everything and "secret thing" not in everything
    names = [n for n in felt_record.unpack(titan_data_dir / "felt_record.db", _lines(titan_data_dir)[-1])["senses"]]
    assert names and not [n for n in names if "digest" in n or n.endswith("_ts") or "web_search" in n]


def test_a_minute_nobody_looked_stays_empty(him, titan_data_dir):
    _work(titan_data_dir, lambda: _until(lambda: len(_lines(titan_data_dir)) >= 2, "two lines"))
    first = _lines(titan_data_dir)
    assert first[-1]["doing"] is None, "the last minute before the break cannot have its acts yet"
    time.sleep(2.5 * MINUTE)
    _work(titan_data_dir, lambda: _until(lambda: len(_lines(titan_data_dir)) >= len(first) + 2, "lines after the break"))
    minutes = [r["minute"] for r in _lines(titan_data_dir)]
    assert max(b - a for a, b in zip(minutes, minutes[1:])) >= 2 * MINUTE, "the time he was away was filled in"
    assert [r["minute"] for r in _lines(titan_data_dir)[:len(first)] if r["doing"] is None] == [], "what he did before the break was never added"


def test_without_his_body_there_is_no_line(titan_data_dir, monkeypatch):
    monkeypatch.setattr(felt_record, "MINUTE_S", .3)
    monkeypatch.setattr(felt_record, "LOOK_S", .05)
    looks = []
    look = felt_record.FeltRecord.look
    monkeypatch.setattr(felt_record.FeltRecord, "look", lambda self, now: (looks.append(now), look(self, now))[1])
    _work(titan_data_dir, lambda: _until(lambda: looks and looks[-1] - looks[0] > 1.5, "five minutes of looking"))
    assert _lines(titan_data_dir) == [], "a line was written although no part of him could be read"
