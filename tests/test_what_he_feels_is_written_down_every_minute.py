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
    conscious.execute("CREATE TABLE epochs(epoch_id INTEGER PRIMARY KEY, timestamp REAL)")
    conscious.execute("INSERT INTO epochs VALUES (4711, ?)", (time.time() - 1,))
    for c in (inner, episodic, conscious):
        c.commit()

    def act(when):
        inner.execute("INSERT INTO creative_works(timestamp, work_type, assessment_score) VALUES (?, 'art', 0.9)", (when,))
        episodic.execute("INSERT INTO episodic_memory(created_at, event_type, description, person_id) VALUES (?, 'conversation', 'Conversation with X: a secret thing', 'person-7')", (when,))
        inner.commit(), episodic.commit()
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


def _work(titan_data_dir, seconds, during=lambda: None):
    from titan_hcl.modules.emot_cgn_worker import emot_cgn_worker_main
    recv = Queue()
    t = threading.Thread(target=emot_cgn_worker_main, daemon=True, args=(recv, Queue(), "emot_cgn", {
        "titan_id": "T_TEST", "emot_cgn_save_dir": str(titan_data_dir / "emot_cgn"), "inner_memory_db_path": str(titan_data_dir / "inner_memory.db")}))
    t.start()
    during()
    time.sleep(seconds)
    recv.put({"type": "MODULE_SHUTDOWN", "src": "guardian", "dst": "emot_cgn", "ts": time.time(), "payload": {}})
    t.join(timeout=10)
    assert not t.is_alive()


def test_the_running_worker_writes_what_he_felt_sensed_and_did(him, titan_data_dir):
    when = []

    def later():
        time.sleep(2.5)
        when.append(time.time())
        him(when[0])
    _work(titan_data_dir, 3.5, later)
    lines = _lines(titan_data_dir)
    assert len(lines) >= 3, "the worker ran for several minutes and left no lines"
    line = next(r for r in lines if r["minute"] <= when[0] < r["minute"] + MINUTE)
    got = felt_record.unpack(titan_data_dir / "felt_record.db", line)
    assert line["epoch"] == 4711 and line["looks"] > 3
    assert got["felt"]["inner_body.0"] == pytest.approx(.9) and len(got["felt"]) == 130 and got["swing"]["inner_body.0"] == pytest.approx(0, abs=1e-6)
    assert got["balance"]["outer_mind"] == pytest.approx(1.0)
    assert got["messengers"]["DA"] == pytest.approx(.55) and got["normal"]["5HT"] == pytest.approx(.51)
    assert got["hormones"]["CURIOSITY"] == pytest.approx(1.5) and got["threshold"]["CURIOSITY"] == pytest.approx(1.5)
    assert got["senses"]["outer_body.network_monitor_stats.ping_variance"] == pytest.approx(.25)
    assert {n: v for n, v in got["senses"].items() if n.endswith(".signal")} == {f"{part}.signal": .75 for part in felt_record.PARTS if part != "outer_body"}
    assert got["doing"] == [["talks", "person-7"], ["makes a picture", 0.9]]


def test_nothing_that_was_said_and_no_copy_of_his_works_gets_in(him, titan_data_dir):
    _work(titan_data_dir, 3.0, lambda: him(time.time() + .3))
    c = sqlite3.connect(titan_data_dir / "felt_record.db")
    everything = "\n".join(c.iterdump())
    c.close()
    assert "person-7" in everything and "secret thing" not in everything
    names = [n for n in felt_record.unpack(titan_data_dir / "felt_record.db", _lines(titan_data_dir)[-1])["senses"]]
    assert names and not [n for n in names if "digest" in n or n.endswith("_ts") or "web_search" in n]


def test_a_minute_nobody_looked_stays_empty(him, titan_data_dir):
    _work(titan_data_dir, 2.5)
    time.sleep(2.5)
    _work(titan_data_dir, 2.5)
    minutes = [r["minute"] for r in _lines(titan_data_dir)]
    assert max(b - a for a, b in zip(minutes, minutes[1:])) >= 2 * MINUTE, "the time he was away was filled in"
    assert [r for r in _lines(titan_data_dir) if r["minute"] < max(minutes) - 3 and r["doing"] is None] == [], "what he did before the break was never added"


def test_without_his_body_there_is_no_line(titan_data_dir, monkeypatch):
    monkeypatch.setattr(felt_record, "MINUTE_S", .3)
    monkeypatch.setattr(felt_record, "LOOK_S", .05)
    _work(titan_data_dir, 2.0)
    assert _lines(titan_data_dir) == [], "a line was written although no part of him could be read"
