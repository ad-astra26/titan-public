"""A prediction Titan makes about himself is judged after its horizon in HIS epochs."""
from __future__ import annotations

import queue
import time

import msgpack
import pytest

from titan_hcl import bus
from titan_hcl.core.state_registry import StateRegistryWriter, ensure_shm_root
from titan_hcl.logic.consciousness_age_state_specs import CONSCIOUSNESS_AGE_SPEC
from titan_hcl.logic.self_reasoning import SelfReasoningEngine
from titan_hcl.modules import self_reflection_worker as w

AGE, EPOCH_S = 1_852_000, 10.6
TITAN = "OWNTIME"


@pytest.fixture
def titan(tmp_path, monkeypatch):
    writes = []

    class _Writer:
        def write(self, sql, params, table=None):
            writes.append((sql, params))
            return type("R", (), {"ok": True, "last_row_id": len(writes)})()
    monkeypatch.setattr("titan_hcl.persistence.get_client", lambda **_: _Writer())
    slot = StateRegistryWriter(CONSCIOUSNESS_AGE_SPEC, ensure_shm_root(TITAN))
    t = type("T", (), {})()
    t.writes, t.out = writes, queue.Queue()
    t.engine = SelfReasoningEngine(config={}, db_path=str(tmp_path / "inner.db"))
    t.refs = {"self_reasoning": t.engine, "_last_self_pred_check_epoch": 0,
              "_shm_readers": w._init_shm_readers(TITAN)}

    def age(n):
        slot.write_variable(msgpack.packb(
            {"age_epochs": n, "schema_version": 1, "ts": time.time()}))

    def send(kind, payload):
        w._dispatch_msg({"type": kind, "payload": payload}, kind, t.refs, t.out,
                        "self_reflection_worker")

    def predict(beat):
        send(bus.META_INTROSPECT_REQUEST,
             {"sub_mode": "prediction", "epoch": beat, "neuromods": {"DA": 0.5}})
        return t.engine._active_predictions[-1]

    def live(pred, epochs):
        """`epochs` of his pass: his age and the wall clock move together."""
        pred.created_at -= epochs * EPOCH_S
        age(AGE + epochs)
        send(bus.KERNEL_EPOCH_TICK, {"epoch_id": 1_000_000})
    t.age, t.predict, t.live = age, predict, live
    return t


def test_a_prediction_is_made_and_judged_in_his_own_epochs(titan):
    titan.age(AGE)
    pred = titan.predict(beat=40_245)
    assert (pred.created_epoch, pred.check_epoch) == (AGE, AGE + 200)
    titan.live(pred, 150)
    assert not pred.verified, "judged before its horizon"
    titan.live(pred, 260)
    assert pred.verified and pred.prediction_error >= 0


def test_a_prediction_from_another_clock_is_closed_unjudged(titan):
    titan.age(AGE)
    pred = titan.predict(beat=1)
    pred.created_epoch, pred.check_epoch = 40_245, 40_647   # stored before this fix
    titan.live(pred, 0)
    assert titan.engine._active_predictions == []
    sql, params = titan.writes[-1]
    assert "prediction_error=-1.0" in sql and params[-1] == pred.prediction_id
    assert titan.engine._prediction_accuracy_ema == 0.5, "it must not count as a result"
    assert titan.out.empty(), "nor teach the self-model"

