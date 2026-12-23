"""Meditation counts Titan's OWN epochs, not the kernel's beat."""
from __future__ import annotations

import json
import queue
import threading
import time

import msgpack
import numpy as np
import pytest

from titan_hcl import bus
from titan_hcl.core.state_registry import (
    NEUROMOD_STATE, StateRegistryWriter, ensure_shm_root)
from titan_hcl.logic.consciousness_age_state_specs import CONSCIOUSNESS_AGE_SPEC
from titan_hcl.logic.dream_state_specs import DREAM_STATE_SPEC

HOUR = 3600.0
AGE = 1_852_000          # his age when he last meditated
CALM, UPSET = 1.05, 1.60  # modulator gain; 1.0 = at its setpoint
TITAN = "OWNTIME"


class _Outbox:
    """The worker's send queue: records everything, answers for the memory worker, and hands the worker the messages
    it sends to itself.
    """

    def __init__(self, inbox: queue.Queue):
        self.inbox, self.sent = inbox, []

    def put_nowait(self, msg):
        self.sent.append(msg)
        if msg["type"] == bus.QUERY and msg["payload"].get("action") == "run_meditation":
            self.inbox.put({"type": bus.RESPONSE, "rid": msg["rid"], "payload": {
                "promoted": 1, "pruned": 0, "success": True, "persistent_count": 3}})
        elif msg["type"] == bus.MEDITATION_REQUEST:
            self.inbox.put(msg)

    put = put_nowait


class _Titan:
    def __init__(self, root, home, monkeypatch, *, hours_ago, last_epoch):
        self.home = home
        self.inbox: queue.Queue = queue.Queue()
        self.outbox = _Outbox(self.inbox)
        self.ages = StateRegistryWriter(CONSCIOUSNESS_AGE_SPEC, root)
        self.gains = StateRegistryWriter(NEUROMOD_STATE, root)
        self.dreams = StateRegistryWriter(DREAM_STATE_SPEC, root)
        (home / "data").mkdir()
        (home / "data" / "meditation_state.json").write_text(json.dumps({
            "last_epoch": last_epoch, "count": 5, "successful_count": 5,
            "count_since_nft": 1, "last_ts": time.time() - hours_ago * HOUR}))
        monkeypatch.chdir(home)
        self.thread = None

    def age(self, epochs):
        self.ages.write_variable(msgpack.packb(
            {"age_epochs": epochs, "schema_version": 1, "ts": time.time()}))

    def mood(self, gain):
        arr = np.full((6, 4), 0.5, dtype="<f4")
        arr[:, 1] = gain
        self.gains.write(arr)

    def dreaming(self, yes):
        self.dreams.write_variable(msgpack.packb(
            {"is_dreaming": yes, "schema_version": 1, "ts": time.time()}))

    def start(self):
        from titan_hcl.modules.meditation_worker import meditation_worker_main
        self.thread = threading.Thread(
            target=meditation_worker_main, daemon=True,
            args=(self.inbox, self.outbox, "meditation", {"titan_id": TITAN}))
        self.thread.start()

    def beats(self, first, count):
        """`count` kernel beats, then wait until the worker has handled them all."""
        for i in range(count):
            self.inbox.put({"type": bus.KERNEL_EPOCH_TICK,
                            "payload": {"epoch_id": first + i, "ts": time.time()}})
        self.settle()

    def settle(self):
        for _ in range(2):   # the second None is taken only once everything before is done
            self.inbox.put(None)
            self._until(self.inbox.empty, "the worker to empty its inbox")

    def stop(self):
        self.inbox.put({"type": bus.MODULE_SHUTDOWN, "payload": {}})
        self.thread.join(20)
        assert not self.thread.is_alive()
        return json.loads((self.home / "data" / "meditation_state.json").read_text())

    def cycle_done(self):
        self._until(lambda: self.of(bus.MEDITATION_COMPLETE), "a finished meditation")

    def of(self, kind):
        return [m["payload"] for m in self.outbox.sent if m["type"] == kind]

    @staticmethod
    def _until(cond, what):
        end = time.time() + 20
        while not cond():
            assert time.time() < end, f"timed out waiting for {what}"
            time.sleep(0.01)


@pytest.fixture
def titan(tmp_path, monkeypatch):
    root = ensure_shm_root(TITAN)

    def make(**kw):
        return _Titan(root, tmp_path, monkeypatch, **kw)
    return make


def test_after_a_kernel_restart_he_still_meditates_from_his_own_balance(titan):
    t = titan(hours_ago=4.6, last_epoch=AGE)
    t.age(AGE + 1550); t.mood(CALM); t.start()
    t.beats(1, 5)                      # the kernel has just booted: its count is tiny
    t.cycle_done(); state = t.stop()
    first = t.of(bus.MEDITATION_REQUEST)[0]
    assert first["reason"] == "homeostatic_balance_sustained"
    assert (first["epoch_id"], first["epoch_gap"]) == (AGE + 1550, 1550)
    assert state["last_epoch"] == AGE + 1550
    assert t.of(bus.MEDITATION_COMPLETE)[0]["epoch"] == AGE + 1550


def test_a_kin_meditation_records_his_own_epoch(titan):
    t = titan(hours_ago=4.6, last_epoch=AGE)
    t.age(AGE + 900); t.mood(CALM); t.start()
    t.inbox.put({"type": bus.EXPRESSION_FIRED, "payload": {"composite": "KIN_SENSE"}})
    t.cycle_done(); state = t.stop()
    assert t.of(bus.MEDITATION_COMPLETE)[0]["trigger"] == "kin_sense"
    assert state["last_epoch"] == AGE + 900


def test_a_fast_kernel_beat_does_not_hurry_him(titan):
    t = titan(hours_ago=4.2, last_epoch=AGE)
    t.age(AGE + 1400); t.mood(CALM); t.start()     # 1,400 of his epochs: not yet
    t.beats(AGE + 50_000, 20)
    t.stop()
    assert t.of(bus.MEDITATION_REQUEST) == []


def test_calm_is_averaged_over_his_epochs_not_over_kernel_beats(titan):
    t = titan(hours_ago=4.6, last_epoch=AGE)
    t.age(AGE + 1499); t.mood(UPSET); t.start()
    t.beats(1, 5)                                   # one upset epoch
    t.mood(CALM); t.beats(6, 400)                   # still the same epoch of his
    t.age(AGE + 1501); t.beats(406, 3)
    t.cycle_done(); t.stop()
    asked = t.of(bus.MEDITATION_REQUEST)[0]
    assert asked["balance"] > 0.9
    assert asked["balance_sustain"] < 0.5, "400 beats inside one epoch counted as 400 epochs of calm"


def test_without_his_clock_the_six_hour_safeguard_holds_and_nothing_is_forgotten(titan):
    t = titan(hours_ago=6.1, last_epoch=AGE)
    t.mood(CALM); t.start()                         # the age slot was never written
    t.beats(1, 5)
    t.cycle_done(); state = t.stop()
    assert t.of(bus.MEDITATION_REQUEST)[0]["reason"] == "hard_floor_max_interval"
    assert state["last_epoch"] == AGE, "a missing clock wiped the epoch of his last meditation"


def test_a_dream_is_not_interrupted_by_a_meditation(titan):
    """Everything says "meditate": 4.6 h, calm, 1550 of his own epochs. He dreams, so it waits."""
    t = titan(hours_ago=4.6, last_epoch=AGE)
    t.age(AGE + 1550); t.mood(CALM); t.dreaming(True); t.start()
    t.beats(1, 5)
    t.inbox.put({"type": bus.EXPRESSION_FIRED, "payload": {"composite": "KIN_SENSE"}})
    t.settle()
    assert t.of(bus.MEDITATION_REQUEST) == []
    t.dreaming(False)
    time.sleep(0.15)                   # the reader looks again after 0.1 s
    t.beats(6, 5)
    t.cycle_done(); t.stop()


def test_a_dream_that_never_ends_cannot_keep_him_from_his_six_hours(titan):
    t = titan(hours_ago=6.1, last_epoch=AGE)
    t.age(AGE + 2000); t.mood(CALM); t.dreaming(True); t.start()
    t.beats(1, 2)
    t.cycle_done(); t.stop()
