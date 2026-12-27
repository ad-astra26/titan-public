"""His six messengers exist once, in neuromod_worker. Whoever needs them reads the living ones; and while he
sleeps they are cleared faster.
"""
import ast
import queue
import time
import types
from pathlib import Path

import numpy as np
import pytest

from titan_hcl.core.state_registry import NEUROMOD_INPUTS, NEUROMOD_STATE, StateRegistryWriter, ensure_shm_root
from titan_hcl.logic.dream_state_specs import DREAM_STATE_SPEC
from titan_hcl.logic.inner_coordinator import InnerTrinityCoordinator
from titan_hcl.logic.inner_state import InnerState
from titan_hcl.logic.life_force_inputs_builder import compute_life_force_inputs
from titan_hcl.logic.neuromodulator import NeuromodulatorSystem
from titan_hcl.logic.observables import ObservableEngine
from titan_hcl.logic.observation_space import ObservationSpace
from titan_hcl.logic.spirit_state import SpiritState
from titan_hcl.modules import cognitive_worker, neuromod_worker

ROOT = Path(__file__).resolve().parents[1]
LEVELS = {"DA": 0.61, "5HT": 0.72, "NE": 0.43, "ACh": 0.34, "Endorphin": 0.25, "GABA": 0.16}


def _write(spec, value, shm):
    writer = StateRegistryWriter(spec, shm)
    if isinstance(value, dict):
        import msgpack
        writer.write_variable(msgpack.packb(value))
    else:
        writer.write(value)
    return writer


@pytest.fixture
def shm(monkeypatch):
    root = ensure_shm_root()
    monkeypatch.setattr(cognitive_worker, "load_titan_params", lambda: {"microkernel": {"shm_neuromod_enabled": True}})
    return root


def _coordinator():
    return InnerTrinityCoordinator(inner_state=InnerState(), spirit_state=SpiritState(), observable_engine=ObservableEngine())


def _publish(shm, levels):
    _write(NEUROMOD_STATE, np.array([[v, 1.0 + v, 0.0, v] for v in levels.values()], dtype=np.float32), shm)


class _Nets:
    """Stands where his eleven nets stand and keeps what the epoch gives them."""
    def __init__(self):
        self.space, self.given = ObservationSpace(), {}

    def update_observation_space(self, **given):
        self.given = given
        self.space.update(**given)

    def evaluate(self, *a, **k):
        return []

    def get_stats(self):
        return {}


def _epoch(refs, coordinator):
    cognitive_worker._drive_one_epoch(
        refs, {}, consciousness=None, coordinator=coordinator, pi_monitor=None, reasoning_engine=None, meta_engine=None,
        neuromod_reader=None, send_queue=queue.Queue(), name="cognitive_worker")


def test_his_nets_see_the_messengers_of_this_moment(shm):
    nets, coordinator = _Nets(), _coordinator()
    refs = {"neural_nervous_system": nets, "coordinator": coordinator,
            "_last_neuromod_stats": {"modulators": {n: {"level": 0.9, "setpoint": 0.5} for n in LEVELS}}}
    names = nets.space.get_feature_names("enriched")
    for levels in (LEVELS, {n: v / 2 for n, v in LEVELS.items()}):
        _publish(shm, levels)
        _epoch(refs, coordinator)
        seen = nets.space.build_input("enriched")
        assert [seen[i] for i, n in enumerate(names) if n.startswith("neuromod.")][:6] == pytest.approx(list(levels.values()), abs=1e-5)
    assert set(nets.given["neuromodulator_setpoints"].values()) == {0.5}


def test_his_reflex_programs_see_them_too():
    seen = {}
    coordinator = _coordinator()
    coordinator.nervous_system = types.SimpleNamespace(evaluate=lambda obs, neuromod_state, cgn_state: seen.update(neuromod_state) or [])
    coordinator.update_neuromodulators({n: {"level": v} for n, v in LEVELS.items()})
    coordinator.tick({"inner_body": [0.5] * 5, "inner_mind": [0.5] * 5, "inner_spirit": [0.5] * 5})
    assert seen == LEVELS


def test_his_life_force_feels_them():
    def force(level, setpoint, gain):
        c = _coordinator()
        c.update_neuromodulators({n: {"level": level, "setpoint": setpoint, "gain": gain} for n in LEVELS})
        return compute_life_force_inputs(coordinator=c, pi_monitor=None, neural_nervous_system=None, latest_epoch={}, vocab_db_path=":memory:")
    calm, torn = force(0.5, 0.5, 1.3), force(0.9, 0.5, 2.1)
    assert (calm["learning_rate_gain"], torn["learning_rate_gain"]) == (1.3, 2.1)
    assert calm["neuromodulator_homeostasis"] == 1.0 and torn["neuromodulator_homeostasis"] == pytest.approx(0.2)
    assert calm["emotional_coherence"] > 0.8


def test_the_living_system_publishes_its_set_points(tmp_path):
    s = NeuromodulatorSystem(data_dir=str(tmp_path))
    s.modulators["GABA"].setpoint = 0.17
    assert neuromod_worker._build_stats_payload(s, "X")["modulators"]["GABA"]["setpoint"] == 0.17


def _living(shm, tmp_path, asleep, ticks=40):
    """"""
    s = NeuromodulatorSystem(data_dir=str(tmp_path / f"n{asleep}"))
    for m in s.modulators.values():
        m.level = 0.5
    _write(NEUROMOD_INPUTS, {"inputs": {n: 0.3 for n in LEVELS}, "chi_health": 1.0, "dt": 1.0}, shm)
    _write(DREAM_STATE_SPEC, {"is_dreaming": asleep, "state": "asleep" if asleep else "awake", "last_transition_ts": time.time(), "ts": time.time()}, shm)
    inputs, dream = neuromod_worker._maybe_get_inputs_reader(None), neuromod_worker._dream_reader(None)
    for _ in range(ticks):
        assert neuromod_worker._drive_evaluate(s, inputs, dream)[0]
    return s, inputs, dream


def test_asleep_his_messengers_are_cleared_faster(shm, tmp_path):
    awake, *_ = _living(shm, tmp_path, False)
    asleep, *_ = _living(shm, tmp_path, True)
    for n in ("DA", "5HT", "NE", "ACh", "Endorphin"):
        assert asleep.modulators[n].level < awake.modulators[n].level - 0.01, n


def test_waking_ends_it_and_leaves_what_his_receptors_learned(shm, tmp_path):
    s, inputs, dream = _living(shm, tmp_path, True)
    s.modulators["5HT"].sensitivity = 0.18
    _write(DREAM_STATE_SPEC, {"is_dreaming": False, "state": "awake", "last_transition_ts": time.time(), "ts": time.time()}, shm)
    time.sleep(0.15)                 # the reader keeps a value for 0.1 s
    neuromod_worker._drive_evaluate(s, inputs, dream)
    assert {m._dream_clearance_boost for m in s.modulators.values()} == {1.0}
    assert s.modulators["5HT"].sensitivity == pytest.approx(0.18, abs=0.01)


def test_there_is_no_second_system():
    makers = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "titan_hcl").rglob("*.py")) for node in ast.walk(ast.parse(p.read_text()))
              if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "NeuromodulatorSystem"]
    assert makers == ["titan_hcl/modules/neuromod_worker.py"]


def test_a_dream_runs_through_without_the_old_copy():
    """distill_cycle finds something: the step after it used to take GABA from the copy."""
    coordinator = _coordinator()
    coordinator._exp_orchestrator = types.SimpleNamespace(distill_cycle=lambda **k: ["an insight"])
    with pytest.MonkeyPatch.context() as m:
        warned = []
        m.setattr("titan_hcl.logic.inner_coordinator.logger.warning", lambda *a: warned.append(a))
        coordinator._run_dream_distillation()
    assert not warned
