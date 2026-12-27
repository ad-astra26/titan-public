"""A dream gives his nets an extra round of learning, and leaves their learning rate as it was."""
import ast
import logging
from pathlib import Path

import numpy as np
import pytest

from titan_hcl.logic.inner_coordinator import InnerTrinityCoordinator
from titan_hcl.logic.inner_state import InnerState
from titan_hcl.logic.neural_nervous_system import NeuralNervousSystem
from titan_hcl.logic.observables import ObservableEngine
from titan_hcl.logic.spirit_state import SpiritState

PARTS = ("inner_body", "inner_mind", "inner_spirit", "outer_body", "outer_mind", "outer_spirit")
SEEN = {p: {"coherence": 0.9, "magnitude": 0.7, "velocity": 0.05, "direction": 0.95, "polarity": 0.1} for p in PARTS}


@pytest.fixture
def his_programs(tmp_path):
    one = {"enabled": True, "fire_threshold": 0.3, "input_features": "standard"}
    ns = NeuralNervousSystem({"warmup_steps": 0, "train_every_n": 10**9, "batch_size": 4, "save_every_n": 10**9,
                              "programs": {n: dict(one) for n in ("REFLEX", "FOCUS", "IMPULSE")}}, data_dir=str(tmp_path))
    ns.update_observation_space(observables=SEEN)
    rng = np.random.default_rng(3)
    for name, buf in ns.buffers.items():
        for _ in range(40):
            buf.add(observation=rng.random(ns.programs[name].input_dim).tolist(), urgency=0.5, vm_baseline=0.5, reward=0.8, fired=True)
    return ns


def dream(ns):
    coordinator = InnerTrinityCoordinator(inner_state=InnerState(), spirit_state=SpiritState(), observable_engine=ObservableEngine(), neural_nervous_system=ns)
    coordinator._on_dream_begin()


def test_every_net_learns_in_a_dream_and_keeps_its_rate(his_programs):
    before = {n: (net.w3.copy(), net.b3.copy(), net.lr) for n, net in his_programs.programs.items()}
    for _ in range(3):
        dream(his_programs)
    for n, net in his_programs.programs.items():
        assert not np.allclose(net.b3, before[n][1], atol=0), f"{n} learned nothing"
        assert net.lr == before[n][2], f"{n}: the rate of learning stayed changed after the dream"


def test_one_net_that_fails_is_told_and_the_others_learn(his_programs, monkeypatch, caplog):
    broken = his_programs.programs["FOCUS"]
    monkeypatch.setattr(broken, "train_step", lambda *_, **__: 1 / 0)
    others = {n: net.b3.copy() for n, net in his_programs.programs.items() if n != "FOCUS"}
    rate = broken.lr
    with caplog.at_level(logging.ERROR):
        dream(his_programs)
    assert broken.lr == rate
    assert any("FOCUS" in r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR)
    assert all(not np.allclose(his_programs.programs[n].b3, b, atol=0) for n, b in others.items())


def test_a_dream_learns_twice_as_strongly_as_waking(his_programs, monkeypatch):
    used = []
    net = his_programs.programs["REFLEX"]
    real = net.train_step
    monkeypatch.setattr(net, "train_step", lambda *a, **k: used.append(k["rate"]) or real(*a, **k))
    his_programs._modulation = {}
    his_programs._train_all()
    dream(his_programs)
    assert used == pytest.approx([net.lr, 2 * net.lr])


def test_the_step_uses_the_rate_it_is_given(his_programs):
    net = his_programs.programs["REFLEX"]
    seen, wanted = np.full((2, net.input_dim), 0.5), np.ones((2, 1))
    start = net.b3.copy()
    net.train_step(seen, wanted)
    normal = net.b3 - start
    net.b3 = start.copy()
    fresh = {k: getattr(net, k).copy() for k in ("w1", "b1", "w2", "b2", "w3")}
    assert fresh and np.any(normal)
    net.train_step(seen, wanted, rate=0.0)
    assert np.allclose(net.b3, start, atol=0) and all(np.allclose(getattr(net, k), v, atol=0) for k, v in fresh.items())


def _reasoning():
    from titan_hcl.logic.reasoning import ReasoningPolicyNet
    return ReasoningPolicyNet(6), lambda net, **k: net.train_step(np.full(6, 0.5), 1, 1.0, **k)


def _meta():
    from titan_hcl.logic.meta_reasoning import MetaPolicy
    return MetaPolicy(input_dim=6), lambda net, **k: net.train_step(np.full(6, 0.5), 1, 1.0, **k)


def _mini():
    from titan_hcl.logic.mini_experience import MiniPolicyNet
    return MiniPolicyNet(6), lambda net, **k: net.train_step(np.full(6, 0.5), 1, 1.0, **k)


def _attention():
    from titan_hcl.logic.msl import MSLPolicyNet
    net = MSLPolicyNet()
    return net, lambda net, **k: net.train_step(np.full(net.input_dim, 0.5, dtype=np.float32), 1.0, **k)


@pytest.mark.parametrize("made", [_reasoning, _meta, _mini, _attention])
def test_every_learner_takes_the_rate_of_one_step(made):
    moved = []
    for rate in (None, 0.0, 2.0):
        np.random.seed(5)
        net, step = made()
        start = net.b3.copy()
        step(net, **({} if rate is None else {"rate": rate * net.lr}))
        moved.append(np.abs(net.b3 - start).sum())
    assert moved[0] > 0 and moved[1] == 0
    assert moved[2] == pytest.approx(2 * moved[0], rel=1e-3)


def test_nobody_writes_a_learning_rate_into_a_net():
    """The rate is given to the step. Written into the net and put back afterwards, one failure between the two
    leaves it there.
    """
    wrong = []
    for path in (Path(__file__).parents[1] / "titan_hcl").rglob("*.py"):
        text = path.read_text(errors="replace")
        if ".lr" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AugAssign) else []
            wrong += [f"{path.name}:{node.lineno}" for t in targets if isinstance(t, ast.Attribute) and t.attr == "lr"
                      and not (isinstance(t.value, ast.Name) and t.value.id == "self")]
    # restored from his settings when a saved policy is loaded, not for one step
    assert [w for w in wrong if not w.startswith("self_learning_worker.py")] == []
