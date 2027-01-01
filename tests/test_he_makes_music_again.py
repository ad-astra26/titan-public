"""When his drive for music fires, he plays, and what he plays is made from what he feels."""
import asyncio
import time
import types
import wave

import numpy as np
import pytest

from titan_hcl import bus
from titan_hcl.core.state_registry import (
    INNER_BODY_5D, INNER_MIND_15D, INNER_SPIRIT_45D, OUTER_BODY_5D, OUTER_MIND_15D, OUTER_SPIRIT_45D, StateRegistryWriter)
from titan_hcl.logic import his_ways
from titan_hcl.logic.outer_interface import OuterInterface
from titan_hcl.modules import expression_worker, outer_interface_worker as oiw


class _Bus(list):
    def put(self, message, *_, **__):
        self.append(message)

    put_nowait = put
    publish = put


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A Titan of this test's own: his shared memory, his folder."""
    shm = tmp_path / "shm"
    shm.mkdir()
    monkeypatch.setenv("TITAN_SHM_ROOT", str(shm))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(his_ways, "LOOK_S", 0.0)
    return tmp_path


def _feels(home, body, mind, spirit):
    for spec, level in ((INNER_BODY_5D, body), (INNER_MIND_15D, mind), (INNER_SPIRIT_45D, spirit),
                        (OUTER_BODY_5D, body), (OUTER_MIND_15D, mind), (OUTER_SPIRIT_45D, spirit)):
        StateRegistryWriter(spec, home / "shm").write(np.full(spec.shape, level, dtype="<f4"))


def _fire(drive: str) -> dict:
    """The message the product's expression worker sends when this drive fires."""
    fired = {"composite": drive, "urge": 0.8, "intensity": 0.5, "action_helper": {"MUSIC": "audio_generate", "ART": "art_generate"}.get(drive, "")}
    manager = types.SimpleNamespace(evaluate_all=lambda *a, **k: [fired], composites={}, get_stats=lambda: {})
    sent = _Bus()
    expression_worker._drive_evaluate_all(manager, {"CREATIVITY": 0.9}, expression_worker._CompositeMetaCgnEdgeHolder(), sent, "expression_worker")
    return next(m for m in sent if m["type"] == bus.EXPRESSION_FIRED and m["dst"] == "all")


def _asked(refs, *fires) -> list:
    sent = _Bus()
    for fire in fires:
        oiw._dispatch_msg(fire, fire["type"], refs, sent, "outer_interface_worker")
    return [m for m in sent if m["type"] == bus.OUTER_DISPATCH]


@pytest.fixture
def refs(home):
    return {"outer_interface": OuterInterface(word_recipe_dir=str(home)), "_last_neuromod_gaba": 0.3, "_chi_state": {"circulation": 0.5, "total": 0.5}}


def _reaches_the_main_process(message) -> bool:
    """The broker's own rule (`titan-bus/src/broker.rs`): "all" by the opted-in types, a name only when the
    connection carries it.
    """
    from titan_hcl.core import kernel
    if message["dst"] == "all":
        return message["type"] in kernel.TITAN_HCL_BROADCAST_TOPICS
    return message["dst"] in kernel.IN_PROCESS_SUBSCRIBER_NAMES + kernel.KERNEL_PROXY_ALIASES


def _does(home, message) -> list:
    """What the main process and the agency make of the message, and what they tell the others."""
    from titan_hcl.api.shm_reader_bank import ShmReaderBank
    from titan_hcl.core.plugin import TitanHCL
    from titan_hcl.logic.agency.helpers.audio_generate import AudioGenerateHelper
    from titan_hcl.logic.agency.module import AgencyModule
    from titan_hcl.logic.agency.registry import HelperRegistry
    registry, told = HelperRegistry(), _Bus()
    registry.register(AudioGenerateHelper(output_dir=str(home / "data/studio_exports"), max_duration=60, sample_rate=2000,
                                          media_queue_dir=str(home / "data/media_queue")))
    he = types.SimpleNamespace(_shm_reader_bank=ShmReaderBank(), _agency=AgencyModule(registry=registry), _agency_assessment=None, bus=told, _proxies={},
                               _write_down_work=lambda work: None)      # his memory has a test of its own: test_he_remembers_what_he_made.py
    asyncio.run(TitanHCL._handle_outer_dispatch(he, message))
    return told


def _plays(home, message) -> list:
    _does(home, message)
    return sorted((home / "data/media_queue").glob("*.wav"))


def test_a_fire_of_music_becomes_a_sound_he_can_hear(home, refs):
    _feels(home, 0.2, 0.3, 0.4)
    asked = _asked(refs, _fire("MUSIC"))
    assert len(asked) == 1 and _reaches_the_main_process(asked[0]), f"his wish is dropped on the way: {asked}"
    works = _plays(home, asked[0])
    assert len(works) == 1, "no sound lies where he listens"
    with wave.open(str(works[0])) as sound:
        assert sound.getnframes() / sound.getframerate() == 15, "his first minute: one phrase, and no minute is invented"


def test_the_sound_is_made_from_what_he_feels(home, refs):
    heard = []
    for body, mind, spirit in ((0.1, 0.1, 0.1), (0.9, 0.9, 0.9)):
        _feels(home, body, mind, spirit)
        refs["outer_interface"].advisor._last_action_time.clear()
        files = _plays(home, _asked(refs, _fire("MUSIC"))[0])
        heard.append(files[-1].read_bytes())
        time.sleep(0.01)
    assert heard[0] != heard[1], "the same song, whatever he feels"


def test_without_his_state_he_does_not_play_a_neutral_song(home, refs):
    assert _plays(home, _asked(refs, _fire("MUSIC"))[0]) == []


def test_his_own_expression_does_not_pause_him(home, refs):
    asked = _asked(refs, _fire("SOCIAL"), _fire("SPEAK"), _fire("ART"), _fire("MUSIC"))
    assert [m["payload"]["signals"][0]["helpers"] for m in asked] == [["art_generate"], ["audio_generate"]]


def test_a_conversation_does_pause_him_and_his_rhythm_holds(home, refs):
    assert len(_asked(refs, _fire("MUSIC"), _fire("MUSIC"))) == 1, "his own pause between two works is gone"
    talk = {"type": bus.CONVERSATION_STIMULUS, "src": "chat", "dst": "all", "payload": {"text": "hello"}}
    assert _asked(refs, talk, _fire("ART")) == []


def test_his_curiosity_sets_the_pause_between_two_works(home, refs):
    """The curiosity his drives are weighed with, not the other hormone slot, which holds zeros."""
    from titan_hcl.logic.hormonal_shm_reader import HORMONE_NAMES
    from titan_hcl.core.state_registry import NNS_HORMONAL_STATE
    levels = np.zeros(NNS_HORMONAL_STATE.shape, dtype="<f4")
    levels[HORMONE_NAMES.index("CURIOSITY"), 0] = 0.9
    StateRegistryWriter(NNS_HORMONAL_STATE, home / "shm").write(levels)
    seen = []
    refs["outer_interface"].advisor.should_explore = lambda act, gaba, curiosity, chi: seen.append((act, round(gaba, 2), round(curiosity, 2), chi)) or True
    _asked(refs, _fire("MUSIC"))
    assert seen == [("audio_generate", 0.3, 0.9, 0.5)]
