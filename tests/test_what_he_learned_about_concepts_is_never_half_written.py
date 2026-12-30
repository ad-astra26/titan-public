"""`cgn_state.pt` is the only file with what he learned about concepts. A save that is broken off, two saves at
once, or something learned during a save may cost that save, never what was there before.
"""
import threading
import time

import pytest
import torch

from titan_hcl.logic import cgn as module
from titan_hcl.logic.cgn import ConceptGroundingNetwork


@pytest.fixture
def he(tmp_path):
    him = ConceptGroundingNetwork(state_dir=str(tmp_path))
    him._total_groundings = 41
    him._save_state()
    return him


def _after_a_restart(tmp_path) -> int:
    return ConceptGroundingNetwork(state_dir=str(tmp_path))._total_groundings


def test_a_save_that_is_broken_off_leaves_what_was_there(he, tmp_path, monkeypatch):
    def ended_in_the_middle(state, to):
        with open(to, "wb") as f:
            f.write(b"PK\x03\x04 half")
        raise OSError("no space left on device")
    monkeypatch.setattr(module.torch, "save", ended_in_the_middle)
    he._total_groundings = 42
    he._save_state()
    assert _after_a_restart(tmp_path) == 41


def test_two_saves_never_write_at_once(he, tmp_path, monkeypatch):
    """The regular save runs in a thread of its own; the one at the end of the module comes whenever it comes."""
    real, inside, most = torch.save, [], []

    def slowly(state, to):
        inside.append(1)
        most.append(len(inside))
        time.sleep(0.3)
        real(state, to)
        inside.pop()
    monkeypatch.setattr(module.torch, "save", slowly)
    regular = threading.Thread(target=he._save_state)
    regular.start()
    time.sleep(0.1)
    he._total_groundings = 43
    he._save_state()
    regular.join()
    assert most == [1, 1] and _after_a_restart(tmp_path) == 43


def test_something_learned_during_a_save_does_not_cost_the_save(he, tmp_path):
    class Growing(dict):
        def get(self, *a):
            he._concept_journeys[f"new-{len(he._concept_journeys)}"] = {"consumers_seen": set()}
            return super().get(*a)
    he._concept_journeys["warm"] = Growing(consumers_seen={"language"})
    he._concept_journeys["calm"] = Growing(consumers_seen={"language"})
    he._total_groundings = 44
    he._save_state()
    assert _after_a_restart(tmp_path) == 44


def test_a_file_he_cannot_read_is_kept_aside_not_written_over(he, tmp_path):
    (tmp_path / "cgn_state.pt").write_bytes(b"torn")
    him = ConceptGroundingNetwork(state_dir=str(tmp_path))
    him._save_state()
    assert [p.read_bytes() for p in tmp_path.glob("cgn_state.pt.unreadable-*")] == [b"torn"]
