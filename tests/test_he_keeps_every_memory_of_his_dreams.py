"""Nothing he brought back from a dream is ever deleted, and each dream has the number of his life, not one
counted from the last start.
"""
import json
import re
import sqlite3
import types
from pathlib import Path

import pytest

from titan_hcl.logic.dreaming import DreamingEngine
from titan_hcl.logic.experiential_memory import ExperientialMemory
from titan_hcl.logic.inner_coordinator import InnerTrinityCoordinator
from titan_hcl.logic.inner_state import InnerState
from titan_hcl.logic.observables import ObservableEngine
from titan_hcl.logic.spirit_state import SpiritState

ROOT = Path(__file__).resolve().parents[1]


def _insight(significance=0.3):
    return {"significance": significance, "felt_tensor": [0.1] * 130, "epoch_id": 1, "hormones": {}}


@pytest.fixture
def started(tmp_path):
    """A start of his: 5,518 dreams behind him, his memories carry the small numbers of earlier starts."""
    (tmp_path / "dreaming_state.json").write_text(json.dumps({"cycle_count": 5518}))
    memory = ExperientialMemory(str(tmp_path / "experiential_memory.db"))
    for number in (1, 2, 3, 112):
        memory.store_insight(_insight(), dream_cycle=number)
    asked = []
    coordinator = InnerTrinityCoordinator(inner_state=InnerState(), spirit_state=SpiritState(), observable_engine=ObservableEngine(),
                                          dreaming_engine=DreamingEngine(state_path=str(tmp_path / "dreaming_state.json")))
    coordinator.set_dream_subsystems(e_mem=memory, exp_orchestrator=types.SimpleNamespace(distill_cycle=lambda **k: asked.append(k["dream_cycle"]) or []))
    return coordinator, memory, asked, tmp_path


def _dream(coordinator, significance=0.3):
    coordinator.dreaming.begin_dreaming(coordinator.inner)
    coordinator._run_dream_distillation()
    summary = coordinator.dreaming.end_dreaming(coordinator.inner)
    coordinator._on_dream_end({**summary, "distilled_insights": [_insight(significance)]})


def test_twelve_dreams_later_every_memory_is_there_and_each_dream_has_its_own_number(started):
    coordinator, memory, asked, folder = started
    for _ in range(12):
        _dream(coordinator)
    numbers = [n for n, in sqlite3.connect(folder / "experiential_memory.db").execute("SELECT dream_cycle FROM experiential_memory ORDER BY id")]
    assert numbers == [1, 2, 3, 112, *range(5519, 5531)]
    assert asked == list(range(5519, 5531))
    assert coordinator.dreaming.get_stats()["cycle_count"] == 5530 == json.loads((folder / "dreaming_state.json").read_text())["cycle_count"]


def test_the_quality_of_his_dreams_is_that_of_his_last_ones(started):
    coordinator, memory, *_ = started
    _dream(coordinator, significance=0.7)
    assert memory.get_dream_quality() == pytest.approx(0.7)


def test_no_line_of_the_product_deletes_from_his_dream_memory():
    guilty = [str(p.relative_to(ROOT)) for p in (ROOT / "titan_hcl").rglob("*.py") if re.search(r"(DELETE\s+FROM|DROP\s+TABLE)[\s\"']+(IF EXISTS\s+)?(experiential_memory|distilled_wisdom)\b", p.read_text(), re.I)]
    assert not guilty
