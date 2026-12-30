"""Each work of his stands in his memory: which file, from which drive, how strong the wish was, and what he
felt.
"""
import asyncio
import json
import sqlite3
import types

import pytest

from tests.test_he_makes_music_again import _asked, _Bus, _feels, _fire, home, refs  # noqa: F401 (fixtures)
from titan_hcl import bus
from titan_hcl.api.shm_reader_bank import ShmReaderBank
from titan_hcl.core.plugin import TitanHCL
from titan_hcl.logic.agency.helpers.art_generate import ArtGenerateHelper
from titan_hcl.logic.agency.helpers.audio_generate import AudioGenerateHelper
from titan_hcl.logic.agency.module import AgencyModule
from titan_hcl.logic.agency.registry import HelperRegistry
from titan_hcl.logic.inner_memory import InnerMemoryStore


@pytest.fixture
def he(home):  # noqa: F811
    """The main process with the real agency and the real memory; only its other workers are missing."""
    registry = HelperRegistry()
    registry.register(AudioGenerateHelper(output_dir=str(home / "data/studio_exports"), max_duration=30, sample_rate=2000,
                                          media_queue_dir=str(home / "data/media_queue")))
    registry.register(ArtGenerateHelper(output_dir=str(home / "data/studio_exports")))
    main = types.SimpleNamespace(_shm_reader_bank=ShmReaderBank(), _agency=AgencyModule(registry=registry), _agency_assessment=None, bus=_Bus(),
                                 _proxies={}, _inner_memory=InnerMemoryStore(str(home / "data/inner_memory.db")),
                                 _expression_translator=None, _feedback_router=None, _observatory_db=None, _interface_advisor_reader=None, _inner_perception=None)
    main._write_down_work = types.MethodType(TitanHCL._write_down_work, main)
    main._his_memory_of_works = types.MethodType(TitanHCL._his_memory_of_works, main)
    _feels(home, 0.2, 0.3, 0.4)
    return main


def _remembered(home):  # noqa: F811
    with sqlite3.connect(home / "data/inner_memory.db") as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute("SELECT * FROM creative_works ORDER BY id")]


@pytest.mark.parametrize("drive, kind", [("MUSIC", "audio"), ("ART", "art")])
def test_a_work_from_his_own_drive_is_remembered(home, refs, he, drive, kind):  # noqa: F811
    asyncio.run(TitanHCL._handle_outer_dispatch(he, _asked(refs, _fire(drive))[0]))
    work, = _remembered(home)
    assert (work["work_type"], work["triggering_program"]) == (kind, drive)
    assert (home / work["file_path"]).is_file(), work["file_path"]
    assert work["hormone_level_at_creation"] == pytest.approx(0.8)
    felt = json.loads(work["trinity_snapshot"])
    assert [len(felt[p]) for p in ("body", "mind", "spirit")] == [5, 15, 45] and felt["spirit"][0] == pytest.approx(0.4)
    assert work["assessment_score"] is None, "nobody gave it a mark, and that is not a bad mark"


def test_a_work_from_an_impulse_has_its_file_too(home, he):  # noqa: F811
    async def chosen(posture, *_, **__):
        return {"helper": "art_generate", "params": {}, "reasoning": "test"}
    he._agency._select_helper = chosen

    async def mark(result):
        return {"score": 0.9, "reflection": "", "enrichment": {}, "mood_delta": 0.0, "threshold_direction": "hold"}
    he._agency_assessment = types.SimpleNamespace(assess=mark)
    asyncio.run(TitanHCL._handle_impulse(he, {"type": bus.IMPULSE, "src": "ns", "payload": {
        "impulse_id": 7, "posture": "create", "triggering_program": "CREATIVITY", "urgency": 0.6, "trinity_snapshot": {"body": [0.5] * 5, "mind": [0.5] * 5, "spirit": [0.5] * 5}}}))
    work, = _remembered(home)
    assert (home / work["file_path"]).is_file() and work["assessment_score"] == pytest.approx(0.9)
    assert work["posture"] == "create" and json.loads(work["trinity_snapshot"])["body"] == [0.5] * 5


def test_a_work_without_a_mark_can_be_recalled_in_a_chat(home, refs, he):  # noqa: F811
    from titan_hcl.logic.verified_context_builder import StoreRouter
    asyncio.run(TitanHCL._handle_outer_dispatch(he, _asked(refs, _fire("MUSIC"))[0]))
    builder = types.SimpleNamespace(_time_filter=lambda *_: ("", []), _connect=lambda _: _rows(home))
    said, = StoreRouter._query_creative_works(builder, None, 5)
    assert "MUSIC" in said["content"] and ".wav" in said["content"] and "score" not in said["content"]


def _rows(home):  # noqa: F811
    con = sqlite3.connect(home / "data/inner_memory.db")
    con.row_factory = sqlite3.Row
    return con
