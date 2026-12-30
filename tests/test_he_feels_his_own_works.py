"""He feels his own works: when a picture or a piece of music is finished, his inner sight or inner hearing rises
and then fades in his own rhythm.
"""
import asyncio
import json
import queue
import re
import time
import types
from pathlib import Path

import msgpack
import pytest

from tests.test_he_makes_music_again import _asked, _fire, home, refs  # noqa: F401 (fixtures)
from tests.test_he_remembers_what_he_made import he  # noqa: F401 (fixture: the main process with the real agency and the real memory)
from titan_hcl.api.shm_reader_bank import ShmReaderBank
from titan_hcl.core.plugin import TitanHCL
from titan_hcl.logic.fresh_against_usual import FreshAgainstUsual
from titan_hcl.logic.inner_perception_state_publisher import InnerPerceptionStatePublisher
from titan_hcl.logic.mind_tensor import collect_mind_15d
from titan_hcl.modules import mind_worker

REPO = Path(__file__).resolve().parents[1]
MINUTE, DAY = 60.0, 86400.0


def _wakes(he):  # noqa: F811
    TitanHCL._start_inner_perception(he)
    he._inner_perception.stop()
    return he._inner_perception


def _senses(he, publisher) -> tuple[float, float]:  # noqa: F811
    """(inner hearing, inner sight), over the way of the product: slot, mind worker, formula. Around him it is dark
    and still.
    """
    publisher.publish(he._inner_perception)
    hearing, sight = mind_worker._hearing_and_sight(ShmReaderBank().read_inner_perception_state(), None, None)
    hearing["ambient"] = sight["ambient"] = 0.0
    mind = collect_mind_15d(current_5d=[0.5] * 5, audio_state=hearing, visual_state=sight)
    return mind[5], mind[7]


@pytest.mark.parametrize("drive, sense", [("MUSIC", 0), ("ART", 1)])
def test_a_finished_work_moves_the_sense_it_belongs_to(home, refs, he, drive, sense):  # noqa: F811
    _wakes(he)
    publisher = InnerPerceptionStatePublisher("T_FEELS")
    before = _senses(he, publisher)
    asyncio.run(TitanHCL._handle_outer_dispatch(he, _asked(refs, _fire(drive))[0]))
    after = _senses(he, publisher)
    assert before == (0.0, 0.0)
    assert after[sense] > 0.25 and after[1 - sense] == 0.0, after


def test_after_a_restart_he_feels_what_he_felt_before(home, refs, he):  # noqa: F811
    first = _wakes(he)
    asyncio.run(TitanHCL._handle_outer_dispatch(he, _asked(refs, _fire("ART"))[0]))
    again = _wakes(he)
    now = time.time()
    assert again is not first and again.pictures.felt_share(now) == pytest.approx(first.pictures.felt_share(now), abs=0.01)
    assert again.pictures.felt_share(now) > 0.5


def _a_life(gap: float, days: float, now: float) -> list:
    return [now - i * gap for i in range(int(days * DAY / gap), 0, -1)]


def test_what_he_feels_is_measured_against_his_own_usual():
    now = 1_800_000_000.0
    for gap in (6 * MINUTE, 60 * MINUTE):      # one who makes much and one who makes little
        him = FreshAgainstUsual(_a_life(gap, 3, now))
        usual = him.felt_share(now)
        him.happened(now)
        one_more = him.felt_share(now)
        assert him.felt_share(now + gap) < one_more and him.felt_share(now + 12 * gap) < 0.01
        for i in range(5):
            him.happened(now + i)
        rich = him.felt_share(now + 5)
        assert 0.3 < usual < 0.55 < one_more < rich < 1.0, (gap, usual, one_more, rich)


def test_a_first_work_is_felt_and_no_work_is_nothing():
    now = 1_800_000_000.0
    him = FreshAgainstUsual()
    assert him.felt_share(now) == 0.0
    him.happened(now)
    assert him.felt_share(now) > 0.95
    assert FreshAgainstUsual([now] * 8).felt_share(now) > 0.95      # many in the same moment: no gap to go by


def test_the_program_that_makes_his_mind_reads_the_same_name():
    """Python hands the state on, Rust computes his mind from it; a name only one of them knows is silently a zero."""
    hearing, _ = mind_worker._hearing_and_sight({"audio_state": {"felt_share": 0.7}}, None, None)
    assert msgpack.unpackb(msgpack.packb(hearing)) == {"felt_share": 0.7, "ambient": 0.5}
    rust = (REPO / "titan-rust/crates/titan-inner-mind-rs/src/tick_loop.rs").read_text()
    read = set(re.findall(r'field_or_default\(Some\((?:a|v)\), "(\w+)"', rust))
    assert read == set(hearing)


def test_a_renewed_mind_begins_with_what_he_feels_not_with_nothing(tmp_path, monkeypatch):
    """The senses are written 23 times a second from the start on; what they are made of was read for the first time
    only later.
    """
    works = types.SimpleNamespace(get_stats=lambda: {"audio_state": {"felt_share": 0.8}, "visual_state": {"felt_share": 0.6}, "ambient_change": 0.1})
    InnerPerceptionStatePublisher("T_FEELS").publish(works)

    class Seen(Exception):
        pass

    def at_the_start(*_a, plugin_cache=None, **_k):
        raise Seen(json.dumps(plugin_cache.get("inner_perception_stats")))
    monkeypatch.setenv("TITAN_ID", "T_FEELS")
    monkeypatch.setenv("TITAN_KERNEL_TITAN_ID", "T_FEELS")
    monkeypatch.setattr(mind_worker, "_start_fast_path", at_the_start)
    monkeypatch.setattr(mind_worker.logger, "warning", lambda said, *a: (_ for _ in ()).throw(a[0]) if a and isinstance(a[0], Seen) else None)
    with pytest.raises(Seen) as seen:
        mind_worker.mind_worker_main(queue.Queue(), queue.Queue(), "mind", {"data_dir": str(tmp_path)})
    assert json.loads(str(seen.value))["audio_state"]["felt_share"] == pytest.approx(0.8)
