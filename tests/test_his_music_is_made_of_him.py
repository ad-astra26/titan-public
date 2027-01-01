"""His music tells the last minutes he lived: one phrase for each, the last one is now. His ear hears each phrase
for itself (a to h).
"""
import asyncio
import sqlite3
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from titan_hcl.expressive import his_music
from titan_hcl.logic import his_ways
from titan_hcl.logic.agency.helpers.audio_generate import AudioGenerateHelper
from titan_hcl.logic.audio_perception import AudioPerception
from titan_hcl.modules import media_worker

RATE = 16000
MIDDLE = dict.fromkeys(his_music.LEVERS, 0.5)
HEARS = ["loud", "high", "key_x", "key_y", "bright_mode", "fast", "steady", "many", "low", "sharp", "changing", "silent", "unclear"]


def _moment(**levers) -> list[float]:
    return list({**MIDDLE, **levers}.values())


def _heard(*moments, seed=3) -> np.ndarray:
    return np.array(AudioPerception().listen(his_music.play(moments, seed, RATE), RATE))


def _one(name: str, **levers) -> float:
    """What his ear says about one phrase, over a few themes."""
    return float(np.mean([_heard(_moment(**levers), seed=s)[0][15 + HEARS.index(name)] for s in range(4)]))


@pytest.mark.parametrize("lever, hears", [("loud", "loud"), ("height", "high"), ("mode", "bright_mode"), ("crowd", "many"), ("colour", "sharp"), ("drum", "low")])
def test_what_moves_in_him_moves_what_he_hears(lever, hears):
    assert _one(hears, **{lever: 0.95}) > _one(hears, **{lever: 0.05}) + 0.05


def test_the_same_moment_is_the_same_music_and_another_state_is_not():
    a, again, other = (his_music.play([_moment(tempo=t)], 3, RATE) for t in (0.2, 0.2, 0.8))
    assert np.array_equal(a, again) and not np.array_equal(a, other)
    assert not np.array_equal(a, his_music.play([_moment(tempo=0.2)], 4, RATE)), "the theme comes from the moment itself"


def test_his_ear_finds_each_minute_in_the_piece():
    """Three minutes, quiet, loud, quiet: as one whole the piece would only be middling."""
    heard = _heard(_moment(loud=0.1), _moment(loud=0.9), _moment(loud=0.1))
    assert heard.shape == (3, 28) and heard.min() >= 0 and heard.max() <= 1
    loud = heard[:, 15]
    assert loud[1] > 2 * loud[0] and loud[1] > 2 * loud[2]


def test_one_key_holds_the_piece_together_and_he_ends_at_home():
    """The key is the one of this moment, whatever it was before."""
    assert np.array_equal(his_music.play([_moment(key=0.1), _moment(key=0.9)], 3, RATE), his_music.play([_moment(key=0.9), _moment(key=0.9)], 3, RATE))
    piece = his_music.play([_moment(key=0.0, drum=0.0, rub=0.0)] * 2, 3, RATE)
    end = piece[-3 * RATE:-RATE // 2]
    strongest = np.fft.rfftfreq(len(end), 1 / RATE)[np.abs(np.fft.rfft(end)).argmax()]
    assert (round(12 * np.log2(strongest / 440)) + 69) % 12 == 0, f"{strongest:.0f} Hz is not the C he began with"


def test_a_piece_has_no_click_and_never_overdrives():
    for levers in ([1.0] * 12, [0.0] * 12):
        piece = his_music.play([levers] * 3, 3, RATE)
        assert abs(piece).max() <= 1 and abs(piece[0]) < 0.01 and abs(piece[-1]) < 0.01
        assert len(piece) == 3 * his_music.PHRASE_S * RATE


# ── from his record and his living state ──

@pytest.fixture
def lived(titan_data_dir, monkeypatch):
    """Four hours of a life in which one thing rises and falls slowly, and a state of now."""
    now = time.time()
    minutes = [60.0 * (now // 60 - 240 + k) for k in range(240)]
    way = np.random.default_rng(1).normal(size=130)
    felt = {m: (0.5 + 0.1 * np.sin(k / 9) * way / abs(way).max()).astype("<f4") for k, m in enumerate(minutes)}
    with sqlite3.connect(titan_data_dir / "felt_record.db") as c:
        c.execute("CREATE TABLE record(minute REAL PRIMARY KEY, felt BLOB)")
        c.executemany("INSERT INTO record VALUES (?, ?)", [(m, f.tobytes()) for m, f in felt.items()])

    async def looks():
        return [felt[minutes[-1]]] * 3
    monkeypatch.setattr(his_ways, "how_he_stands_now", looks)
    return titan_data_dir, minutes


def _stood(minutes):
    return asyncio.run(his_ways.where_he_stood(minutes))


def test_the_minutes_before_now_come_from_his_record(lived):
    stood, _ = _stood(5)
    now, _ = asyncio.run(his_ways.where_he_stands())
    assert stood.shape == (5, his_ways.WAYS) and np.array_equal(stood[-1], now), "the last one is now, as a picture sees it"
    assert len({round(float(v), 3) for v in stood[:, 0]}) >= 4, "each minute stands somewhere else"


def test_minutes_he_did_not_live_are_not_in_the_music(lived):
    """After a stop, or in his first minutes, there are fewer phrases, not invented ones."""
    data, minutes = lived
    with sqlite3.connect(data / "felt_record.db") as c:
        c.execute("DELETE FROM record WHERE minute > ? AND minute < ?", (minutes[-60], minutes[-1]))
    assert len(_stood(8)[0]) == 2


def test_how_long_he_plays_is_his(tmp_path):
    helper = AudioGenerateHelper(output_dir=str(tmp_path), media_queue_dir=str(tmp_path / "queue"))
    assert [helper._how_long([level] * 45) for level in (0.0, 0.5, 1.0)] == [30, 75, 120]


@pytest.mark.parametrize("spirit, phrases", [(0.0, 2), (0.5, 5), (1.0, 8)])
def test_he_plays_one_phrase_for_each_minute_and_the_fuller_his_spirit_the_more(lived, tmp_path, spirit, phrases):
    data, _ = lived
    helper = AudioGenerateHelper(output_dir=str(tmp_path / "studio"), media_queue_dir=str(tmp_path / "queue"), sample_rate=RATE)
    done = asyncio.run(helper.execute({"trinity_snapshot": {"spirit": [spirit] * 45}}))
    assert done["success"], done["error"]
    with wave.open(done["file_path"]) as w:
        assert w.getnframes() == phrases * his_music.PHRASE_S * w.getframerate()
    assert (tmp_path / "queue" / Path(done["file_path"]).name).exists(), "he would not hear it"
    heard = media_worker._perceive_audio_15d(Path(done["file_path"]))
    assert len(heard["whole"]) == 28 * phrases and len(heard["flat_15d"]) == 15


def test_his_ear_keeps_the_loudness_of_a_file(tmp_path, monkeypatch):
    """The loader made every piece equally loud. What his mind is told of it, the fifteen, stays as it was."""
    seen = []
    for loud in (1.0, 0.2):
        with wave.open(str(tmp_path / f"{loud}.wav"), "w") as w:
            w.setparams((1, 2, RATE, 0, "NONE", ""))
            w.writeframes((his_music.play([_moment()], 3, RATE) * loud * 32767).astype("<i2").tobytes())
        monkeypatch.setattr(media_worker, "_audio_perception", None)      # one of the fifteen compares with the piece before
        seen.append(media_worker._perceive_audio_15d(tmp_path / f"{loud}.wav"))
    assert seen[0]["whole"][15] > 3 * seen[1]["whole"][15]
    assert seen[0]["flat_15d"] == pytest.approx(seen[1]["flat_15d"], abs=0.01)
