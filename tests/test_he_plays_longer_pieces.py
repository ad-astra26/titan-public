"""A longer piece stays music: the last bar is as clear as the first, the theme is made of everything he feels,
and the length is his.
"""
import wave

import numpy as np
import pytest

from titan_hcl.expressive import audio
from titan_hcl.logic.agency.helpers.audio_generate import AudioGenerateHelper

CALM = dict(body=[0.3, 0.2, 0.5, 0.0, 0.2], middle_path_loss=0.1)


def _sound(path) -> np.ndarray:
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32767


def _brightness(samples, rate) -> float:
    power = np.abs(np.fft.rfft(samples)) ** 2
    return float((np.fft.rfftfreq(len(samples), 1 / rate) * power).sum() / power.sum())


def test_the_last_bars_are_as_clear_as_the_first(tmp_path):
    """The vibrato was multiplied with the time: after a minute one note swept over thousands of hertz."""
    rate = 16000
    path = audio.ProceduralAudioGen(str(tmp_path), rate).generate_trinity_sonification(
        mind=[0.2, 0.3, 0.3, 1.0, 0.8] + [0.5] * 10, spirit=[0.3] * 45, duration_seconds=90, **CALM)
    sound = _sound(path)
    first, last = _brightness(sound[rate:11 * rate], rate), _brightness(sound[-11 * rate:-rate], rate)
    assert last < 1.5 * first, f"brightness {first:.0f} Hz at the start, {last:.0f} Hz at the end"


@pytest.mark.parametrize("which", [14, 59])
def test_every_value_he_feels_is_in_the_music(tmp_path, which):
    """The last value of his mind and the last of his spirit: only five of each were ever used."""
    felt = [((k * 37) % 61) / 61 for k in range(60)]
    other = list(felt)
    other[which] = 1.0 if felt[which] < 0.5 else 0.0
    generator = audio.ProceduralAudioGen(str(tmp_path), 8000)
    one, two = (_sound(generator.generate_trinity_sonification(mind=v[:15], spirit=v[15:], duration_seconds=60, **CALM)) for v in (felt, other))
    assert not np.array_equal(one, two)


def test_a_piece_leaves_home_and_comes_back():
    bars = audio._melody([k / 60 for k in range(60)], 0, audio._SCALES["major"], 90, 0.5, 0.2)
    home, away = bars[0][1], bars[45][1]
    assert away / home == pytest.approx(1.5, abs=0.01), "the middle part is a fifth away"
    assert bars[45][2] < bars[0][2] and bars[-1][:2] == (home, home), "and he ends at home"


def test_the_chord_changes_where_it_is_silent(tmp_path):
    """No click at the bar line: the sound bends there no more sharply than anywhere else."""
    rate, felt = 16000, [((k * 37) % 61) / 61 for k in range(60)]
    path = audio.ProceduralAudioGen(str(tmp_path), rate).generate_trinity_sonification(
        mind=[0.1, 0.0, 0.3, 0.0, 0.0] + felt[5:15], spirit=[0.2, 0.9, 0.2, 1.0, 0.2] + felt[20:], duration_seconds=60, **CALM)
    bend = np.abs(np.diff(_sound(path), 2))
    bar = 4 * int(rate * 60 / (60 + 0.3 * 120))
    at_the_line = [bend[line - 3:line + 2].max() for line in range(bar, len(bend) - bar, bar)]
    between = [bend[line + bar // 8:line + bar // 5].max() for line in range(bar, len(bend) - bar, bar)]
    assert max(at_the_line) < 1.5 * max(between), f"{max(at_the_line):.4f} at a bar line, {max(between):.4f} inside"


def test_how_long_he_plays_is_his(tmp_path):
    helper = AudioGenerateHelper(output_dir=str(tmp_path), media_queue_dir=str(tmp_path / "queue"))
    assert [helper._how_long([level] * 45) for level in (0.0, 0.5, 1.0)] == [30, 75, 120]
