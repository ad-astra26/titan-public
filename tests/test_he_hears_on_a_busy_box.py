"""His ear must not start a thread for every small step."""
import wave

import numpy as np
import pytest

from titan_hcl.logic.audio_perception import AudioPerception
from titan_hcl.modules import media_worker

RATE = 16000


def _sounds():
    t = np.arange(RATE * 3) / RATE
    noise = np.random.default_rng(3).standard_normal(len(t))
    return {"a tone": np.sin(2 * np.pi * 220 * t), "a chord in noise": np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 330 * t) + 0.5 * noise, "noise": noise,
            "half a second": np.sin(2 * np.pi * 220 * t[:RATE // 2]), "silence": np.zeros(RATE)}


@pytest.mark.parametrize("name", list(_sounds()))
def test_what_he_hears_is_the_same_as_before(name):
    window = _sounds()[name][:RATE]
    # What `np.correlate` gives, for the lags that count, one plain sum each: on a busy box the call itself took minutes here too.
    direct = [np.sum(window[lag:] * window[:len(window) - lag]) for lag in (0, *range(RATE // 2000, min(len(window) - 1, RATE // 50) + 1))]
    before = min(1.0, max(0.0, max(direct[1:]) / (direct[0] + 1e-10)))
    assert AudioPerception._harmonic_ratio(_sounds()[name], RATE) == pytest.approx(before, abs=1e-9)


def test_he_hears_a_piece_without_one_product_for_every_lag(tmp_path, monkeypatch):
    piece = tmp_path / "piece.wav"
    with wave.open(str(piece), "wb") as out:
        out.setnchannels(1), out.setsampwidth(2), out.setframerate(RATE)
        out.writeframes((_sounds()["a chord in noise"] * 8000).astype(np.int16).tobytes())

    def refused(*_, **__):
        raise AssertionError("one product through the maths library for every lag")
    for name in ("correlate", "convolve"):
        monkeypatch.setattr(np, name, refused)
    assert media_worker._digest_audio(piece), "he heard nothing"
    assert media_worker._perceive_audio_15d(piece), "he heard nothing in detail"
