"""His music: the last minutes he lived, one phrase for each, and the last phrase is now., richer music."""
from __future__ import annotations

import numpy as np

from titan_hcl.logic.audio_perception import PHRASE_S

LEVERS = ("tempo", "key", "mode", "height", "loud", "crowd", "length", "leap", "colour", "order", "rub", "drum")
MODES = ((0, 1, 3, 5, 7, 8, 10), (0, 2, 3, 5, 7, 8, 10), (0, 2, 3, 5, 7, 9, 10), (0, 2, 4, 5, 7, 9, 10), (0, 2, 4, 5, 7, 9, 11), (0, 2, 4, 6, 7, 9, 11))  # dark to bright
NOTES_IN_A_BEAT = (0.5, 1, 1, 2, 2, 3, 4)
OVERTONES = np.arange(1, 9)
A_FIFTH = 7


def _theme(seed: int) -> tuple[np.ndarray, np.ndarray, tuple]:
    """What stays the same in all phrases: which way each note goes, how readily it leaps, and the chords."""
    chance = np.random.default_rng(seed)
    return chance.choice([-1, 1], 15), -np.log(1 - chance.random(15)), (0, *(int(c) for c in chance.choice([3, 4, 5], 2)), 0)


def _phrase(p: dict, theme: tuple, chance: np.random.Generator, rate: int, away: int, home_again: bool) -> np.ndarray:
    ways, readiness, chords = theme
    bars = 3 + round(7 * p["tempo"])                        # 48 to 160 beats a minute
    beat, out = PHRASE_S / bars / 4, np.zeros(PHRASE_S * rate)
    mode, root = MODES[min(5, int(6 * p["mode"]))], 36 + round(11 * p["key"]) + away
    high = root + 12 * (1 + round(2 * p["height"]))
    loud = OVERTONES ** -(3 - 2.2 * p["colour"])
    loud /= loud.sum()

    def tone(at: float, long: float, degree: int, base: int, strong: float, soft: float = 0.02, rub: int = 0) -> None:
        a = int(at * rate)
        t = np.arange(min(int(long * rate), len(out) - a)) / rate
        if len(t) < rate // 500:
            return
        pitch = 440 * 2 ** ((base + mode[degree % 7] + 12 * (degree // 7) + rub - 69) / 12)
        shape = np.minimum(np.minimum(t / soft, 1), (len(t) / rate - t) / max(0.03, long * 0.3)).clip(0, 1)
        out[a:a + len(t)] += strong * shape * sum(v * np.sin(2 * np.pi * pitch * h * t) for h, v in zip(OVERTONES, loud) if pitch * h < rate / 2)

    # The theme: sixteen notes, going the same ways in every phrase, and the further the more he leaps
    notes = [0]
    for way, ready in zip(ways, readiness):
        notes.append(int(np.clip(notes[-1] + way * (1 + int(ready * 3.5 * p["leap"])), -5, 9)))
    step = beat / NOTES_IN_A_BEAT[min(6, int(7 * p["crowd"]))]
    at, k, sings_until = 0.0, 0, PHRASE_S - (4 * beat if home_again else 0.2)
    while at < sings_until:
        tone(at, step * (0.25 + 1.1 * p["length"]), notes[k % 16], high, 0.5)
        k, at = k + 1, at + step * (1 + (1 - p["order"]) * chance.choice([-0.5, 0, 0, 0.5]))
    if home_again:
        tone(PHRASE_S - 4 * beat, 4 * beat, 0, high, 0.5)
    # The chords: one in a bar; what rubs is a half tone beside the root
    for bar in range(bars):
        chord = 0 if home_again and bar == bars - 1 else chords[bar % 4]
        for third, strong in ((0, 0.35), (2, 0.2), (4, 0.2)):
            tone(bar * 4 * beat, 4 * beat, chord + third, root + 12, strong, 0.3)
        if p["rub"] > 0.15 and not (home_again and bar == bars - 1):
            tone(bar * 4 * beat, 4 * beat, chord, root + 12, 0.32 * p["rub"], 0.3, rub=1)
    # The drum: a deep one on each beat, a light one between
    for n in range(bars * 4 - (3 if home_again else 0)):
        for at, long, strong in ((n * beat, 0.12, 1.3), ((n + 0.5) * beat, 0.05, 0.5)):
            a = int(at * rate)
            t = np.arange(min(int(long * rate), len(out) - a)) / rate
            hit = np.exp(-t * 35) * np.sin(2 * np.pi * (50 + 60 * np.exp(-t * 40)) * t) if long > 0.1 else np.exp(-t * 90) * chance.normal(size=len(t))
            out[a:a + len(t)] += strong * p["drum"] * hit
    return np.tanh(out * 0.8) * (0.12 + 0.8 * p["loud"])


def play(moments, seed: int, rate: int) -> np.ndarray:
    """-> the piece, -1 to 1. moments: for each minute his twelve levers, this moment last. A piece of three phrases
    or more goes a fifth away and comes home.
    """
    levers = [dict(zip(LEVERS, (float(v) for v in m), strict=True)) for m in moments]
    theme, many = _theme(seed), len(levers)
    piece = np.concatenate([
        _phrase({**p, "key": levers[-1]["key"]}, theme, np.random.default_rng([seed, n]), rate,
                A_FIFTH if many >= 3 and many // 3 <= n < many - many // 3 else 0, n == many - 1)
        for n, p in enumerate(levers)])
    fade = rate // 2
    piece[:fade] *= np.linspace(0, 1, fade)
    piece[-fade:] *= np.linspace(1, 0, fade)
    return piece
