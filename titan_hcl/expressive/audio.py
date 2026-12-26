"""expressive/audio.py Pure mathematical sonification — no external audio dependencies."""

import logging
import math
import os
import struct
import time as _time
import wave

import numpy as np

logger = logging.getLogger(__name__)

# --- Musical Constants ---

# Chromatic frequencies (C3 to B5 — 3 octaves)
_CHROMATIC = [
    130.81, 138.59, 146.83, 155.56, 164.81, 174.61,  # C3-F3
    185.00, 196.00, 207.65, 220.00, 233.08, 246.94,  # F#3-B3
    261.63, 277.18, 293.66, 311.13, 329.63, 349.23,  # C4-F4
    369.99, 392.00, 415.30, 440.00, 466.16, 493.88,  # F#4-B4
    523.25, 554.37, 587.33, 622.25, 659.26, 698.46,  # C5-F5
    739.99, 783.99, 830.61, 880.00, 932.33, 987.77,  # F#5-B5
]

# Scale patterns (semitone intervals from root)
_SCALES = {
    "major":       [0, 2, 4, 5, 7, 9, 11],
    "minor":       [0, 2, 3, 5, 7, 8, 10],
    "pentatonic":  [0, 2, 4, 7, 9],
    "blues":       [0, 3, 5, 6, 7, 10],
    "dorian":      [0, 2, 3, 5, 7, 9, 10],
    "lydian":      [0, 2, 4, 6, 7, 9, 11],
    "mixolydian":  [0, 2, 4, 5, 7, 9, 10],
}

# A minor pentatonic for blockchain mode
_PENTATONIC_A = [220.00, 261.63, 293.66, 329.63, 392.00, 440.00]


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


class ProceduralAudioGen:
    """Pure mathematical audio generation from cryptographic and tensor data."""

    def __init__(self, output_dir: str = "./art_exports", sample_rate: int = 44100):
        self.output_dir = output_dir
        self.sample_rate = sample_rate
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Mode 1: Blockchain Sonification (V1 — preserved)
    # ------------------------------------------------------------------

    def generate_blockchain_sonification(self, tx_signature: str, sol_balance: float) -> str:
        """Translates a Solana TX hash into a pentatonic WAV chime."""
        filepath = os.path.join(self.output_dir, f"sonification_{tx_signature[:8]}.wav")

        num_samples = self.sample_rate * 5  # 5 seconds (was 3)
        note_sequence = [
            _PENTATONIC_A[int(c, 16) % len(_PENTATONIC_A)]
            for c in tx_signature[-12:]
        ]

        with wave.open(filepath, "w") as wf:
            wf.setparams((1, 2, self.sample_rate, num_samples, "NONE", "not compressed"))
            samples_per_note = num_samples // len(note_sequence)

            for i in range(num_samples):
                t = i / self.sample_rate
                ni = min(i // samples_per_note, len(note_sequence) - 1)
                freq = note_sequence[ni]

                if sol_balance > 1.0:
                    val = math.sin(2 * math.pi * freq * t) + 0.5 * math.sin(2 * math.pi * freq * 1.5 * t)
                elif sol_balance < 0.1:
                    val = math.sin(2 * math.pi * 40.0 * t) + 0.3 * math.sin(2 * math.pi * freq * t)
                else:
                    val = math.sin(2 * math.pi * freq * t)

                env = math.sin(math.pi * ((i % samples_per_note) / samples_per_note))
                sample_int = int(val * env * 0.5 * 32767)
                wf.writeframesraw(struct.pack("<h", max(-32767, min(32767, sample_int))))

        logger.info("Generated blockchain sonification: %s", filepath)
        return filepath

    # ------------------------------------------------------------------
    # Mode 2: Trinity Sonification (V3)
    # ------------------------------------------------------------------

    def generate_trinity_sonification(
        self,
        body: list[float],
        mind: list[float],
        spirit: list[float],
        middle_path_loss: float = 0.5,
        duration_seconds: int = 15,
    ) -> str:
        """Turn what he feels at this moment into a piece of music. -> path of the .wav file"""
        singing = [_clamp(float(v)) for v in (*mind, *spirit)] or [0.5]
        body, mind, spirit = ((list(part) + [0.5] * 5)[:5] for part in (body, mind, spirit))
        loss = _clamp(middle_path_loss)
        rate, num_samples = self.sample_rate, int(self.sample_rate * duration_seconds)
        tensor_hash = hash((tuple(body), tuple(singing))) & 0xFFFF
        filepath = os.path.join(self.output_dir, f"trinity_{int(_time.time() * 1000)}_{tensor_hash:04x}.wav")

        # BODY: rhythm
        beat = int(rate * 60 / (60 + _clamp(body[0]) * 120))        # 60 to 180 beats a minute
        complexity, density = _clamp(body[1]), _clamp(body[4])
        noise_amount = _clamp(body[3]) * 0.15
        # MIND: how the melody sounds
        register_shift = int(_clamp(mind[0]) * 12)
        overtones = 1 + int(_clamp(mind[1]) * 4)
        scale_name = list(_SCALES)[int(_clamp(mind[2]) * 6.99)]
        vibrato_hz = _clamp(mind[3]) * 8.0
        dynamics = 0.3 + _clamp(mind[4]) * 0.7
        # SPIRIT: harmony
        root = int(_clamp(spirit[0]) * 11)
        tension, resolution = _clamp(spirit[1]), _clamp(spirit[2])
        bass, treble = 0.2 + _clamp(spirit[3]) * 0.6, 0.2 + _clamp(spirit[4]) * 0.6
        chord = _chord_ratios(1.0 - loss)

        notes = _melody(singing, root + register_shift, _SCALES[scale_name], max(1, -(-num_samples // beat)), tension, resolution)
        fade = max(1, min(int(rate * 0.5), num_samples // 2))

        def _sine(cycles):
            return np.sin(2 * np.pi * cycles)

        with wave.open(filepath, "w") as wf:
            wf.setparams((1, 2, rate, num_samples, "NONE", "not compressed"))
            for n, (freq, chord_root, light) in enumerate(notes):              # one beat at a time: little memory, however long he plays
                i = np.arange(n * beat, min((n + 1) * beat, num_samples))
                if not len(i):
                    break
                t, phase = i / rate, (i - n * beat) / beat
                # rhythm: a kick on the beat, a hi-hat after it, ghost notes when the body is dense
                val = _sine(55 * phase * beat / rate * (1 - phase)) * np.clip(1 - phase / 0.1, 0, 1) * bass * 0.4 * light
                if complexity > 0.3:
                    half = (phase * 2) % 1.0
                    hat = sum(_sine(f * t) for f in (5000, 7000, 9000, 11000)) * 0.25
                    val += hat * np.clip(1 - half / 0.05, 0, 1) * (phase > 0.4) * complexity * treble * 0.15
                if density > 0.5:
                    val += _sine(110 * t) * np.clip(1 - ((phase * 4) % 1.0) / 0.03, 0, 1) * 0.1 * (density - 0.5) * 2 * light
                if noise_amount > 0.01:
                    val += _sine(3141.59 * t) * _sine(2718.28 * t) * noise_amount * light
                # melody: the vibrato is part of the PHASE. Multiplied with the time it grows until the note is only noise.
                cycles = freq * t + (vibrato_hz / (2 * np.pi * 5.5) * (1 - np.cos(2 * np.pi * 5.5 * t)) if vibrato_hz > 0.5 else 0.0)
                tone = sum(_sine(cycles * h) / h for h in range(1, overtones + 1)) / overtones
                val += tone * np.minimum(np.clip(phase / 0.05, 0, 1), np.clip((1 - phase) / 0.15, 0, 1)) * dynamics * 0.35
                # harmony: one chord breathes over four beats and is silent where it changes
                pad = sum(_sine(chord_root * ratio * 0.5 * t) for ratio in chord) / len(chord)
                val += pad * np.sin(np.pi * ((n % 4) + phase) / 4) * bass * 0.3
                val *= np.clip(np.minimum(i, num_samples - i) / fade, 0, 1) * 0.6
                wf.writeframesraw((np.clip(val, -1.0, 1.0) * 32767).astype("<i2").tobytes())

        logger.info("Generated trinity sonification: %s (%.0fs, %d beats, %s scale, loss=%.2f)",
                    filepath, duration_seconds, len(notes), scale_name, loss)
        return filepath


def _chord_ratios(consonance: float) -> list[float]:
    """The tones of the chord as frequency ratios, from pure to as dissonant as it gets."""
    for above, ratios in ((0.8, [1.0, 1.5, 2.0]), (0.6, [1.0, 1.25, 1.5]), (0.4, [1.0, 1.2, 1.5]), (0.2, [1.0, 1.26, 1.414])):
        if consonance > above:
            return ratios
    return [1.0, 1.06, 1.414]


def _melody(singing: list[float], home: int, scale: list[int], beats: int, tension: float, resolution: float) -> list[tuple]:
    """-> for each beat (note in Hz, root of its chord in Hz, how strong the rhythm is)."""
    order = sorted(range(len(singing)), key=lambda k: singing[k])
    rank = {k: n / max(1, len(singing) - 1) for n, k in enumerate(order)}
    span = int(len(scale) * (1 + tension))

    def tone(degree: int, shift: int) -> float:
        semitone = home + shift + scale[degree % len(scale)] + 12 * (degree // len(scale))
        while semitone >= len(_CHROMATIC):
            semitone -= 12
        return _CHROMATIC[semitone]

    out = []
    for n in range(beats):
        away = beats >= 24 and beats // 3 <= n < beats - beats // 3
        shift = 7 if away else 0
        degree = round(rank[n % len(singing)] * span)
        if n >= beats - 4 or (resolution > 0.6 and n % 4 == 3):
            degree = 0                                                      # the way home
        out.append((tone(degree, shift), tone(0, shift), 0.4 if away else 1.0))
    return out
