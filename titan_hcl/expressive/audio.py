"""expressive/audio.py Pure mathematical sonification — no external audio dependencies."""

import hashlib
import logging
import math
import os
import struct
import wave

import numpy as np

from titan_hcl.expressive.his_music import LEVERS, play

logger = logging.getLogger(__name__)

# --- Musical Constants ---

# A minor pentatonic for blockchain mode
_PENTATONIC_A = [220.00, 261.63, 293.66, 329.63, 392.00, 440.00]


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
    # Mode 2: what he lived (richer music)
    # ------------------------------------------------------------------

    def play_what_he_lived(self, moments, details: bytes) -> str:
        """His last minutes as a piece of music, one phrase for each. -> path of the .wav file"""
        mark = hashlib.sha256(details + np.asarray(moments, "<f8").tobytes()).hexdigest()
        filepath = os.path.join(self.output_dir, f"felt_music_{mark[:16]}.wav")
        piece = play(moments, int(mark, 16), self.sample_rate)
        with wave.open(filepath, "w") as wf:
            wf.setparams((1, 2, self.sample_rate, len(piece), "NONE", "not compressed"))
            wf.writeframes((piece * 32767).astype("<i2").tobytes())
        logger.info("Played what he lived: %s (%d minutes; now %s)", filepath, len(moments), " ".join(f"{k}={v:.2f}" for k, v in zip(LEVERS, moments[-1])))
        return filepath
