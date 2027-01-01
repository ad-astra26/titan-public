"""Tests for expressive/audio.py — ProceduralAudioGen core engine."""
import os
import wave



class TestBlockchainSonification:
    """V1 blockchain sonification (preserved behavior)."""

    def test_generates_wav(self, tmp_path):
        from titan_hcl.expressive.audio import ProceduralAudioGen
        gen = ProceduralAudioGen(output_dir=str(tmp_path))
        path = gen.generate_blockchain_sonification(
            tx_signature="abcdef1234567890abcdef1234567890abcdef1234567890abcdef1234567890",
            sol_balance=2.0,
        )
        assert os.path.exists(path)
        assert path.endswith(".wav")

        # Verify WAV structure
        with wave.open(path, "r") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 44100
            # 5 seconds — the product lengthened the chime from 3 ("5 seconds (was 3)" in the generator).
            assert wf.getnframes() == 44100 * 5
            # ...and the header is honest: that many frames are really in the file.
            assert len(wf.readframes(wf.getnframes())) == 44100 * 5 * 2

    def test_low_energy_drone(self, tmp_path):
        from titan_hcl.expressive.audio import ProceduralAudioGen
        gen = ProceduralAudioGen(output_dir=str(tmp_path))
        path = gen.generate_blockchain_sonification(
            tx_signature="0" * 64,
            sol_balance=0.01,  # starvation mode
        )
        assert os.path.exists(path)

    def test_high_energy_harmonics(self, tmp_path):
        from titan_hcl.expressive.audio import ProceduralAudioGen
        gen = ProceduralAudioGen(output_dir=str(tmp_path))
        path = gen.generate_blockchain_sonification(
            tx_signature="f" * 64,
            sol_balance=10.0,  # high energy
        )
        assert os.path.exists(path)
