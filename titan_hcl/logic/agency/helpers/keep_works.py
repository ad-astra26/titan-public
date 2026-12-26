"""Pictures are small and stay as they are; of his music the last pieces stay large, and an older one becomes a
small file: a twelfth of the size, 35 dB above its error, playable in every browser. A piece is never without
a file.
"""
import logging
import os
import subprocess
import threading
import wave

logger = logging.getLogger(__name__)

LARGE_SOUNDS = 150      # about 5 MB a minute each
_AT_ONCE = 3            # after one new piece; so a long backlog is packed bit by bit
_packing = threading.Lock()


def pack_older_sounds(folder: str) -> int:
    """How many older pieces became small. Never raises: he goes on playing when his archive cannot be packed."""
    if not _packing.acquire(blocking=False):
        return 0
    try:
        sounds = sorted((e.stat().st_mtime, e.path) for e in os.scandir(folder) if e.name.endswith(".wav"))
        return sum(_pack(path, made) for made, path in sounds[:max(0, len(sounds) - LARGE_SOUNDS)][:_AT_ONCE])
    except OSError as e:
        logger.warning("[KeepWorks] older music could not be packed: %s", e)
        return 0
    finally:
        _packing.release()


def _pack(large: str, made: float) -> bool:
    small, part = large[:-4] + ".mp3", large[:-4] + ".mp3.part"
    try:
        with wave.open(large) as w:
            seconds = w.getnframes() / w.getframerate()
        subprocess.run(["nice", "ffmpeg", "-v", "error", "-y", "-i", large, "-c:a", "libmp3lame", "-q:a", "4", "-f", "mp3", part],
                       check=True, capture_output=True, timeout=120)
        got = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", part],
                             check=True, capture_output=True, text=True, timeout=30).stdout
        if abs(float(got) - seconds) > 0.5:
            raise ValueError(f"{float(got):.1f} s of {seconds:.1f} s")
        os.utime(part, (made, made))
        os.replace(part, small)
        os.unlink(large)
        return True
    except (OSError, ValueError, EOFError, wave.Error, subprocess.SubprocessError) as e:
        logger.warning("[KeepWorks] %s stays large: %s", os.path.basename(large), e)
        if os.path.exists(part):
            os.unlink(part)
        return False
