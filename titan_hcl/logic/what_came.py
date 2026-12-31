"""What came of it: a work he made himself, or one that somebody brought him, seen by his eye or heard by his
ear.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from titan_hcl import bus
from titan_hcl.core.shadow_data_dir import resolve_data_path
from titan_hcl.logic.felt_record import whose_wish
from titan_hcl.modules.media_worker import AUDIO_EXTS, IMAGE_EXTS, _perceive_audio_15d, _perceive_image_30d

HIMSELF = "himself"
FOLDER = "brought"              # the works of others, in his data folder; never among his own


def kind_of(ending: str) -> Optional[str]:
    return "picture" if ending in IMAGE_EXTS else "sound" if ending in AUDIO_EXTS else None


def keep(work: bytes, ending: str, who: str, at: float) -> str:
    """The work of somebody else, kept. Returns its place inside his data folder."""
    name = f"{FOLDER}/{int(at * 1000)}_{re.sub('[^A-Za-z0-9_-]+', '', who) or 'somebody'}{ending}"
    place = Path(resolve_data_path(name))
    place.parent.mkdir(exist_ok=True)
    place.write_bytes(work)
    return name


def observe(msg: dict) -> Optional[dict]:
    """What is written down of an act of his that made something, or of a work that was brought. None: nothing to see
    or hear.
    """
    it = msg.get("payload") or {}
    if msg.get("type") == bus.ACTION_RESULT:
        if not (it.get("success") and it.get("work")):
            return None
        wish, drive = whose_wish(it)
        path, answer = Path(it["work"]), {"who": HIMSELF, "file": it["work"], "drive": drive, "wish": wish}
    else:
        path, answer = Path(resolve_data_path(it["file"])), {k: it.get(k) for k in ("who", "file", "drive", "wish", "to_work")}
    kind = kind_of(path.suffix.lower())
    if kind is None:
        return None
    seen = (_perceive_image_30d if kind == "picture" else _perceive_audio_15d)(path) or {}
    return {**answer, "at": it["ts"], "kind": kind, "measured": seen.get("whole", seen.get("flat_15d"))}
