"""What came of it: a work he made himself, or one that somebody brought him, seen by his eye or heard by his
ear.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

import numpy as np

from titan_hcl import bus
from titan_hcl.core.shadow_data_dir import resolve_data_path
from titan_hcl.logic.felt_lately import _rows
from titan_hcl.logic.felt_record import whose_wish
from titan_hcl.logic.fresh_against_usual import FEW, USUAL_GAP_FROM_S
from titan_hcl.logic.spatial_perception import WHOLE
from titan_hcl.modules.media_worker import AUDIO_EXTS, IMAGE_EXTS, _perceive_audio_15d, _perceive_image_30d

HIMSELF = "himself"
FOLDER = "brought"              # the works of others, in his data folder; never among his own
_WHOLE = WHOLE * 4
# What his eye can say of a picture in plain words: the places of its values (`spatial_perception`), the word for more and the word for less. Places that mean
# nearly the same stand together. Left out: what depends on the picture he looked at before, what is made of the others, and "beauty", which would be a mark.
_IN_WORDS = (
    ((0,), "more shades of colour", "fewer shades of colour"), ((1, 3, 38, 39, 40), "finer and more broken up", "smoother and broader"),
    ((2,), "left and right more alike", "left and right less alike"), ((5,), "more separate pieces", "fewer separate pieces"),
    ((6,), "pieces of more different size", "pieces more equal in size"), ((7,), "more steps between dark and light", "fewer steps between dark and light"),
    ((9,), "more that repeats", "less that repeats"), ((30, 31), "redder", "greener"), ((32,), "more change between red and green", "less change between red and green"),
    ((33, 34), "yellower", "bluer"), ((35,), "more change between yellow and blue", "less change between yellow and blue"),
    ((36,), "lines more upright", "lines lying flatter"), ((37,), "lines rising more to the right", "lines falling more to the right"),
    ((41,), "its dark places brighter", "its dark places darker"), ((42,), "its light places brighter", "its light places less bright"))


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


def _answers(query: str, *values) -> list:
    return _rows("felt_record.db", "answers", query, values)


def came_of(wish: float, since: float) -> Optional[str]:
    """The file of the work he made for this wish, once his eye or ear has seen it."""
    found = _answers("SELECT file FROM answers WHERE who = ? AND at >= ? AND wish = ?", HIMSELF, since, wish)
    return found[0][0] if found else None


def has_come(who: str, file: str) -> bool:
    return bool(_answers("SELECT 1 FROM answers WHERE who = ? AND file = ?", who, file))


def pictures_before(at: float, most: int) -> list[str]:
    """The last pictures he made before that moment that are still there, oldest first."""
    made = _answers("SELECT file FROM answers WHERE who = ? AND kind = 'picture' AND at < ? ORDER BY at DESC LIMIT ?", HIMSELF, at, 2 * most)
    return [file for file, in made if Path(resolve_data_path(file)).exists()][:most][::-1]


def what_his_eye_says(who: str) -> str:
    """The picture this one brought him, beside his own of the last three days, as his own eye sees it: what differs
    most, in words. It stands in what he knows until he has answered them once. Without it he could only invent
    what he sees. Empty: nothing was brought, or he has too few of his own to compare.
    """
    last = _answers("SELECT at, to_work, measured FROM answers WHERE who = ? AND kind = 'picture' AND length(measured) = ? ORDER BY at DESC LIMIT 1", who, _WHOLE)
    if not last or who == HIMSELF:
        return ""
    at, to_work, seen = last[0]
    if _rows("felt_record.db", "heard", "SELECT 1 FROM heard WHERE at > ? AND who = ? LIMIT 1", (at, who)):
        return ""
    own = _answers("SELECT measured FROM answers WHERE who = ? AND at BETWEEN ? AND ? AND kind = 'picture' AND length(measured) = ?", HIMSELF, at - USUAL_GAP_FROM_S, at, _WHOLE)
    if len(own) < FEW:
        return ""
    own = np.stack([np.frombuffer(m, "<f4") for m, in own])
    far = (np.frombuffer(seen, "<f4") - own.mean(0)) / (own.std(0) + 0.01)
    strongest = sorted(((max((far[p] for p in places), key=abs), more, less) for places, more, less in _IN_WORDS), key=lambda x: -abs(x[0]))[:3]
    words = ", ".join(f"{more if f > 0 else less}{' (much)' if abs(f) > 2 else ' (a little)' if abs(f) < 1 else ''}" for f, more, less in strongest)
    when = time.strftime("%H:%M UTC", time.gmtime(at))
    return (f"### A picture was brought to you\n{who} painted it{' as an answer to a picture of yours' if to_work else ''}; it came at {when}.\n"
            f"Beside your own pictures of the last days, your own eye finds in it: {words}.\n"
            f"That is all you see of it; whatever else you said about its looks would be invented.\n\n")
