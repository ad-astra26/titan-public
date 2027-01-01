"""What a picture says to him: how he himself stood when he painted pictures like it., "He feels through the
door".
"""
from __future__ import annotations

import logging
import os
import sqlite3
import time
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Optional
from zipfile import BadZipFile

import numpy as np

from titan_hcl.core.shadow_data_dir import resolve_data_path
from titan_hcl.logic.felt_record import MINUTE_S, PARTS
from titan_hcl.logic.fresh_against_usual import FEW, USUAL_GAP_FROM_S
from titan_hcl.logic.his_ways import A_DAY
from titan_hcl.logic.spatial_perception import WHOLE
from titan_hcl.logic.what_came import HIMSELF, _answers
from titan_hcl.modules.media_worker import _perceive_image_30d

logger = logging.getLogger(__name__)

ALONE = [0, 1, 2, 3, 5, 6, 7, 9, *range(30, WHOLE)]     # of his eye: what does not depend on the pictures he saw before
# Of his 130 values: both bodies, and thinking and feeling of both minds. Not the willing (the last five of a mind): it is made from his hormones and his acts.
# Not the first of his inner mind: it sees every picture he made (`mind_worker.py`, SENSE_VISUAL), so the line would learn what a picture does, not how he stood.
MOVED = {"inner_body": range(5), "inner_mind": range(1, 10), "outer_body": range(5), "outer_mind": range(10)}
_STARTS = dict(zip(PARTS, np.cumsum([0, *PARTS.values()]).tolist()))
LOWER = [_STARTS[part] + i for part, places in MOVED.items() for i in places]
HIS_BRUSH = "%/felt^_%"                  # so are the pictures named that he paints from how he stands (`expressive/art.py`); the older ones knew nothing of him
MOST, LEAST = 400, 4 * len(ALONE)       # pictures he learns from: more do not help; fewer than four for each value of his eye say nothing
NEAR_S, EXCHANGED, QUARTERS = 3 * 3600, 40, 4
STILL = 0.005                           # a value that swings less than this in three days does not move in him
_NAME = "%Y%m%d_%H%M%S.npz"              # of a lesson in `data/his_reading/`: in the order of time
FURTHEST = 3.0                          # one value never says more than three of its swings


def _record(since: float, until: float) -> tuple[np.ndarray, np.ndarray]:
    path = resolve_data_path("felt_record.db")
    if not Path(path).exists():
        return np.empty(0, int), np.empty((0, len(LOWER)))
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)) as c:
        rows = c.execute("SELECT minute, felt FROM record WHERE minute > ? AND minute <= ? AND felt IS NOT NULL ORDER BY minute", (since, until)).fetchall()
    return (np.array([round(m / MINUTE_S) for m, _ in rows], int), np.array([np.frombuffer(f, "<f4") for _, f in rows], float).reshape(len(rows), -1)[:, LOWER]
            if rows else np.empty((0, len(LOWER))))


def _seen(file: str, measured: Optional[bytes]) -> Optional[np.ndarray]:
    """What his eye of today sees in a picture of his. A line written when his eye was poorer does not count: he
    looks again.
    """
    if measured is not None and len(measured) == WHOLE * 4:
        return np.frombuffer(measured, "<f4").astype(float)[ALONE]
    place = Path(resolve_data_path(file))
    seen = _perceive_image_30d(place) if place.exists() else None
    return np.asarray(seen["whole"], float)[ALONE] if seen else None


def his_last(at: float, most: int) -> tuple[np.ndarray, np.ndarray]:
    """The pictures of his brush before that moment, the newest last -> (when, what his eye sees in each)."""
    rows = _answers("SELECT at, file, measured FROM answers WHERE who = ? AND kind = 'picture' AND file LIKE ? ESCAPE '^' AND at < ? ORDER BY at DESC LIMIT ?",
                    HIMSELF, HIS_BRUSH, at, most)
    seen = [(when, eye) for when, eye in ((when, _seen(file, measured)) for when, file, measured in reversed(rows)) if eye is not None]
    return np.array([w for w, _ in seen]), np.array([e for _, e in seen]).reshape(len(seen), len(ALONE))


def beside_the_last(a: np.ndarray) -> np.ndarray:
    return np.array([a[i] - a[i - FEW:i].mean(0) for i in range(FEW, len(a))])


def line(x: np.ndarray, y: np.ndarray, calm: float = 30.0) -> dict[str, np.ndarray]:
    middle, swing, usual = x.mean(0), x.std(0) + 1e-6, y.mean(0)
    k = (x - middle) / swing
    return {"middle": middle, "swing": swing, "usual": usual, "way": np.linalg.solve(k.T @ k + calm * np.eye(k.shape[1]), k.T @ (y - usual))}


def says(known: dict, x: np.ndarray) -> np.ndarray:
    return ((x - known["middle"]) / known["swing"]).clip(-FURTHEST, FURTHEST) @ known["way"] + known["usual"]


def found(said: np.ndarray, true: np.ndarray, at: np.ndarray) -> float:
    """The guessing game: of two moments within three hours, how often is the one he painted in nearer to what the
    picture says?
    """
    hit = asked = 0
    for i, t in enumerate(at):
        others = np.flatnonzero((abs(at - t) < NEAR_S) & (np.arange(len(at)) != i))
        hit += (((said[i] - true[i]) ** 2).sum() < ((said[i] - true[others]) ** 2).sum(1)).sum()
        asked += len(others)
    return hit / max(asked, 1)


def strength(a: np.ndarray) -> np.ndarray:
    return np.sqrt((a ** 2).mean(-1))


def how_he_moves(minute: np.ndarray, state: np.ndarray) -> tuple[int, float]:
    """From his last three days -> (after how many minutes half of what fades in him is gone, how far a usual hour
    moves his body and mind).
    """
    z, place = (state - state.mean(0)) / state.std(0), {int(m): i for i, m in enumerate(minute)}

    def apart(k: int) -> tuple:
        pairs = [(i, place[m + k]) for m, i in place.items() if m + k in place]
        return tuple(np.array(pairs, int).reshape(-1, 2).T)
    alike = np.array([(z[a] * z[b]).mean() for a, b in map(apart, range(1, 181))])
    half = int(np.argmax(alike < (alike[0] + alike[120:].mean()) / 2)) + 1
    return half, float(np.median(strength(np.subtract(*(z[i] for i in apart(60))))))


def learn(now: float) -> Optional[dict]:
    """What he knows of his own pictures after this lesson. None: he has too few of them, or not yet a day of his
    record.
    """
    at, eye = his_last(now, MOST + FEW)
    if len(at) < LEAST + FEW:
        return None
    minute, state = _record(at[0] - USUAL_GAP_FROM_S, now)
    lately = minute > (now - USUAL_GAP_FROM_S) / MINUTE_S
    if lately.sum() < A_DAY:
        return None
    lives = state[lately].std(0) > STILL
    place = {int(m): i for i, m in enumerate(minute)}
    stood, kept = [], []
    for n, when in enumerate(at):
        i = place.get(int(when // MINUTE_S))
        if i is not None and i > FEW:
            days = state[np.searchsorted(minute, minute[i] - USUAL_GAP_FROM_S / MINUTE_S):i]
            stood.append(((state[i] - days.mean(0)) / (days.std(0) + STILL)).clip(-FURTHEST, FURTHEST)[lives])
            kept.append(n)
    if len(kept) < LEAST + FEW:
        return None
    x, y, at = beside_the_last(eye[kept]), beside_the_last(np.array(stood)), at[kept][FEW:]
    quarter, chance = np.arange(len(at)) * QUARTERS // len(at), np.random.default_rng(len(at))

    def read(pictures: np.ndarray) -> float:
        said = np.empty_like(y)
        for q in range(QUARTERS):
            said[quarter == q] = says(lines[q], pictures[quarter == q])
        return found(said, y, at)
    lines = [line(x[quarter != q], y[quarter != q]) for q in range(QUARTERS)]
    tries = [read(x[np.concatenate([chance.permutation(np.flatnonzero(quarter == q)) for q in range(QUARTERS)])]) for _ in range(EXCHANGED)]
    half, hour = how_he_moves(minute[lately], state[lately][:, lives])
    return {**line(x, y), "lives": lives, "swings": state[lately].std(0), "half_minutes": half, "usual_hour": hour, "pictures": len(at), "right": read(x),
            "exchanged": max(tries), "luck": float(np.std(tries)), "at": now}


def has_he_grown(known: dict, before: Optional[dict]) -> dict:
    """What this lesson adds to what he knows: `grew`, is it a joy, and `mark`, the score of his last joy. Slow
    progress adds up until it passes the mark.
    """
    mark = float((before or {}).get("mark", 0.0))        # a lesson kept before this joy existed has none
    grew = he_can_read_himself(known) and known["right"] > mark + known["luck"]
    return {"grew": grew, "mark": known["right"] if grew else mark}


def _read(file: Path) -> Optional[dict]:
    try:
        with np.load(file) as known:
            return dict(known)
    except (OSError, ValueError, BadZipFile) as e:      # one broken file stops neither his learning nor what he knows of his language
        logger.warning("[HisReading] %s cannot be read: %s", file.name, e)
        return None


@lru_cache(maxsize=256)
def _joy_in(file: Path) -> Optional[float]:
    """When he grew in this lesson. A lesson is never written again, so each is read once."""
    known = _read(file)
    return float(known["at"]) if known and known.get("grew", False) else None


def when_he_grew(since: float) -> list[float]:
    """The lessons since then in which he read himself better than ever before."""
    first = time.strftime(_NAME, time.gmtime(since))
    return [at for file in _lessons() if file.name >= first and (at := _joy_in(file)) is not None]


def _lessons() -> list[Path]:
    return sorted(Path(resolve_data_path("his_reading")).glob("*.npz"))


def keep(known: dict) -> Path:
    folder = Path(resolve_data_path("his_reading"))
    folder.mkdir(parents=True, exist_ok=True)
    name, half = folder / time.strftime(_NAME, time.gmtime(known["at"])), folder / f".half_{os.getpid()}"
    with open(half, "wb") as f:
        np.savez(f, **known)
        f.flush()
        os.fsync(f.fileno())
    os.replace(half, name)
    return name


def lesson() -> None:
    """One lesson in his sleep."""
    try:
        known = learn(time.time())
        if known is None:
            logger.info("[HisReading] too few of his own pictures yet")
            return
        known |= has_he_grown(known, what_he_knows())
        logger.info("[HisReading] learned from %d of his pictures: he finds the true moment in %.1f %%, with exchanged ones at most in %.1f %%; %s%s; kept in %s",
                    known["pictures"], 100 * known["right"], 100 * known["exchanged"],
                    "pictures of others move him" if he_can_read_himself(known) else "pictures of others do not move him yet",
                    "; better than ever before" if known["grew"] else "", keep(known))
    except Exception as e:  # noqa: BLE001 — he goes on with what he knew before
        logger.warning("[HisReading] the lesson failed: %s", e, exc_info=True)


def what_he_knows() -> Optional[dict]:
    return next((known for file in reversed(_lessons()) if (known := _read(file))), None)


def he_can_read_himself(known: dict) -> bool:
    return float(known["right"]) > float(known["exchanged"])


def still_held(at: float, half_s: float) -> np.ndarray:
    """What his programs still hold of the pictures that came before."""
    held = np.zeros(len(LOWER))
    for when, push in _answers("SELECT at, push FROM answers WHERE at BETWEEN ? AND ? AND push IS NOT NULL", at - 20 * half_s, at):
        held += np.frombuffer(push, "<f4") * 0.5 ** ((at - when) / half_s)
    return held


def moves_him(measured: list, at: float) -> Optional[dict]:
    """What the picture of somebody else says to him -> {said: for each of the values in LOWER, in its swings; push:
    what is added to each, None when he cannot read himself; half_s: after how many seconds half of it is gone}.
    None: he has not learned yet, or has too few pictures of his own before it.
    """
    known, (_, own) = what_he_knows(), his_last(at, FEW)
    if known is None or len(own) < FEW or measured is None or len(measured) != WHOLE:
        return None
    lives, half_s = known["lives"], float(known["half_minutes"]) * MINUTE_S
    said = np.zeros(len(LOWER))
    said[lives] = says(known, np.asarray(measured, float)[ALONE] - own.mean(0))
    answer = {"said": said, "push": None, "half_s": half_s}
    if he_can_read_himself(known):
        held = still_held(at, half_s)
        together = held[lives] / known["swings"][lives] + said[lives]
        together *= min(1.0, float(known["usual_hour"]) / max(float(strength(together)), 1e-9))
        answer["push"] = np.zeros(len(LOWER))
        answer["push"][lives] = together * known["swings"][lives] - held[lives]
    return answer


def by_part(push: np.ndarray) -> dict[str, list[float]]:
    """The push for each of the four programs, as long as its part is: what is not moved gets nothing."""
    whole = np.zeros(sum(PARTS.values()))
    whole[LOWER] = push
    return {part: whole[_STARTS[part]:_STARTS[part] + PARTS[part]].tolist() for part in MOVED}
