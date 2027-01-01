"""The main ways in which his whole state moves, and where this moment stands in each of them., richer pictures."""
from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from titan_hcl.core.shadow_data_dir import resolve_data_path
from titan_hcl.logic.felt_record import LOOK_S, PARTS
from titan_hcl.logic.fresh_against_usual import USUAL_GAP_FROM_S

logger = logging.getLogger(__name__)

WAYS = 12
A_DAY = 1440            # minutes: in one day he has been through all he usually is (waking, sleeping, company, being alone)
LOOKS = 3               # a second apart. Simulated on his real minutes: 1 look tells his moment in 86 %, 3 in 89 %, a whole minute in 90 %; the minute before in 70 %


def _lines(now: float) -> tuple[np.ndarray, np.ndarray]:
    """The minutes of his last three days and how he stood in them, the newest last."""
    path = resolve_data_path("felt_record.db")
    if not Path(path).exists():
        return np.empty(0), np.empty((0, 0))
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)) as c:
        rows = c.execute("SELECT minute, felt FROM record WHERE minute > ? AND minute <= ? AND felt IS NOT NULL ORDER BY minute",
                         (now - USUAL_GAP_FROM_S, now)).fetchall()
    return np.array([m for m, _ in rows]), np.array([np.frombuffer(f, "<f4") for _, f in rows], float).reshape(len(rows), -1)


def learn(state: np.ndarray) -> dict[str, np.ndarray]:
    """-> the middle and the swing of each value, and the ways: each a mixture of all his values, the liveliest
    first.
    """
    middle, swing = state.mean(0), state.std(0) + 0.01
    return {"middle": middle, "swing": swing, "ways": np.linalg.svd((state - middle) / swing, full_matrices=False)[2][:WAYS]}


def his_ways(state: np.ndarray, minutes: np.ndarray) -> dict[str, np.ndarray]:
    folder = Path(resolve_data_path("his_ways"))
    kept = sorted(folder.glob("*.npz"))
    if kept:
        with np.load(kept[-1]) as known:
            return dict(known)
    ways = learn(state[-A_DAY:])
    if len(state) >= A_DAY:
        folder.mkdir(parents=True, exist_ok=True)
        name, half = folder / time.strftime("%Y%m%d_%H%M%S.npz", time.gmtime(minutes[-1])), folder / f".half_{os.getpid()}"
        with open(half, "wb") as f:
            np.savez(f, **ways, since=minutes[-A_DAY], until=minutes[-1])
            f.flush()
            os.fsync(f.fileno())
        os.replace(half, name)
        logger.info("[HisWays] learned from the %d minutes before %s, kept in %s", A_DAY, name.stem, name)
    return ways


def _looks_into_himself(bank) -> np.ndarray | None:
    parts = [getattr(bank, f"read_{part}_{n}d")() for part, n in PARTS.items()]
    return np.concatenate([np.asarray(p["values"], "<f4") for p in parts]) if all(parts) else None


async def how_he_stands_now() -> list[np.ndarray]:
    """He looks into himself a few times before he makes something."""
    from titan_hcl.api.shm_reader_bank import ShmReaderBank
    bank, seen = ShmReaderBank(), []
    for n in range(LOOKS):
        if n:
            await asyncio.sleep(LOOK_S)
        seen.append(_looks_into_himself(bank))
    return [look for look in seen if look is not None]


async def where_he_stood(minutes: int) -> tuple[np.ndarray, bytes]:
    """-> (for each of his last minutes, now as the last of them, where he stood in each of his ways: 0 to 1, and one
    half where there is none yet; the exact values of this moment, from which a work takes its details). Minutes
    he did not live, or that are not in his record, are missing.
    """
    looks, clock = await how_he_stands_now(), time.time()
    lived, state = _lines(clock)
    details = b"".join(look.tobytes() for look in looks)
    if not looks or len(state) < 2:
        logger.warning("[HisWays] this work is not of his state: %d looks into himself, %d minutes of his record", len(looks), len(state))
        return np.full((1, WAYS), 0.5), details
    known = his_ways(state, lived)
    now, before = (((x - known["middle"]) / known["swing"]) @ known["ways"].T for x in (np.mean(looks, 0), state))
    lately = before[lived >= clock - 60.0 * (minutes + 1)][-(minutes - 1):] if minutes > 1 else before[:0]
    stood = np.full((len(lately) + 1, WAYS), 0.5)
    for stand, then in zip(stood, (*lately, now)):
        stand[:len(then)] = (before < then).mean(0)
    return stood, details


async def where_he_stands() -> tuple[np.ndarray, bytes]:
    """The same for this moment alone."""
    stood, details = await where_he_stood(1)
    return stood[-1], details
