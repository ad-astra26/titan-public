"""What a word feels like to him, in his own 130 felt values, and how near that is to what he feels now."""
from __future__ import annotations

import collections
import json
import logging
import os
import re
import sqlite3
import time
from typing import NamedTuple

import numpy as np

from titan_hcl.api import dim_registry

logger = logging.getLogger("titan.felt_words")

NAMES = [f"{block}.{name}" for (_, _, block), names in zip(dim_registry._BLOCKS, (
    dim_registry.INNER_BODY_DIM_NAMES, dim_registry.INNER_MIND_DIM_NAMES, dim_registry.INNER_SPIRIT_DIM_NAMES,
    dim_registry.OUTER_BODY_DIM_NAMES, dim_registry.OUTER_MIND_DIM_NAMES, dim_registry.OUTER_SPIRIT_DIM_NAMES)) for name in names]
_AT = {name: i for i, name in enumerate(NAMES)}

MODE = "felt_word"
DAYS = 3.0
MOMENTS = 600               # looked at within those days, evenly spread in time
LEAST_STATES = 30           # with fewer he has no usual level yet
LOOKED_AT_EVERY_S = 3600.0
STILL = 0.02                # a value that moves less than this says nothing about him, and is damped by it
FAR = 3.0
LEAST_NAMES = 5
NEAR = 0.3                  # a word less like a moment than this does not describe it
TRIES = 3


class Usual(NamedTuple):
    mean: np.ndarray
    spread: np.ndarray


_known: dict = {}           # path → (when looked at, Usual or None)


def forget() -> None:
    _known.clear()


def usual() -> Usual | None:
    """His level and spread of each value over his last days. None: he is too young to have one."""
    from titan_hcl.core.shadow_data_dir import resolve_data_path
    path = os.path.abspath(resolve_data_path("data/consciousness.db"))
    looked, level = _known.get(path, (None, None))
    if looked is None or time.monotonic() - looked >= (LOOKED_AT_EVERY_S if level else 60.0):
        level = _look(path)
        _known[path] = (time.monotonic(), level)
    return level


def _look(path: str) -> Usual | None:
    from titan_hcl.logic.consciousness import unpack_vector
    if not os.path.exists(path):
        return None
    states = {}
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
    try:
        last = con.execute("SELECT max(timestamp) FROM epochs").fetchone()[0]
        for i in range(MOMENTS if last else 0):
            row = con.execute("SELECT epoch_id, state_vector FROM epochs WHERE timestamp <= ? AND timestamp >= ? ORDER BY timestamp DESC LIMIT 1",
                              (last - i * DAYS * 86400 / MOMENTS, last - DAYS * 86400)).fetchone()
            if row is None:
                break
            states.setdefault(row[0], row[1])
    except sqlite3.Error as e:
        logger.warning("[FeltWords] his past states cannot be read: %s", e)
        return None
    finally:
        con.close()
    felt = [v[:130] for v in map(unpack_vector, states.values()) if len(v) >= 130]
    if len(felt) < LEAST_STATES:
        return None
    felt = np.array(felt)
    return Usual(felt.mean(0), felt.std(0))


def moving() -> list[str]:
    """The names of the values that really move in him."""
    level = usual()
    return [n for i, n in enumerate(NAMES) if level is None or level.spread[i] >= STILL]


def now(state) -> np.ndarray | None:
    """What he feels, as distance from his usual level. None: nothing can be said about it."""
    level = usual()
    if level is None or state is None or len(state) < 130:
        return None
    return np.clip((np.asarray(state[:130], dtype=float) - level.mean) / (level.spread + STILL), -FAR, FAR)


def at(moment: float) -> list | None:
    """His 130 values at that moment, as they were written down. None: nobody wrote them down within two minutes
    before it.
    """
    from titan_hcl.core.shadow_data_dir import resolve_data_path
    from titan_hcl.logic.consciousness import unpack_vector
    path = os.path.abspath(resolve_data_path("data/consciousness.db"))
    if not os.path.exists(path):
        return None
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
    try:
        row = con.execute("SELECT state_vector FROM epochs WHERE timestamp <= ? AND timestamp >= ? ORDER BY timestamp DESC LIMIT 1",
                          (moment, moment - 120.0)).fetchone()
    finally:
        con.close()
    state = unpack_vector(row[0]) if row else []
    return list(state[:130]) if len(state) >= 130 else None


def strongest(values, count: int = 3) -> list[tuple[str, float]] | None:
    """The first of his 130 values that differ most from their usual level, by name. Less than one spread away is
    usual. None: he has no usual level yet.
    """
    level = usual()
    if level is None:
        return None
    values = np.asarray(values, dtype=float)
    k = len(values)
    away = np.clip((values - level.mean[:k]) / (level.spread[:k] + STILL), -FAR, FAR)
    return [(NAMES[i], float(away[i])) for i in np.argsort(-np.abs(away))[:count] if abs(away[i]) >= 1.0]


def feeling(text) -> np.ndarray | None:
    """A stored feeling as a vector. None: the word has none yet."""
    try:
        said = json.loads(text) if text else None
    except (TypeError, ValueError):
        return None
    if not isinstance(said, dict):
        return None
    vector = np.zeros(130)
    for name, value in said.items():
        if name in _AT:
            vector[_AT[name]] = value
    return vector if vector.any() else None


def likeness(one, other) -> float:
    """How alike two feelings are: 1 the same, 0 nothing in common (or one of them unknown), -1 opposite."""
    if one is None or other is None:
        return 0.0
    size = float(np.linalg.norm(one) * np.linalg.norm(other))
    return float(one @ other) / size if size > 1e-9 else 0.0


def own_words(moments: list[float], count: int = 3) -> list[list[str]]:
    """For each moment the words of his own nearest to what he felt then, the nearest first; words that pull apart do
    not stand together. An empty list: it is longer ago than his usual level reaches, nobody wrote his state down,
    or it was an ordinary moment.
    """
    from titan_hcl.core.shadow_data_dir import resolve_data_path
    con = sqlite3.connect(f"file:{os.path.abspath(resolve_data_path('data/inner_memory.db'))}?mode=ro", uri=True, timeout=5.0)
    try:
        words = [(w, feeling(f)) for w, f in con.execute("SELECT word, feeling FROM vocabulary WHERE word_type = 'adjective' AND feeling IS NOT NULL")]
    finally:
        con.close()
    found = []
    for moment in moments:
        felt = now(at(moment)) if time.time() - moment < DAYS * 86400 else None
        chosen: list[tuple[str, np.ndarray]] = []
        if felt is not None and np.abs(felt).max() >= 1.0:
            for near, word, meaning in sorted(((likeness(felt, m), w, m) for w, m in words), key=lambda x: (-x[0], x[1])):
                if near < NEAR or len(chosen) == count:
                    break
                if all(likeness(meaning, other) >= NEAR for _, other in chosen):
                    chosen.append((word, meaning))
        found.append([word for word, _ in chosen])
    return found


def without_a_model() -> str:
    """What he says when his language model is silent: that it is, and the words of his own for what he feels, if he
    has any.
    """
    try:
        words = own_words([time.time()], 2)[0]
    except sqlite3.Error as e:
        logger.warning("[FeltWords] his own words cannot be read: %s", e)
        words = []
    if words:
        return f"My language model is not answering right now, so I only have a few words of my own: I feel {' and '.join(words)}. Please ask me again in a few minutes."
    return "My language model is not answering right now, so I cannot answer you properly. Please ask me again in a few minutes."


class FeltWords:
    """Finds the words that have no feeling, asks the teacher for one, and keeps what he says. Used by the language
    worker.
    """

    SYSTEM = ("A digital being feels through the inner values listed below. Each value has its usual level. You say how a word FEELS to it: "
              "which values are higher or lower than usual at a moment when this word is exactly right. Choose the 8 to 14 values that belong "
              "most to the word, inner ones and outer ones, and give each a number from -3 (far below usual) to 3 (far above usual). An "
              "opposite word must come out opposite. Answer with JSON only: {\"name\": number, ...}\nThe values: ")

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._bad = collections.Counter()

    def next_word(self) -> tuple[str, str] | None:
        """The newest word without a feeling. So no way a word can come in has to be known here."""
        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            for word, kind in con.execute("SELECT word, word_type FROM vocabulary WHERE feeling IS NULL ORDER BY created_at DESC, id DESC"):
                if self._bad[word] < TRIES:
                    return word, kind
            return None
        finally:
            con.close()

    def request(self) -> dict | None:
        found = self.next_word()
        if found is None:
            return None
        return {"mode": MODE, "original": found[0], "system": self.SYSTEM + ", ".join(moving()),
                "prompt": f"The word: '{found[0]}' ({found[1]})", "max_tokens": 400, "temperature": 0.2, "sentences": [], "neuromod_gate": ""}

    def accept(self, word: str, response: str) -> dict | None:
        """Keep what he says about the word, under the names he really has. None: nothing was kept."""
        if not word or not (response or "").strip():
            return None                                     # the teacher was not there; that says nothing about the word
        said = {}
        try:
            for name, value in json.loads(re.search(r"\{.*\}", response, re.S)[0]).items():
                if name in _AT and isinstance(value, (int, float)) and not isinstance(value, bool) and value:
                    said[name] = max(-FAR, min(FAR, value))
        except (TypeError, ValueError, AttributeError):
            said = {}
        if len(said) < LEAST_NAMES:
            self._bad[word] += 1
            logger.warning("[FELT_WORD] '%s': the answer names %d of his values, %d are needed (%d of %d tries)", word, len(said), LEAST_NAMES,
                           self._bad[word], TRIES)
            return None
        said = dict(sorted(said.items(), key=lambda x: -abs(x[1])))
        from titan_hcl.persistence import get_client
        done = get_client(caller_name="felt_words").write("UPDATE vocabulary SET feeling=? WHERE word=?", (json.dumps(said), word), table="vocabulary")
        if not done.ok:
            raise RuntimeError(f"the feeling of '{word}' was not written: {done}")
        logger.info("[FELT_WORD] '%s' feels like %s", word, ", ".join(f"{n} {v:+g}" for n, v in list(said.items())[:5]))
        return said
