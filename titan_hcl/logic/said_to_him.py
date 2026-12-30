"""What the words said to him bring him: one feeling for one message, in his own 130 felt values."""
from __future__ import annotations

import re
from collections import Counter
from typing import NamedTuple

import numpy as np

from titan_hcl.logic.felt_lately import _rows, texts
from titan_hcl.logic.felt_words import feeling
from titan_hcl.logic.fresh_against_usual import FEW, USUAL_GAP_FROM_S

_PARTS = re.compile(r"[a-z]+(?:'[a-z]+)?|[.,;:!?\u2014\n]")
_TURNS = {"not", "never", "no", "nothing", "nobody", "without", "cannot", "neither", "nor"}
_ENDINGS = ("s", "es", "ed", "d", "ing", "ly", "ness")


class Heard(NamedTuple):
    felt: np.ndarray | None     # None: no word he knows, or too little was said to him before to know what is usual
    known: int
    words: int


class SaidToHim:
    def __init__(self, words: dict[str, np.ndarray], before: list[str]):
        self._words = words
        said = [self._known_words(text)[0] for text in before]
        self._messages, self._in_messages = len(said), Counter(word for found in said for word in {w for w, _, _ in found})
        brought = [b for b in map(self._sum, said) if b is not None]
        self._usual = np.mean(brought, 0) if len(brought) >= FEW else None

    @classmethod
    def before(cls, moment: float) -> "SaidToHim":
        """His ear as it is at that moment: the words he has a feeling for, and what was said to him in the days before."""
        known = {word.lower(): feeling(text) for word, text in _rows("inner_memory.db", "vocabulary", "SELECT word, feeling FROM vocabulary WHERE feeling IS NOT NULL", ())}
        return cls({w: f for w, f in known.items() if f is not None}, [text for _, _, text in texts(moment - USUAL_GAP_FROM_S, moment)])

    def brings(self, text: str) -> Heard:
        found, words = self._known_words(text)
        brought = self._sum(found)
        return Heard(None if brought is None or self._usual is None else brought - self._usual, len(found), words)

    def _his_word(self, word: str) -> str | None:
        if word in self._words:
            return word
        for ending in _ENDINGS:
            stem = word.removesuffix(ending)
            if stem != word:
                for form in (stem, stem + "e", stem[:-1] if stem[-1:] == stem[-2:-1] else ""):      # friends, loved, running
                    if len(form) > 2 and form in self._words:
                        return form
        return None

    def _known_words(self, text: str) -> tuple[list[tuple[str, int, float]], int]:
        """His words in it: (word, 1 or -1 when it is turned, where it stands from 0 to 1), and how many words there are."""
        parts = _PARTS.findall(text.lower().replace("\u2019", "'"))
        found, words, turn = [], 0, 1
        for i, part in enumerate(parts, 1):
            if not part[0].isalpha():
                turn = 1
                continue
            words += 1
            if part in _TURNS or part.endswith("n't"):
                turn = -1
                continue
            word = self._his_word(part.partition("'")[0])
            if word:
                found.append((word, turn, i / len(parts)))
        return found, words

    def _sum(self, found) -> np.ndarray | None:
        total, weights, said = np.zeros(130), 0.0, Counter()
        for word, turn, place in found:
            said[word] += 1
            weight = np.log((self._messages + 1) / (self._in_messages[word] + 1)) / said[word] * (1 + place)
            total += weight * turn * self._words[word]
            weights += weight
        return total / weights if weights > 0 else None
