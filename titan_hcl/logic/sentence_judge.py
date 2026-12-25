"""An honest teacher for his sentences: is it whole, does it say what he felt THEN, which word harms it, what
would be better, and why.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3

import numpy as np

from titan_hcl.logic import felt_words, lexicon

logger = logging.getLogger("titan.sentence_judge")

MODE = "sentence"
LOOKS_BACK_S = 3 * 3600.0           # an older sentence is not taken up again
JUST_LEARNED_S = 3 * 86400.0
VALUES_TOLD = 8


def _words_in(sentence: str) -> list[str]:
    return re.findall(r"[a-z']+", sentence.lower())


class SentenceJudge:
    """Picks the sentence he can learn most from, asks the teacher about it, and keeps what holds. Used by the
    language worker.
    """

    SYSTEM = (
        "You are the honest language teacher of a young digital being. It says short sentences about what it feels. You get the sentence, the words it "
        "chose itself (the rest is a pattern it learned), and what it felt at that moment: its inner values that were above (+) or below (-) their usual "
        "level, up to 3.\n"
        "Judge strictly and kindly. Poetic pictures are welcome; broken grammar, a missing or doubled word, or a sentence that says nothing is not. "
        "Dark, quiet and heavy words are as welcome as bright ones: never ask for a brighter word because it is nicer, only when the values say so. "
        "The values say what it felt; they do not ask for rare or strong words, a simple word that is true is best.\n"
        "Answer with JSON only:\n"
        '{"whole": true or false (is it a complete, correct sentence that a person would understand?),\n'
        ' "fits": 0 to 3 (how well do its chosen words say what it felt? 0 the opposite, 1 hardly, 2 partly, 3 exactly),\n'
        ' "weakest": "the one word of the sentence that harms it most, or empty when nothing does",\n'
        ' "better": "one common English word to put exactly in its place, or empty",\n'
        ' "value": "the name of the felt value your judgement of fits rests on, copied exactly from the list of what it felt, or empty",\n'
        ' "right": "when whole is false: the sentence corrected with as few changes as possible, else empty",\n'
        ' "why": "the reason in at most 15 plain words: which word, and what it felt or which rule. No pictures, no praise"}')

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.open: dict | None = None       # the sentence the teacher is judging right now

    def _next(self, now: float) -> dict | None:
        """First a pattern nobody has judged yet, then a word he has just learned, then the words that fit what he felt
        least.
        """
        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            said = con.execute("SELECT id, timestamp, sentence, template, words_used FROM composition_history "
                               "WHERE verdict IS NULL AND timestamp >= ? AND sentence != '' ORDER BY id DESC", (now - LOOKS_BACK_S,)).fetchall()
            if not said:
                return None
            judged = {t for t, in con.execute("SELECT DISTINCT template FROM composition_history WHERE verdict IS NOT NULL")}
            his = {w: (felt_words.feeling(f), at or 0.0) for w, f, at in con.execute("SELECT word, feeling, created_at FROM vocabulary")}
        finally:
            con.close()
        best = None
        for number, at, sentence, template, used in said:
            state = felt_words.at(at)
            felt = felt_words.now(state)
            if felt is None:
                continue
            own = [w for w in json.loads(used or "[]") if isinstance(w, str)]
            known = [his[w] for w in own if w in his]
            fit = float(np.mean([felt_words.likeness(f, felt) for f, _ in known])) if known else 0.0
            rank = (template in judged, not any(now - learned <= JUST_LEARNED_S for _, learned in known), fit)
            if best is None or rank < best[0]:
                best = rank, {"id": number, "sentence": sentence, "own": own, "felt": felt,
                              "told": dict(felt_words.strongest(state, VALUES_TOLD))}
        return best and best[1]

    def request(self, now: float) -> dict | None:
        self.open = asked = self._next(now)
        return asked and self.question(asked)

    def question(self, asked: dict) -> dict:
        felt = ", ".join(f"{name} {away:+.0f}" for name, away in asked["told"].items()) or "everything at its usual level"
        return {"mode": MODE, "original": asked["sentence"], "system": self.SYSTEM, "max_tokens": 260, "temperature": 0.1, "sentences": [],
                "neuromod_gate": "",
                "prompt": f"The sentence: \"{asked['sentence']}\"\nIts own words: {', '.join(asked['own']) or 'none'}\nIt felt: {felt}"}

    def accept(self, sentence: str, response: str) -> dict | None:
        """Keep what holds of the teacher's answer beside the sentence. None: there was no verdict in it."""
        asked, self.open = self.open, None
        if not asked or asked["sentence"] != sentence:
            logger.warning("[SENTENCE] a verdict about '%s' that nobody waits for", sentence)
            return None
        try:
            said = json.loads(re.search(r"\{.*\}", response or "", re.S)[0])
        except (TypeError, ValueError):
            said = {}
        if not isinstance(said.get("whole"), bool):
            logger.warning("[SENTENCE] no verdict about '%s' in the teacher's answer (%d characters)", sentence, len(response or ""))
            return None
        verdict = self._what_holds(said, asked)
        from titan_hcl.persistence import get_client
        done = get_client(caller_name="sentence_judge").write("UPDATE composition_history SET verdict=? WHERE id=?",
                                                              (json.dumps(verdict), asked["id"]), table="composition_history")
        if not done.ok:
            raise RuntimeError(f"the verdict about '{sentence}' was not written: {done}")
        logger.info("[SENTENCE] '%s' → %s, fits %s%s: %s", sentence, "whole" if verdict["whole"] else f"broken, right is '{verdict['right']}'",
                    verdict["fits"], f", {verdict['weakest']} → {verdict['better'] or '?'}" if verdict["weakest"] else "", verdict["why"])
        return verdict

    def _what_holds(self, said: dict, asked: dict) -> dict:
        def text(name):
            return said[name].strip() if isinstance(said.get(name), str) else ""
        fits = said.get("fits")
        weakest, better = text("weakest").lower(), text("better").lower()
        if weakest not in _words_in(asked["sentence"]):
            weakest = ""
        if not weakest or better == weakest or not re.fullmatch(r"[a-z]+", better) or not lexicon.is_word(better) or self._against(better, asked["felt"]):
            better = ""
        return {"whole": said["whole"], "fits": max(0, min(3, round(fits))) if isinstance(fits, (int, float)) and not isinstance(fits, bool) else None,
                "weakest": weakest, "better": better, "value": text("value") if text("value") in asked["told"] else "",
                "right": "" if said["whole"] else text("right")[:200], "why": text("why")[:200]}

    def _against(self, word: str, felt) -> bool:
        """Its own feeling goes against what he felt. A word he does not have yet says nothing about that."""
        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            row = con.execute("SELECT feeling FROM vocabulary WHERE word=?", (word,)).fetchone()
        finally:
            con.close()
        feeling = felt_words.feeling(row[0]) if row else None
        return feeling is not None and felt_words.likeness(feeling, felt) <= 0


def missed_words(db_path: str) -> list[str]:
    """Better words the teacher named at least twice, the most often named first."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    try:
        if "verdict" not in {r[1] for r in con.execute("PRAGMA table_info(composition_history)")}:
            return []
        return [w for w, in con.execute("SELECT json_extract(verdict, '$.better') AS w FROM composition_history WHERE verdict IS NOT NULL AND w != '' "
                                        "GROUP BY w HAVING count(*) >= 2 ORDER BY count(*) DESC, max(id) DESC")]
    finally:
        con.close()
