"""The lesson book: what a teacher taught him, and whether he really learned it."""
from __future__ import annotations

import collections
import json
import logging
import math
import os
import random
import re
import sqlite3
import time

from titan_hcl.logic import lexicon

logger = logging.getLogger("titan.lesson_book")

DAY = 86400.0
ASK_AFTER = (None, 3 * DAY, 14 * DAY)       # the first check comes after a dream; the others count from the lesson
TRIES = 3
WISH_EVERY = 3
TAUGHT = frozenset({"SIMILAR", "OPPOSITE", "COMPONENT", "SEQUENCE", "CAUSE_EFFECT"})      # what a teacher says; not "used together"
OPEN_KINDS = ("noun", "verb", "adjective", "adverb")
BY_EXPLANATION, ONE_STEP_FURTHER = 0.5, 0.3
UP, DOWN = 0.3, 0.7                         # a right answer closes this share of the gap to 1; a wrong one leaves this share
LEAST_LINKS = 2
PLASTICITY = 0.3

_TABLES = """
CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT, teacher TEXT NOT NULL, topic TEXT NOT NULL, why TEXT NOT NULL, taught_at REAL NOT NULL,
    tries INTEGER NOT NULL DEFAULT 1, passed INTEGER NOT NULL DEFAULT 0, state TEXT NOT NULL DEFAULT 'taught', explanation TEXT,
    UNIQUE (teacher, topic));
CREATE TABLE IF NOT EXISTS lesson_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, lesson_id INTEGER, topic TEXT NOT NULL, round INTEGER NOT NULL, asked_at REAL NOT NULL,
    candidates TEXT NOT NULL, expected TEXT NOT NULL, answer TEXT NOT NULL, is_right INTEGER NOT NULL, answered_by TEXT NOT NULL);
"""


def _list(text) -> list:
    try:
        value = json.loads(text or "[]")
    except (TypeError, ValueError):
        return []
    return value if isinstance(value, list) else []


class LessonBook:
    def __init__(self, db_path: str, teacher: str = "language"):
        self.db_path = db_path
        self.teacher = teacher
        self.open: dict | None = None       # the lesson the teacher is giving right now
        self._refused: set = set()          # words whose lesson could not be used; not tried again before a restart
        con = sqlite3.connect(db_path, timeout=5.0)
        try:
            con.executescript(_TABLES)
        finally:
            con.close()

    # ── reading and writing ─────────────────────────────────────────────────────────────────────────

    def _read(self, sql: str, args=(), path: str | None = None) -> list:
        con = sqlite3.connect(f"file:{path or self.db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            return con.execute(sql, args).fetchall()
        finally:
            con.close()

    def _write(self, table: str, sql: str, args) -> None:
        from titan_hcl.persistence import get_client
        done = get_client(caller_name="lesson_book").write(sql, args, table=table)
        if not done.ok:
            raise RuntimeError(f"{table} was not written: {done}")

    def _words(self) -> dict:
        """His words: kind, how often he used it, what a teacher linked it to, and the words of its explanation."""
        out = {}
        for word, kind, used, meaning in self._read("SELECT word, word_type, times_produced, meaning_contexts FROM vocabulary"):
            links, said = {}, set()
            for entry in _list(meaning):
                if isinstance(entry, dict):
                    links.update({a[0]: a[1] for a in entry.get("associations", [])
                                  if isinstance(a, (list, tuple)) and len(a) > 1 and a[1] in TAUGHT})
                    said.update(re.findall(r"[a-z']+", (entry.get("explanation") or "").lower()))
            out[word] = {"kind": kind, "used": used or 0, "links": links,
                         "said": {w for w in said if w != word and not lexicon.is_closed(w)}}
        return out

    def known_words(self) -> list[str]:
        return [w for w, in self._read("SELECT word FROM vocabulary ORDER BY times_produced DESC")]

    # ── which lesson next ───────────────────────────────────────────────────────────────────────────

    def next_lesson(self) -> dict | None:
        """What did not stick comes first, every third lesson is his own wish, else the word he needs most."""
        words = self._words()
        given = self._read("SELECT topic, state, explanation FROM lessons WHERE teacher=? ORDER BY taught_at", (self.teacher,))
        lesson = next(({"topic": t, "why": "again", "earlier": said} for t, state, said in given if state == "again" and t in words and t not in self._refused), None)
        done = {t for t, _, _ in given} | self._refused
        if lesson is None and len(given) % WISH_EVERY == WISH_EVERY - 1:
            lesson = self._wish(words)
        if lesson is None:
            open_words = [w for w in self._untaught(words) if w not in done]
            if open_words:
                best = max(open_words, key=lambda w: (any(words[x]["links"] for x in lexicon.close(w) & words.keys()), words[w]["used"]))
                lesson = {"topic": best, "why": "need"}
        lesson = lesson or self._wish(words)
        if lesson:
            lesson["kind"] = words.get(lesson["topic"], {}).get("kind") or lexicon.kind_of(lesson["topic"])
        self.open = lesson
        return lesson

    @staticmethod
    def _untaught(words: dict) -> list[str]:
        """Only a word with a close relative among his words can ever be asked about."""
        return [w for w, v in words.items() if v["kind"] in OPEN_KINDS and not v["links"] and lexicon.close(w) & words.keys()]

    def _wish(self, words: dict) -> dict | None:
        """The word he met most often, reading or being talked to, and does not know. Only single words leave those
        texts.
        """
        met = collections.Counter()
        nodes = os.path.join(os.path.dirname(self.db_path), "memory_nodes.db")
        for path, sql in ((self.db_path, "SELECT summary FROM knowledge_concepts"), (nodes, "SELECT user_prompt FROM memory_nodes")):
            try:
                texts = self._read(sql, path=path)
            except sqlite3.OperationalError as e:           # a new Titan has not read or been told anything yet
                logger.info("[LessonBook] nothing to wish from in %s: %s", os.path.basename(path), e)
                continue
            for text, in texts:
                met.update(set(re.findall(r"[a-z]+", (text or "").lower())))
        for word, times in met.most_common():
            if times < 2:
                break
            if (word not in words and word not in self._refused and not lexicon.is_closed(word) and lexicon.kind_of(word) in OPEN_KINDS
                    and lexicon.close(word) & words.keys()):
                return {"topic": word, "why": "wish"}
        return None

    # ── the lesson's answer ─────────────────────────────────────────────────────────────────────────

    def accept(self, word: str, response: str, now: float | None = None) -> dict | None:
        """Check what the teacher says and keep what holds. None: nothing of it can be used, and it was no lesson."""
        from titan_hcl.logic.language_teacher import LanguageTeacher
        lesson, self.open = self.open, None
        if not lesson or lesson["topic"] != word:
            logger.warning("[LessonBook] an answer about '%s' that nobody waits for", word)
            return None
        now = time.time() if now is None else now
        words = self._words()
        said = LanguageTeacher.parse_meaning(response)
        links = {}
        for other, how in said["associations"]:
            wrong = lexicon.opposite(word) if how == "SIMILAR" else lexicon.close(word) if how == "OPPOSITE" else ()
            if other != word and other in words and other not in wrong:
                links.setdefault(other, how)
        if len(links) < LEAST_LINKS:
            logger.info("[LessonBook] lesson about '%s' refused: %d usable links", word, len(links))
            self._refused.add(word)
            return None
        explanation = said["explanation"]
        if any(w not in words and not lexicon.is_closed(w) for w in re.findall(r"[a-z']+", explanation.lower())):
            explanation = ""
        entry = {"type": "lesson", "associations": [list(x) for x in links.items()], "dimensions": said["dimensions"],
                 "explanation": explanation, "timestamp": now}
        new = word not in words
        felt = self._store(word, lesson["kind"], entry, said["contexts"], new, now)
        self._write("lessons",
                    "INSERT INTO lessons (teacher, topic, why, taught_at, explanation) VALUES (?, ?, ?, ?, ?) ON CONFLICT (teacher, topic) "
                    "DO UPDATE SET taught_at=excluded.taught_at, explanation=excluded.explanation, tries=tries+1, passed=0, state='taught'",
                    (self.teacher, word, lesson["why"], now, explanation))
        return {"word": word, "kind": lesson["kind"], "new": new, "links": links, "felt": felt, "dimensions": said["dimensions"]}

    def _store(self, word: str, kind: str, entry: dict, contexts: list, new: bool, now: float) -> list:
        from titan_hcl.logic.language_teacher import LanguageTeacher
        if new:
            near = [f for f in self._felt([w for w, _ in entry["associations"]]).values()]
            felt = [sum(v) / len(near) for v in zip(*near)] if near else [0.5] * 130
            self._write("vocabulary", "INSERT INTO vocabulary (word, word_type, stage, felt_tensor, confidence, times_encountered, "
                        "times_produced, learning_phase, created_at) VALUES (?, ?, 1, ?, 0.15, 1, 0, 'contextual', ?)",
                        (word, kind, json.dumps(felt), now))
        row = self._read("SELECT felt_tensor, sensory_context, meaning_contexts, cross_modal_conf FROM vocabulary WHERE word=?", (word,))[0]
        felt = _list(row[0]) or [0.5] * 130
        for name, level in entry["dimensions"].items():
            at = LanguageTeacher._DIM_MAP[name]
            felt[at] = felt[at] * (1 - PLASTICITY) + level * PLASTICITY
        where = _list(row[1])
        where += [c for c in contexts if c not in where]
        self._write("vocabulary", "UPDATE vocabulary SET felt_tensor=?, sensory_context=?, meaning_contexts=?, cross_modal_conf=? WHERE word=?",
                    (json.dumps(felt), json.dumps(where[-10:]), json.dumps((_list(row[2]) + [entry])[-5:]),
                     min(1.0, (row[3] or 0.0) + min(0.1, 0.02 * len(entry["dimensions"]))), word))
        return felt

    def _felt(self, words: list) -> dict:
        rows = self._read(f"SELECT word, felt_tensor FROM vocabulary WHERE word IN ({','.join('?' * len(words))})", list(words))
        return {w: f for w, text in rows if len(f := _list(text)) >= 65}

    # ── asking ──────────────────────────────────────────────────────────────────────────────────────

    def question(self, word: str, taught: bool, words: dict | None = None) -> dict | None:
        """Four words of one kind, one of them a close relative. All four taught or all four not, so that gives nothing
        away.
        """
        words = words or self._words()
        near, against = lexicon.close(word), lexicon.opposite(word)
        relatives = [w for w in near & words.keys() if words[w]["kind"] in OPEN_KINDS and (words[w]["links"] or not taught)]
        random.shuffle(relatives)
        for right in relatives:
            others = [w for w, v in words.items() if w not in near and w not in against and w not in (word, right)
                      and v["kind"] == words[right]["kind"] and bool(v["links"]) == bool(words[right]["links"])
                      and w not in words[word]["links"] and word not in v["links"]]
            if len(others) >= 3:
                candidates = random.sample(sorted(others), 3) + [right]
                random.shuffle(candidates)
                return {"candidates": candidates, "expected": right}
        return None

    def choose(self, word: str, among: list) -> tuple[str, str]:
        """His own answer, from what is stored in him, and what it came from."""
        words = self._words()
        linked = collections.Counter(x for v in words.values() for x in v["links"])

        def around(w, without):
            bag = {x: 1.0 for x in words[w]["links"]}
            for x in words[w]["said"]:
                bag.setdefault(x, BY_EXPLANATION)
            for x in list(words[w]["links"]):
                for y in words.get(x, {}).get("links", ()):
                    if x not in without:
                        bag.setdefault(y, ONE_STEP_FURTHER)
            return {x: v for x, v in bag.items() if x not in without and x != w}

        mine = around(word, set(among))
        common = {}
        for c in among:
            theirs = around(c, {word})
            common[c] = sum(mine[x] * theirs[x] / math.log(2 + linked[x]) for x in mine if x in theirs)
        best = max(common.values())
        if best > 0 and sum(v == best for v in common.values()) == 1:
            return max(common, key=common.get), "meaning"
        from titan_hcl.logic.word_selector import _cosine_sim
        felt = self._felt([word, *among])
        left = [c for c in among if common[c] == best]
        random.shuffle(left)
        return max(left, key=lambda c: _cosine_sim(felt[word], felt[c]) if word in felt and c in felt else -1.0), "feeling"

    def ask_due(self, now: float, woke_at: float) -> list[dict]:
        """At most one question about a lesson, and with it one about a word nobody taught. The caller asks only when he
        is awake.
        """
        due = self._read("SELECT id, topic, taught_at, passed, tries FROM lessons WHERE teacher=? AND state='taught' ORDER BY taught_at",
                         (self.teacher,))
        due = [d for d in due if (woke_at > d[2] if d[3] == 0 else now >= d[2] + ASK_AFTER[d[3]])]
        if not due:
            return []
        words = self._words()
        for lesson_id, word, _, passed, tries in due:
            asked = self.question(word, True, words) if word in words else None
            if asked is None:
                continue                                    # no fair question yet: it waits
            done = [self._ask(word, asked, passed + 1, lesson_id, now)]
            passed, state = ((passed + 1, "kept" if passed + 1 == len(ASK_AFTER) else "taught") if done[0]["right"]
                             else (passed, "again" if tries < TRIES else "stuck"))
            self._write("lessons", "UPDATE lessons SET passed=?, state=? WHERE id=?", (passed, state, lesson_id))
            self._write("vocabulary", "UPDATE vocabulary SET confidence = CASE WHEN ? THEN confidence + ? * (1.0 - confidence) "
                        "ELSE confidence * ? END WHERE word=?", (done[0]["right"], UP, DOWN, word))
            given = {t for t, in self._read("SELECT topic FROM lessons")}
            others = [w for w in self._untaught(words) if w not in given]
            random.shuffle(others)
            for other in others:
                if (asked := self.question(other, False, words)):
                    done.append(self._ask(other, asked, done[0]["round"], None, now))
                    break
            return done
        return []

    def _ask(self, word: str, asked: dict, round_: int, lesson_id: int | None, now: float) -> dict:
        answer, how = self.choose(word, asked["candidates"])
        right = answer == asked["expected"]
        self._write("lesson_checks", "INSERT INTO lesson_checks (lesson_id, topic, round, asked_at, candidates, expected, answer, is_right, "
                    "answered_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (lesson_id, word, round_, now, json.dumps(asked["candidates"]), asked["expected"], answer, int(right), how))
        logger.info("[LESSON_CHECK] %s '%s' (round %d): %s → '%s', %s, from his %s", "taught" if lesson_id else "untaught", word, round_,
                    "/".join(asked["candidates"]), answer, "right" if right else f"wrong, it was '{asked['expected']}'", how)
        return {"topic": word, "taught": lesson_id is not None, "round": round_, "right": right, "answer": answer}

    # ── the week ────────────────────────────────────────────────────────────────────────────────────

    def week_is_over(self, now: float) -> bool:
        first = self._read("SELECT min(taught_at) FROM lessons")[0][0]
        return first is not None and now >= first + 7 * DAY

    def week(self, now: float) -> str:
        """What the Maker reads once a week, in plain words."""
        since = now - 7 * DAY
        lessons = self._read("SELECT topic, why, state, passed FROM lessons WHERE taught_at >= ?", (since,))
        checks = self._read("SELECT lesson_id IS NOT NULL, round, is_right, topic FROM lesson_checks WHERE asked_at >= ? ORDER BY asked_at",
                            (since,))

        def score(taught, rounds=(1, 2, 3)):
            marks = [r for t, n, r, _ in checks if t == taught and n in rounds]
            return f"{sum(marks)} of {len(marks)}" + (f" ({100 * sum(marks) // len(marks)} %)" if marks else "")

        learned = [w for t, n, r, w in checks if t and n == 1 and r]
        wishes = sum(why == "wish" for _, why, _, _ in lessons)
        waiting = sum(state == "taught" and passed == 0 for _, _, state, passed in lessons)
        stuck = self._read("SELECT count(*) FROM lessons WHERE state='stuck'")[0][0]
        lines = [
            "📖 What I learned this week",
            f"Taught: {len(lessons)} word{'s' * (len(lessons) != 1)}, {wishes} of them my own wish.",
            f"Asked what they mean: {score(True)} right. Words nobody taught me: {score(False)}. Pure luck gives 25 %.",
            f"After a dream {score(True, (1,))}, after three days {score(True, (2,))}, after two weeks {score(True, (3,))}.",
            f"Forgotten: {sum(t and n > 1 and not r for t, n, r, _ in checks)}. Still waiting for a question: {waiting}. Stuck: {stuck}.",
        ]
        if learned:
            lines.append("New in me: " + ", ".join(dict.fromkeys(learned[-12:])) + ".")
        return "\n".join(lines)
