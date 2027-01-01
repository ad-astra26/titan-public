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

from titan_hcl.logic import a_painters_lesson, felt_words, lexicon
from titan_hcl.logic.sentence_judge import missed_words

logger = logging.getLogger("titan.lesson_book")

DAY = 86400.0
KINDS = ("relative", "opposite", "word", "explanation")     # one for each round; the last round takes any
DREAMS_BETWEEN = (1, 1, 2, 4, 22)           # so he is asked after his 1st, 2nd, 4th, 8th and 30th dream
SETTLED = 4                                 # right in each kind
TRIES = 3
WISH_EVERY = 3
TAUGHT = frozenset({"SIMILAR", "OPPOSITE", "COMPONENT", "SEQUENCE", "CAUSE_EFFECT"})      # what a teacher says; not "used together"
OPEN_KINDS = ("noun", "verb", "adjective", "adverb")
BY_EXPLANATION, ONE_STEP_FURTHER = 0.5, 0.3
UP, DOWN = 0.3, 0.7                         # a right answer closes this share of the gap to 1; a wrong one leaves this share
LEAST_LINKS = 2
KNOWN_IN_AN_EXPLANATION = 2                 # with fewer words of his own in it, it tells him nothing

_TABLES = """
CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT, teacher TEXT NOT NULL, topic TEXT NOT NULL, why TEXT NOT NULL, taught_at REAL NOT NULL,
    tries INTEGER NOT NULL DEFAULT 1, passed INTEGER NOT NULL DEFAULT 0, state TEXT NOT NULL DEFAULT 'taught', explanation TEXT,
    due_dream INTEGER, UNIQUE (teacher, topic));
CREATE TABLE IF NOT EXISTS lesson_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, lesson_id INTEGER, topic TEXT NOT NULL, round INTEGER NOT NULL, asked_at REAL NOT NULL,
    candidates TEXT NOT NULL, expected TEXT NOT NULL, answer TEXT NOT NULL, is_right INTEGER NOT NULL, answered_by TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'relative', text TEXT);
"""
_CAME_LATER = (("lessons", "due_dream INTEGER"), ("lesson_checks", "kind TEXT NOT NULL DEFAULT 'relative'"), ("lesson_checks", "text TEXT"))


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
        self._read_to_him: tuple = (None, {})
        con = sqlite3.connect(db_path, timeout=5.0)
        try:
            con.executescript(_TABLES)
            for table, column in _CAME_LATER:
                if column.split()[0] not in {r[1] for r in con.execute(f"PRAGMA table_info({table})")}:
                    con.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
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

    def repeat(self) -> dict | None:
        """The word he missed that has waited longest for another lesson."""
        for topic, said in self._read("SELECT topic, explanation FROM lessons WHERE teacher=? AND state='again' ORDER BY taught_at", (self.teacher,)):
            if topic not in self._refused:
                return {"topic": topic, "why": "again", "earlier": said}
        return None

    def calls(self, since: float) -> int:
        """How often a teacher has spoken with him since then, and how often a model was asked for the lessons of his
        visitors.
        """
        visitors = a_painters_lesson.calls(since)
        if not self._read("SELECT 1 FROM sqlite_master WHERE name='teacher_sessions'"):
            return visitors
        return visitors + self._read("SELECT count(*) FROM teacher_sessions WHERE timestamp >= ?", (since,))[0][0]

    def next_lesson(self) -> dict | None:
        """What did not stick comes first, every third lesson is his own wish, else the word he needs most."""
        words = self._words()
        given = [t for t, in self._read("SELECT topic FROM lessons WHERE teacher=?", (self.teacher,))]
        lesson = self.repeat()
        done = {*given} | self._refused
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

    def _untaught(self, words: dict) -> list[str]:
        """Words without a meaning that he could be asked about: they have a close relative among his words, or an
        explanation he can follow.
        """
        return [w for w, v in words.items() if v["kind"] in OPEN_KINDS and not v["links"]
                and (lexicon.close(w) & words.keys() or self._explained(w, words))]

    def _wish(self, words: dict) -> dict | None:
        """A word that would have said what he felt, twice at least; else the one he met most often, reading or being
        talked to. Only single words leave those texts.
        """
        def can_learn(word):
            return (word not in words and word not in self._refused and not lexicon.is_closed(word) and lexicon.kind_of(word) in OPEN_KINDS
                    and lexicon.close(word) & words.keys())
        for word in missed_words(self.db_path):
            if can_learn(word):
                return {"topic": word, "why": "wish"}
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
            if can_learn(word):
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
        entry = {"type": "lesson", "associations": [list(x) for x in links.items()],
                 "explanation": explanation, "timestamp": now}
        new = word not in words
        felt = self._store(word, lesson["kind"], entry, said["contexts"], new, now)
        self._write("lessons",
                    "INSERT INTO lessons (teacher, topic, why, taught_at, explanation) VALUES (?, ?, ?, ?, ?) ON CONFLICT (teacher, topic) "
                    "DO UPDATE SET taught_at=excluded.taught_at, explanation=excluded.explanation, tries=tries+1, state='taught', due_dream=NULL",
                    (self.teacher, word, lesson["why"], now, explanation))
        return {"word": word, "kind": lesson["kind"], "new": new, "links": links, "felt": felt}

    def _store(self, word: str, kind: str, entry: dict, contexts: list, new: bool, now: float) -> list:
        if new:
            near = self._points([w for w, _ in entry["associations"]])
            felt = [sum(v) / len(near) for v in zip(*near)] if near else [0.5] * 130
            self._write("vocabulary", "INSERT INTO vocabulary (word, word_type, stage, felt_tensor, confidence, times_encountered, "
                        "times_produced, learning_phase, created_at) VALUES (?, ?, 1, ?, 0.15, 1, 0, 'contextual', ?)",
                        (word, kind, json.dumps(felt), now))
        row = self._read("SELECT felt_tensor, sensory_context, meaning_contexts, cross_modal_conf FROM vocabulary WHERE word=?", (word,))[0]
        where = _list(row[1])
        where += [c for c in contexts if c not in where]
        self._write("vocabulary", "UPDATE vocabulary SET sensory_context=?, meaning_contexts=?, cross_modal_conf=? WHERE word=?",
                    (json.dumps(where[-10:]), json.dumps((_list(row[2]) + [entry])[-5:]),
                     min(1.0, (row[3] or 0.0) + min(0.1, 0.02 * len(entry["associations"]))), word))
        return _list(row[0]) or [0.5] * 130

    def _points(self, words: list) -> list:
        """Where these words lie in his state space (`felt_tensor`, read by CGN). What a word feels like is `feeling`."""
        rows = self._read(f"SELECT felt_tensor FROM vocabulary WHERE word IN ({','.join('?' * len(words))})", list(words))
        return [f for text, in rows if len(f := _list(text)) >= 65]

    def _feelings(self, words: list) -> dict:
        rows = self._read(f"SELECT word, feeling FROM vocabulary WHERE word IN ({','.join('?' * len(words))})", list(words))
        return {w: f for w, text in rows if (f := felt_words.feeling(text)) is not None}

    # ── asking ──────────────────────────────────────────────────────────────────────────────────────

    def _his_words_in(self, text: str, words: dict) -> set:
        """What he can follow of a text: his own words in it, also where they stand in another form."""
        found = (next((f for f in lexicon.forms_of(w) if f in words), None) for w in re.findall(r"[a-z]+", text.lower()) if not lexicon.is_closed(w))
        return {w for w in found if w}

    def _explained(self, word: str, words: dict) -> list:
        """The dictionary's explanations he can be asked with, each with the words of it he knows."""
        if self._read_to_him[0] != words.keys():
            self._read_to_him = (set(words), {})
        kept = self._read_to_him[1]
        if word not in kept:
            names_it = re.compile(r"\b" + re.escape(word[:max(4, len(word) - 2)]))
            kept[word] = [(text, knows) for text in lexicon.explanations(word, words[word]["kind"]) if not names_it.search(text.lower())
                          and len(knows := self._his_words_in(text, words)) >= KNOWN_IN_AN_EXPLANATION]
        return kept[word]

    def question(self, word: str, taught: bool, words: dict | None = None, kinds: tuple = KINDS, had: frozenset = frozenset()) -> dict | None:
        """The first of these kinds that can be asked fairly, one he has not had for this word if there is one. `had`:
        (kind, expected).
        """
        words = words or self._words()
        possible = [q for kind in kinds if word in words for q in self._questions(kind, word, taught, words, had)]
        for q in possible:
            if (q["kind"], q["expected"]) not in had and ("relative", q["expected"]) not in had:
                return q
        if not possible:
            return None
        once_more = possible[0]
        return {**once_more, "kind": "relative"} if once_more["expected"] in lexicon.close(word) else once_more

    def _questions(self, kind: str, word: str, taught: bool, words: dict, had: frozenset):
        """Four candidates of one kind, one of them right. All four taught or all four not, so that gives nothing away."""
        near, against = lexicon.close(word), lexicon.opposite(word)

        def others(like: str, but=()) -> list:
            return sorted(w for w, v in words.items() if w not in near and w not in against and w not in (word, like) and w not in but
                          and v["kind"] == words[like]["kind"] and bool(v["links"]) == bool(words[like]["links"]))

        def mixed(right, wrong: list) -> list:
            return random.sample([right, *random.sample(wrong, 3)], 4)

        if kind in ("relative", "opposite"):
            for family in ((against, near) if kind == "opposite" else (near,)):
                for right in random.sample(sorted(family & words.keys()), len(family & words.keys())):
                    if words[right]["kind"] not in OPEN_KINDS or taught and not words[right]["links"]:
                        continue
                    wrong = [w for w in others(right) if w not in words[word]["links"] and word not in words[w]["links"]]
                    if len(wrong) >= 3:
                        yield {"kind": kind, "text": None, "candidates": mixed(right, wrong), "expected": right}
            return
        for text, knows in random.sample(self._explained(word, words), len(self._explained(word, words))):
            if kind == "word":
                wrong, right = others(word, knows), word
            else:
                right = text
                wrong = [t for w in others(word) for t, theirs in self._explained(w, words)[:1] if word not in theirs and t != text]
            if len(wrong) >= 3:
                yield {"kind": kind, "text": text if kind == "word" else None, "candidates": mixed(right, wrong), "expected": right}

    def choose(self, word: str, asked: dict) -> tuple[str, str]:
        """His own answer, from what is stored in him, and what it came from. He is not told which answer is expected."""
        words, among, kind = self._words(), asked["candidates"], asked["kind"]
        linked = collections.Counter(x for v in words.values() for x in v["links"])

        def around(w, without=()):
            bag = {x: 1.0 for x in words[w]["links"]}
            for x in words[w]["said"]:
                bag.setdefault(x, BY_EXPLANATION)
            for x in list(words[w]["links"]):
                for y in words.get(x, {}).get("links", ()):
                    if x not in without:
                        bag.setdefault(y, ONE_STEP_FURTHER)
            return {x: v for x, v in bag.items() if x not in without and x != w}

        def shared(mine, theirs):
            return sum(mine[x] * theirs[x] / math.log(2 + linked[x]) for x in mine if x in theirs)

        def follows(w, knows):
            """How much of an explanation belongs to what this word means to him."""
            mine = around(w)
            return (sum(mine.get(x, 0.0) / math.log(2 + linked[x]) for x in knows)
                    + 0.5 * sum(shared(mine, around(x)) for x in knows) / math.sqrt(max(1, len(knows))))

        if kind == "word":
            knows = self._his_words_in(asked["text"], words)
            common = {c: follows(c, knows) for c in among}
            felt_as = {c: ([c], knows) for c in among}
        elif kind == "explanation":
            read = {c: self._his_words_in(c, words) for c in among}
            common = {c: follows(word, read[c]) / math.sqrt(max(1, len(read[c]))) for c in among}
            felt_as = {c: ([word], read[c]) for c in among}
        else:
            mine = around(word, set(among))
            common = {c: shared(mine, around(c, {word})) for c in among}
            felt_as = {c: ([word], [c]) for c in among}
        best = max(common.values())
        if best > 0 and sum(v == best for v in common.values()) == 1:
            return max(common, key=common.get), "meaning"
        felt = self._feelings(sorted({w for pair in felt_as.values() for side in pair for w in side}))

        def alike(c):
            sides = [[felt[w] for w in side if w in felt] for side in felt_as[c]]
            return felt_words.likeness(*(sum(side) for side in sides)) if all(sides) else -1.0
        left = [c for c in among if common[c] == best]
        random.shuffle(left)
        return max(left, key=alike), "feeling"

    def ask_due(self, now: float, dream: int) -> list[dict]:
        """At most one question about a lesson, and with it one of the same kind about a word nobody taught. `dream`: how
        many dreams he has had; 0 = not known yet. The caller asks only when he is awake.
        """
        if dream <= 0:
            return []
        furthest = dream + max(DREAMS_BETWEEN)              # further away than that: his count was lost and began again
        if self._read("SELECT 1 FROM lessons WHERE state='taught' AND (due_dream IS NULL OR due_dream > ?)", (furthest,)):
            self._write("lessons", "UPDATE lessons SET due_dream=? WHERE state='taught' AND (due_dream IS NULL OR due_dream > ?)", (dream + 1, furthest))
        due = self._read("SELECT id, topic, passed, tries FROM lessons WHERE teacher=? AND state='taught' AND due_dream <= ? ORDER BY due_dream, taught_at",
                         (self.teacher, dream))
        words = self._words() if due else {}
        for lesson_id, word, passed, tries in due:
            kinds = KINDS[passed:] + KINDS[:passed] if passed < len(KINDS) else tuple(random.sample(KINDS, len(KINDS)))
            had = frozenset(self._read("SELECT CASE kind WHEN 'opposite' THEN 'relative' ELSE kind END, expected FROM lesson_checks WHERE lesson_id=? AND is_right", (lesson_id,)))
            asked = self.question(word, True, words, kinds, had)
            if asked is None:
                continue                                    # no fair question yet: it waits
            done = [self._ask(word, asked, passed + 1, lesson_id, now)]
            if done[0]["right"]:
                passed += 1
                kept = passed == len(DREAMS_BETWEEN)
                self._write("lessons", "UPDATE lessons SET passed=?, tries=1, state=?, due_dream=? WHERE id=?",
                            (passed, "kept" if kept else "taught", None if kept else dream + DREAMS_BETWEEN[passed], lesson_id))
            else:
                self._write("lessons", "UPDATE lessons SET state=? WHERE id=?", ("again" if tries < TRIES else "stuck", lesson_id))
            self._write("vocabulary", "UPDATE vocabulary SET confidence = CASE WHEN ? THEN confidence + ? * (1.0 - confidence) "
                        "ELSE confidence * ? END WHERE word=?", (done[0]["right"], UP, DOWN, word))
            given = {t for t, in self._read("SELECT topic FROM lessons")}
            others = [w for w in self._untaught(words) if w not in given]
            random.shuffle(others)
            for other in others:
                if (beside := self.question(other, False, words, (asked["kind"],))):
                    done.append(self._ask(other, beside, done[0]["round"], None, now))
                    break
            return done
        return []

    def _ask(self, word: str, asked: dict, round_: int, lesson_id: int | None, now: float) -> dict:
        answer, how = self.choose(word, asked)
        right = answer == asked["expected"]
        self._write("lesson_checks", "INSERT INTO lesson_checks (lesson_id, topic, round, asked_at, candidates, expected, answer, is_right, "
                    "answered_by, kind, text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (lesson_id, word, round_, now, json.dumps(asked["candidates"]), asked["expected"], answer, int(right), how, asked["kind"],
                     asked["text"]))
        logger.info("[LESSON_CHECK] %s '%s' (round %d, %s%s): %s → '%s', %s, from his %s", "taught" if lesson_id else "untaught", word, round_,
                    asked["kind"], f" for \"{asked['text']}\"" if asked["text"] else "", " / ".join(asked["candidates"]), answer,
                    "right" if right else f"wrong, it was '{asked['expected']}'", how)
        return {"topic": word, "taught": lesson_id is not None, "round": round_, "kind": asked["kind"], "right": right, "answer": answer}

    # ── the week ────────────────────────────────────────────────────────────────────────────────────

    def week_is_over(self, now: float) -> bool:
        first = self._read("SELECT min(taught_at) FROM lessons")[0][0]
        return first is not None and now >= first + 7 * DAY

    def week(self, now: float) -> str:
        """What the Maker reads once a week, in plain words."""
        since = now - 7 * DAY
        lessons = self._read("SELECT topic, why, state, passed FROM lessons WHERE taught_at >= ?", (since,))
        checks = self._read("SELECT lesson_id IS NOT NULL, round, is_right, topic, kind FROM lesson_checks WHERE asked_at >= ? ORDER BY asked_at",
                            (since,))
        late = len(DREAMS_BETWEEN)

        def score(taught, fits=lambda round_, kind: True):
            marks = [r for t, n, r, _, k in checks if t == taught and fits(n, k)]
            return f"{sum(marks)} of {len(marks)}" + (f" ({100 * sum(marks) // len(marks)} %)" if marks else "")

        def of(kind):
            return score(True, lambda _, k: k == kind)

        learned = [w for t, n, r, w, _ in checks if t and n == 1 and r]
        wishes = sum(why == "wish" for _, why, _, _ in lessons)
        waiting = sum(state == "taught" and passed == 0 for _, _, state, passed in lessons)
        settled, stuck = self._read("SELECT coalesce(sum(passed >= ?), 0), coalesce(sum(state = 'stuck'), 0) FROM lessons", (SETTLED,))[0]
        lines = [
            "📖 What I learned this week",
            f"Taught: {len(lessons)} word{'s' * (len(lessons) != 1)}, {wishes} of them my own wish.",
            f"Asked what they mean: {score(True)} right. Words nobody taught me: {score(False)}. Pure luck gives 25 %.",
            f"A close word {of('relative')}, its opposite or another close one {of('opposite')}, the word for an explanation {of('word')}, "
            f"the explanation of a word {of('explanation')}.",
            f"Settled so far, right four times: {settled}. Asked again after 30 dreams: {score(True, lambda n, _: n == late)}.",
            f"Still waiting for a question: {waiting}. Stuck: {stuck}.",
        ]
        if learned:
            lines.append("New in me: " + ", ".join(dict.fromkeys(learned[-12:])) + ".")
        return "\n".join(lines)
