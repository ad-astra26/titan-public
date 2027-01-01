"""The record of his inner life: once a minute one line says how each part of him stood, what came in from his
senses, how far his messengers and hormones were from their normal, and what he was doing.
"""
from __future__ import annotations

import importlib
import json
import logging
import re
import sqlite3
import threading
import time
import zlib
from collections import deque
from contextlib import closing
from pathlib import Path

import msgpack
import numpy as np

from titan_hcl import bus
from titan_hcl.core.shadow_data_dir import resolve_data_path
from titan_hcl.core.state_registry import RegistrySpec, StateRegistryReader, resolve_shm_root
from titan_hcl.logic.felt_lately import talks, texts
from titan_hcl.logic.hormonal_shm_reader import HORMONE_NAMES
from titan_hcl.logic.said_to_him import SaidToHim
from titan_hcl.utils.silent_swallow import swallow_warn

logger = logging.getLogger(__name__)

MINUTE_S = 60.0     # one line
LOOK_S = 1.0        # his matrices forget within a second or so: sixty looks tell the minute's mean to a tenth of its swing
SENSES_S = 5.0      # the raw signals are slower and larger
LATE_S = 120.0      # when all rows of a minute's acts are in
MOST_SENSES = 2000  # a signal named after a person or a number would add names for ever

PARTS = {"inner_body": 5, "inner_mind": 15, "inner_spirit": 45, "outer_body": 5, "outer_mind": 15, "outer_spirit": 45}
MESSENGERS = ("DA", "5HT", "NE", "ACh", "Endorphin", "GABA")
URGES = ("SPEAK", "ART", "MUSIC", "SOCIAL", "KIN_SENSE", "LONGING")
FELT = [f"{part}.{i}" for part, n in PARTS.items() for i in range(n)]
FIXED = {"felt": FELT, "swing": FELT, "balance": list(PARTS), "messengers": MESSENGERS, "normal": MESSENGERS, "sensitivity": MESSENGERS,
         "hormones": HORMONE_NAMES, "threshold": HORMONE_NAMES, "urges": URGES}

# word, database, table, column of the moment, further condition, what goes with the word
_ACTS = (
    ("learns a word", "episodic_memory", "episodic_memory", "created_at", "event_type = 'word_learned'", "description"),
    ("makes a picture", "inner_memory", "creative_works", "timestamp", "work_type = 'art'", "assessment_score"),
    ("makes music", "inner_memory", "creative_works", "timestamp", "work_type = 'audio'", "assessment_score"),
    ("says a sentence of his own", "inner_memory", "creative_journal", "timestamp", "action_type = 'speak'", "NULL"),
    ("has a lesson", "inner_memory", "teacher_sessions", "timestamp", "1", "mode"),
    ("looks something up", "inner_memory", "action_chains", "timestamp", "helper = 'web_search'", "NULL"),
    ("understands a topic", "inner_memory", "knowledge_concepts", "created_at", "1", "topic"),
    ("looks at himself", "inner_memory", "self_insights", "timestamp", "1", "sub_mode"),
    ("practises code", "inner_memory", "coding_exercises", "timestamp", "1", "concept"),
)
_NOT_A_SENSE = re.compile(r"(^|[._])(ts|timestamp|created_at|last_\w*_time|epoch_id|current_epoch_id|schema_version)$|\.config\.")


def _slot_of(part: str) -> RegistrySpec:
    """The slot with the raw signals of a part, by its writer's own definition: with another size or version it does
    not open.
    """
    at = importlib.import_module(f"titan_hcl.logic.{part}_sensor_refresh")
    return RegistrySpec(name=at.SLOT_NAME, dtype=np.dtype("uint8"), shape=(at.MAX_PAYLOAD_BYTES,), schema_version=at.SCHEMA_VERSION, variable_size=True)


def signals(part: str, source) -> dict[str, float]:
    """The numbers in what is sent to a part. Text, clock times and lists of his works and memories are left out."""
    found: dict[str, float] = {}

    def walk(value, name):
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(inner, f"{name}.{key}")
        elif isinstance(value, (list, tuple)):
            if len(value) <= 64 and all(isinstance(v, (int, float)) for v in value):
                for i, inner in enumerate(value):
                    walk(inner, f"{name}.{i}")
        elif isinstance(value, (bool, int, float)) and not _NOT_A_SENSE.search(name):
            found[name] = float(value)
    walk(source, part)
    return found


def acts(start: float, end: float, newest: int = 5000) -> list[tuple[float, list]]:
    """Everything he did between two moments, with its moment, in the order it happened; looked for among the
    `newest` rows of each table. Raises when a database cannot be read: the caller tries again later.
    """
    did = [(at, ["talks", who]) for at, who, _ in talks(start, end)]
    for word, base, table, moment, condition, extra in _ACTS:
        path = resolve_data_path(f"{base}.db")
        if not Path(path).exists():
            continue
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)) as c:
            rows = c.execute(f"SELECT {moment}, {extra} FROM {table} WHERE id > (SELECT MAX(id) FROM {table}) - ? AND {condition} "
                             f"AND {moment} >= ? AND {moment} < ?", (newest, start, end)).fetchall()
        for at, more in rows:
            if word == "learns a word":
                known = re.search(r"'([^']+)'", more or "")
                more = known[1] if known else None
            did.append((at, [word, more]))
    return sorted(did, key=lambda d: d[0])


def brought_to_him(start: float, end: float) -> list[tuple]:
    """What each message said to him between two moments brought him, without its words."""
    said = texts(start, end)
    ear = SaidToHim.before(start) if said else None
    lines = [(at, who, ear.brings(text)) for at, who, text in said]
    return [(at, who, h.known, h.words, None if h.felt is None else h.felt.astype("<f4").tobytes()) for at, who, h in lines]


def balance_of(x: np.ndarray) -> list[float]:
    """How much each part of him is of one piece (1 = all its values alike), mean over the looks."""
    edges = np.cumsum([0, *PARTS.values()])
    return [float(np.mean(1 - x[:, a:b].var(1) / 0.25)) for a, b in zip(edges, edges[1:])]


def whose_wish(act: dict) -> tuple:
    """When the wish began that an act of his fulfils, and what asked for it: a drive, or a part of him out of
    balance. (None, None): nobody told.
    """
    imbalance = act.get("asked_by")
    if act.get("wish") or not imbalance:
        return act.get("wish"), act.get("drive")
    return imbalance["at"], f"{imbalance['layer']} out of balance"


class FeltRecord:
    def __init__(self, bank, titan_id: str | None = None):
        self.bank, self.path = bank, resolve_data_path("felt_record.db")
        root = resolve_shm_root(titan_id)
        self._senses = {part: StateRegistryReader(_slot_of(part), root) for part in PARTS}
        from titan_hcl.logic.hormonal_shm_reader import NNS_HORMONAL_STATE
        self._hormones = StateRegistryReader(NNS_HORMONAL_STATE, root)
        self._names: dict[str, int] = {}
        self._pulses = None
        self._stop = threading.Event()
        self._thread = None
        self._heard_of: deque = deque(maxlen=1000)      # wishes and acts the worker was told of, until this thread writes them down
        with closing(self._open()) as c, c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("""CREATE TABLE IF NOT EXISTS record(minute REAL PRIMARY KEY, epoch INTEGER, looks INTEGER, asleep REAL, meditating REAL, life_force REAL,
                great_pulses INTEGER, felt BLOB, swing BLOB, balance BLOB, messengers BLOB, normal BLOB, sensitivity BLOB, hormones BLOB, threshold BLOB,
                urges BLOB, senses BLOB, doing TEXT)""")
            c.execute("CREATE INDEX IF NOT EXISTS record_open ON record(minute) WHERE doing IS NULL")
            c.execute("""CREATE TABLE IF NOT EXISTS wishes(at REAL, asked_by TEXT, because TEXT, strength REAL, became TEXT, act TEXT, ended REAL,
                PRIMARY KEY (at, asked_by))""")
            c.execute("CREATE TABLE IF NOT EXISTS heard(at REAL, who TEXT, known INTEGER, words INTEGER, felt BLOB, PRIMARY KEY (at, who))")
            c.execute("""CREATE TABLE IF NOT EXISTS answers(at REAL, who TEXT, kind TEXT, drive TEXT, wish REAL, to_work TEXT, file TEXT, measured BLOB,
                PRIMARY KEY (at, who))""")
            # of a picture somebody brought: what it said to him, and what was added to his body and mind (`what_a_picture_says.py`). Nothing: nothing was.
            for column in {"said", "push"} - {row[1] for row in c.execute("PRAGMA table_info(answers)")}:
                c.execute(f"ALTER TABLE answers ADD COLUMN {column} BLOB")
            c.execute("CREATE INDEX IF NOT EXISTS answers_who ON answers(who, at)")
            c.execute("CREATE TABLE IF NOT EXISTS names(block TEXT, place INTEGER, name TEXT, PRIMARY KEY (block, place))")
            c.executemany("INSERT OR IGNORE INTO names VALUES (?, ?, ?)", [(block, i, n) for block, names in FIXED.items() for i, n in enumerate(names)])
            self._names = dict(c.execute("SELECT name, place FROM names WHERE block = 'senses'"))
        self._begin(None)

    def _open(self):
        return sqlite3.connect(self.path, timeout=10.0)

    def start(self) -> "FeltRecord":
        self._thread = threading.Thread(target=self._run, daemon=True, name="felt-record")
        self._thread.start()
        logger.info("[FeltRecord] one line a minute into %s", self.path)
        return self

    def stop(self) -> None:
        """The minute that is not over is not written: a part of a minute is not a minute."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def hear(self, msg: dict) -> None:
        """A drive of his fired, an act of his is over, or a work was seen or heard. Called by the worker's own loop, so
        it only remembers.
        """
        self._heard_of.append(msg)

    def _write_down_what_was_told(self) -> None:
        lines, answers = [], []
        while self._heard_of:
            msg = self._heard_of.popleft()
            it = msg.get("payload") or {}
            if msg.get("type") == bus.ANSWER_OBSERVED:
                answers.append((*(it.get(k) for k in ("at", "who", "kind", "drive", "wish", "to_work", "file")),
                                *(None if it.get(k) is None else np.asarray(it[k], "<f4").tobytes() for k in ("measured", "said", "push"))))
                continue
            if msg.get("type") == bus.EXPRESSION_FIRED:
                lines.append((it["ts"], it["composite"], None, it.get("urge"), None, None, None))
                continue
            end = ("done" if it.get("success") else "failed", it.get("helper"), it.get("ts"))
            wish, drive = whose_wish(it)
            if wish:
                imbalance = {} if it.get("wish") else it["asked_by"]
                because = imbalance.get("dims") or it.get("because")
                lines.append((wish, drive, json.dumps(because) if because else None, imbalance.get("urgency", it.get("urge")), *end))
        if answers:
            with closing(self._open()) as c, c:
                c.executemany("""INSERT OR REPLACE INTO answers (at, who, kind, drive, wish, to_work, file, measured, said, push)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", answers)
        if lines:
            with closing(self._open()) as c, c:      # an act can be told of before its wish: whichever comes second completes the line
                c.executemany("""INSERT INTO wishes VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (at, asked_by) DO UPDATE SET
                    became = COALESCE(excluded.became, became), because = COALESCE(excluded.because, because), act = COALESCE(excluded.act, act), ended = COALESCE(excluded.ended, ended)""", lines)

    def _begin(self, minute) -> None:
        self._minute, self._felt, self._heard, self._states, self._next_senses = minute, [], {}, [], 0.0

    def _run(self) -> None:
        while not self._stop.wait(LOOK_S):
            try:
                self._write_down_what_was_told()
                self.look(time.time())
            except Exception as e:  # noqa: BLE001 — the record must never hold up his feelings
                swallow_warn("[FeltRecord] look or line failed", e, key="logic.felt_record.look", throttle=60)

    def look(self, now: float) -> None:
        minute = now // MINUTE_S * MINUTE_S
        if minute != self._minute:
            done = self._minute, self._felt, self._heard, self._states
            self._begin(minute)
            if done[0] is not None and done[1]:
                self._write(*done)
            self._add_what_he_did(now)
        parts = [getattr(self.bank, f"read_{part}_{n}d")() for part, n in PARTS.items()]
        if all(parts):
            self._felt.append(np.concatenate([np.asarray(p["values"], np.float32) for p in parts]))
        if now >= self._next_senses:
            self._next_senses = now + SENSES_S
            for part, reader in self._senses.items():
                raw = reader.read_variable()
                for name, value in (signals(part, msgpack.unpackb(raw, raw=False, strict_map_key=False)) if raw else {}).items():
                    total = self._heard.setdefault(name, [0.0, 0])
                    total[0] += value
                    total[1] += 1
            asleep, meditation = self.bank.read_dream_state() or {}, self.bank.read_meditation_state() or {}
            self._states.append((bool(asleep.get("is_dreaming")), bool((meditation.get("tracker") or {}).get("in_meditation"))))

    def _write(self, minute, felt, heard, states) -> None:
        x = np.stack(felt)
        silent = [part for part in PARTS if not any(name.startswith(part + ".") for name in heard)]
        if silent:
            swallow_warn("[FeltRecord] no signal could be read for", LookupError(", ".join(silent)), key="logic.felt_record.silent", throttle=60, first_warn_exc_info=False)
        now = (self.bank.read_neuromod() or {}).get("modulators") or {}
        try:
            normal = json.loads(Path(resolve_data_path("neuromodulator/neuromodulator_state.json")).read_text())
        except (OSError, ValueError):
            normal = {}
        hormones = self._hormones.read()
        hormones = np.full((len(HORMONE_NAMES), 2), np.nan) if hormones is None else hormones
        urges = (self.bank.read_expression_state() or {}).get("composites") or {}
        pulses = (self.bank.read_resonance_metadata() or {}).get("great_pulse_count")
        since = pulses - self._pulses if pulses is not None and self._pulses is not None and pulses >= self._pulses else None
        self._pulses = pulses
        fresh = [n for n in heard if n not in self._names][:max(0, MOST_SENSES - len(self._names))]
        fresh = {n: len(self._names) + i for i, n in enumerate(fresh)}
        names = {**self._names, **fresh}
        senses = np.full(len(names), np.nan, "<f4")
        for name, (total, count) in heard.items():
            if name in names:
                senses[names[name]] = total / count

        def block(values):
            return np.asarray([np.nan if v is None else v for v in values], "<f4").tobytes()
        with closing(self._open()) as c, c:
            c.executemany("INSERT INTO names VALUES ('senses', ?, ?)", [(place, n) for n, place in fresh.items()])
            c.execute(f"INSERT OR REPLACE INTO record VALUES ({','.join('?' * 18)})", (
                minute, self._epoch(minute + MINUTE_S), len(x), *(np.mean(states, 0).tolist() if states else (None, None)),
                (self.bank.read_life_force_state() or {}).get("total"), since, block(x.mean(0)), block(x.std(0)), block(balance_of(x)),
                block((now.get(m) or {}).get("level") for m in MESSENGERS), block((normal.get(m) or {}).get("setpoint") for m in MESSENGERS),
                block((normal.get(m) or {}).get("sensitivity") for m in MESSENGERS), block(hormones[:, 0]), block(hormones[:, 1]),
                block((urges.get(u) or {}).get("urge") for u in URGES), zlib.compress(senses.tobytes()), None))
        self._names = names

    @staticmethod
    def _epoch(end: float):
        """The number of his last epoch of the minute; through it everything can be read in his own time."""
        path = resolve_data_path("consciousness.db")
        if not Path(path).exists():
            return None
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)) as c:
            row = c.execute("SELECT epoch_id FROM epochs WHERE epoch_id > (SELECT MAX(epoch_id) FROM epochs) - 500 AND timestamp < ? ORDER BY epoch_id DESC LIMIT 1", (end,)).fetchone()
        return row[0] if row else None

    def _add_what_he_did(self, now: float) -> None:
        with closing(self._open()) as c, c:
            # Who brought a work knows the drive it answers, not when the wish began: it is the last one that was fulfilled before.
            c.execute("""UPDATE answers SET wish = (SELECT MAX(at) FROM wishes WHERE asked_by = drive AND ended <= answers.at)
                WHERE wish IS NULL AND drive IS NOT NULL AND at BETWEEN ? AND ?""", (now - 3600, now - LATE_S))
        with closing(self._open()) as c:
            open_minutes = [r[0] for r in c.execute("SELECT minute FROM record WHERE doing IS NULL AND minute <= ? ORDER BY minute", (now - LATE_S - MINUTE_S,))]
            for minute in open_minutes:
                did = acts(minute, minute + MINUTE_S)
                heard = brought_to_him(minute, minute + MINUTE_S)
                with c:
                    c.execute("UPDATE record SET doing = ? WHERE minute = ?", (json.dumps([act for _, act in did], ensure_ascii=False), minute))
                    c.executemany("INSERT OR REPLACE INTO heard VALUES (?, ?, ?, ?, ?)", heard)
                    # His sentences come only from the drive to speak, and only its last wish is taken up: a sentence belongs to the wish before it.
                    c.executemany("""UPDATE wishes SET became = 'done', act = 'self_express', ended = ? WHERE asked_by = 'SPEAK' AND became IS NULL
                        AND at = (SELECT MAX(at) FROM wishes WHERE asked_by = 'SPEAK' AND at <= ?)""",
                                  [(at, at) for at, act in did if act[0] == "says a sentence of his own"])


def unpack(path, line) -> dict:
    """One line of `record` (a sqlite3.Row) with the names of its values."""
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as c:
        names: dict[str, list] = {}
        for block, name in c.execute("SELECT block, name FROM names ORDER BY block, place"):
            names.setdefault(block, []).append(name)
    out = {block: dict(zip(names[block], np.frombuffer(line[block], "<f4").tolist())) for block in FIXED}
    heard = np.frombuffer(zlib.decompress(line["senses"]), "<f4").tolist()
    out["senses"] = {n: v for n, v in zip(names.get("senses", []), heard) if v == v}
    out["doing"] = json.loads(line["doing"]) if line["doing"] else None
    return out
