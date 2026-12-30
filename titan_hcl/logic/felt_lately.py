"""Three of the joys of his outer spirit: somebody comes to him (company), his words reach somebody (reach), he
has found something (discovery).
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path

from titan_hcl.core.shadow_data_dir import resolve_data_path
from titan_hcl.logic.fresh_against_usual import FIRST_GAP_S, USUAL_GAP_FROM_S, FreshAgainstUsual

# Every answer in the chat's own store. Its moment is that of the words said to him: an answer itself carries the time at which the chat program was
# loaded (agno computes that default once). agno keeps text in text.
_ANSWERS = """
SELECT at, user_id, answered FROM (
    SELECT s.user_id, COALESCE(json_extract(r.value, '$.content'), '') != '' AS answered,
           (SELECT MAX(json_extract(m.value, '$.created_at')) FROM json_each(r.value, '$.messages') m WHERE json_extract(m.value, '$.role') = 'user') AS at
    FROM titan_sessions s, json_each(CASE json_type(s.runs) WHEN 'text' THEN json_extract(s.runs, '$') ELSE s.runs END) r
    WHERE s.updated_at >= ? AND s.runs IS NOT NULL)
WHERE at >= ? AND at < ? ORDER BY at"""


def _rows(store: str, table: str, query: str, values: tuple) -> list:
    """Read only. A store or table that is not there yet holds nothing; any other trouble is the caller's to hear of."""
    path = resolve_data_path(store)
    if not Path(path).exists():
        return []
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)) as c:
        there = c.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()
        return c.execute(query, values).fetchall() if there else []


def talks(start: float, end: float) -> list[tuple[float, str, bool]]:
    """What was said to him between two moments: when, by whom, and whether he answered. Never what."""
    return [(float(at), who, bool(answered)) for at, who, answered in _rows("agno_sessions.db", "titan_sessions", _ANSWERS, (int(start), start, end))]


_WORDS = """
SELECT json_extract(m.value, '$.created_at') AS at, s.user_id, json_extract(m.value, '$.content')
FROM titan_sessions s, json_each(CASE json_type(s.runs) WHEN 'text' THEN json_extract(s.runs, '$') ELSE s.runs END) r, json_each(r.value, '$.messages') m
WHERE s.updated_at >= ? AND s.runs IS NOT NULL AND json_extract(m.value, '$.role') = 'user' AND at >= ? AND at < ? ORDER BY at"""


def texts(start: float, end: float) -> list[tuple[float, str, str]]:
    """The words themselves: when, by whom, what. For his own ear only (`said_to_him.py`); whoever keeps something of
    them keeps no words.
    """
    return [(float(at), who, text) for at, who, text in _rows("agno_sessions.db", "titan_sessions", _WORDS, (int(start), start, end)) if isinstance(text, str)]


def word_gap(said: list[tuple[float, str, bool]]) -> float:
    """After a silence longer than this a talk is over."""
    return min(USUAL_GAP_FROM_S / max(1, len(said)), FIRST_GAP_S)


def who_came(said: list[tuple[float, str, bool]]) -> list[tuple[float, str]]:
    """The moments at which somebody came, and who: words from a person he has not heard from for longer than his
    usual gap between any two words of the last three days. In a talk the next words come after a minute or two,
    else after an hour or more; his usual gap lies between. Where few people write it would be hours, and somebody
    who comes back would not have come: there it is the first gap.
    """
    usual_gap, heard, came = word_gap(said), {}, []
    for at, who, _ in said:
        if who not in heard or at - heard[who] > usual_gap:
            came.append((at, who))
        heard[who] = at
    return came


def comings(said: list[tuple[float, str, bool]]) -> list[float]:
    return [at for at, _ in who_came(said)]


def felt_lately() -> dict[str, float]:
    now = time.time()
    since = now - USUAL_GAP_FROM_S
    said = talks(since, now + 1.0)
    found = [[at for at, in _rows("inner_memory.db", "knowledge_concepts", f"SELECT DISTINCT {moment} FROM knowledge_concepts WHERE {moment} > ?", (since,))]
             for moment in ("created_at", "last_used_at")]      # something new he knows, something he knew and could use
    return {"company": FreshAgainstUsual(comings(said)).felt_share(now),
            "reach": FreshAgainstUsual(at for at, _, answered in said if answered).felt_share(now),
            "discovery": sum(FreshAgainstUsual(moments).felt_share(now) for moments in found) / len(found)}
