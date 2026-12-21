"""The per-reply sovereignty scores — Titan's history."""
from __future__ import annotations

import time
from typing import Optional

__all__ = [
    "TABLE", "ensure_schema", "append", "rows_since", "last_ts", "totals",
]

TABLE = "sovereignty_marks"

_CREATE = (f"CREATE TABLE IF NOT EXISTS {TABLE} "
           "(ts DOUBLE, s DOUBLE, e DOUBLE, v DOUBLE)")


def _columns(conn, table: str) -> set:
    return {r[0] for r in conn.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = ?", [table]).fetchall()}


def _tables(conn) -> set:
    return {r[0] for r in conn.execute(
        "SELECT table_name FROM information_schema.tables").fetchall()}


def ensure_schema(conn) -> dict:
    """Bring the table to ``(ts, s, e, v)`` without losing a row."""
    cols = _columns(conn, TABLE)
    if not cols:
        conn.execute(_CREATE)
        return {"action": "created", "rows": 0}
    if {"ts", "s", "e", "v"} <= cols:
        return {"action": "current", "rows": _count(conn)}
    if {"ts", "s"} <= cols:
        added = []
        for col in ("e", "v"):
            if col not in cols:
                conn.execute(f"ALTER TABLE {TABLE} ADD COLUMN {col} DOUBLE DEFAULT 0.0")
                conn.execute(f"UPDATE {TABLE} SET {col} = 0.0 WHERE {col} IS NULL")
                added.append(col)
        return {"action": "migrated", "rows": _count(conn), "added": added}
    taken = _tables(conn)
    n = 1
    while f"{TABLE}_kept_{n}" in taken:
        n += 1
    aside = f"{TABLE}_kept_{n}"
    conn.execute(f"ALTER TABLE {TABLE} RENAME TO {aside}")
    conn.execute(_CREATE)
    return {"action": "kept_aside", "rows": 0, "kept_table": aside,
            "kept_columns": sorted(cols)}


def _count(conn) -> int:
    return int(conn.execute(f"SELECT count(*) FROM {TABLE}").fetchone()[0])


def append(conn, ts: float, s: float, e: float = 0.0, v: float = 0.0) -> None:
    """Add one reply's score. The only write this module makes to a row."""
    conn.execute(
        f"INSERT INTO {TABLE} (ts, s, e, v) VALUES (?, ?, ?, ?)",
        [float(ts), float(s), float(e), float(v)])


def rows_since(conn, since_ts: float, limit: int) -> list:
    """``(ts, s, e, v)`` rows newer than `since_ts`, oldest first."""
    return conn.execute(
        f"SELECT ts, s, e, v FROM {TABLE} WHERE ts > ? ORDER BY ts ASC LIMIT ?",
        [float(since_ts), int(limit)]).fetchall()


def last_ts(conn) -> Optional[float]:
    """The timestamp of the newest mark, or None when Titan has never replied."""
    row = conn.execute(f"SELECT max(ts) FROM {TABLE}").fetchone()
    return float(row[0]) if row and row[0] is not None else None


def totals(conn) -> dict:
    """The whole history in one row: ``{replies, sum_s, sum_e, sum_v, first_ts, last_ts}`` — what the `all` window is
    computed from.
    """
    n, ss, se, sv, lo, hi = conn.execute(
        f"SELECT count(*), coalesce(sum(s), 0.0), coalesce(sum(e), 0.0), "
        f"coalesce(sum(v), 0.0), min(ts), max(ts) FROM {TABLE}").fetchone()
    return {
        "replies": int(n), "sum_s": float(ss), "sum_e": float(se),
        "sum_v": float(sv),
        "first_ts": float(lo) if lo is not None else None,
        "last_ts": float(hi) if hi is not None else None,
        "read_at": time.time(),
    }
