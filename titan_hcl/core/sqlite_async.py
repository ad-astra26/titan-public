"""Async-safe sqlite3 helpers for FastAPI endpoints."""
from __future__ import annotations

import asyncio
import sqlite3
import time
from threading import Lock
from typing import Any, Iterable



_contention_lock = Lock()
_contention_counter: dict[str, Any] = {
    "timeouts_total": 0,
    "timeouts_by_op": {"query": 0, "execute": 0,
                       "executemany": 0, "with_connection": 0},
    "last_timeout_ts": 0.0,
    "last_timeout_db": "",
    "last_timeout_op": "",
    "last_timeout_msg": "",
}


def _record_contention(op: str, db_path: str, err: Exception) -> None:
    """Record a sqlite busy/timeout event for diagnostic reporting."""
    msg = str(err)
    if "locked" not in msg.lower() and "busy" not in msg.lower():
        # Only count lock/busy errors — real SQL errors are a different class.
        return
    with _contention_lock:
        _contention_counter["timeouts_total"] += 1
        by_op = _contention_counter["timeouts_by_op"]
        by_op[op] = by_op.get(op, 0) + 1
        _contention_counter["last_timeout_ts"] = time.time()
        _contention_counter["last_timeout_db"] = db_path
        _contention_counter["last_timeout_op"] = op
        _contention_counter["last_timeout_msg"] = msg[:200]


def get_contention_stats() -> dict:
    """Snapshot for `/v4/db-contention` endpoint. Thread-safe shallow copy."""
    with _contention_lock:
        return {
            "timeouts_total": _contention_counter["timeouts_total"],
            "timeouts_by_op": dict(
                _contention_counter["timeouts_by_op"]),
            "last_timeout_ts": _contention_counter["last_timeout_ts"],
            "last_timeout_db": _contention_counter["last_timeout_db"],
            "last_timeout_op": _contention_counter["last_timeout_op"],
            "last_timeout_msg": _contention_counter["last_timeout_msg"],
            "last_timeout_age_s": (
                round(time.time() - _contention_counter["last_timeout_ts"], 1)
                if _contention_counter["last_timeout_ts"] else None),
        }


async def query(db_path: str, sql: str, params: Iterable[Any] = (),
                timeout: float = 2.0, fetch: str = "all",
                row_factory: Any = None) -> list | tuple | None:
    """Execute a read query off the asyncio event loop."""
    def _do():
        try:
            with sqlite3.connect(db_path, timeout=timeout) as conn:
                if row_factory is not None:
                    conn.row_factory = row_factory
                cur = conn.execute(sql, tuple(params))
                if fetch == "all":
                    return cur.fetchall()
                if fetch == "one":
                    return cur.fetchone()
                return None
        except sqlite3.OperationalError as _err:
            _record_contention("query", db_path, _err)
            raise
    return await asyncio.to_thread(_do)


async def execute(db_path: str, sql: str, params: Iterable[Any] = (),
                  timeout: float = 10.0) -> int:
    """Execute a write statement off the asyncio event loop."""
    def _do():
        try:
            with sqlite3.connect(db_path, timeout=timeout) as conn:
                cur = conn.execute(sql, tuple(params))
                return cur.rowcount
        except sqlite3.OperationalError as _err:
            _record_contention("execute", db_path, _err)
            raise
    return await asyncio.to_thread(_do)


async def executemany(db_path: str, sql: str, seq_of_params: Iterable[Iterable[Any]],
                      timeout: float = 10.0) -> int:
    """Bulk-execute a write statement off the asyncio event loop."""
    def _do():
        try:
            with sqlite3.connect(db_path, timeout=timeout) as conn:
                cur = conn.executemany(sql, [tuple(p) for p in seq_of_params])
                return cur.rowcount
        except sqlite3.OperationalError as _err:
            _record_contention("executemany", db_path, _err)
            raise
    return await asyncio.to_thread(_do)


async def with_connection(db_path: str, fn, timeout: float = 10.0,
                          row_factory: Any = None):
    """Run a callable that takes a sqlite3.Connection, off the event loop."""
    def _do():
        try:
            with sqlite3.connect(db_path, timeout=timeout) as conn:
                if row_factory is not None:
                    conn.row_factory = row_factory
                return fn(conn)
        except sqlite3.OperationalError as _err:
            _record_contention("with_connection", db_path, _err)
            raise
    return await asyncio.to_thread(_do)
