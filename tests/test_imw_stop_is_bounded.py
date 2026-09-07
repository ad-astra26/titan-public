"""Falsifier: a writer's shutdown must not hang behind an unbounded wait."""
from __future__ import annotations

import asyncio
import time

import pytest

from titan_hcl.persistence.writer_service import IMWDaemon


class _HangingServer:
    """An asyncio server whose connections never finish — the live shape."""

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True

    async def wait_closed(self):
        await asyncio.sleep(3600)      # a client that never lets go


class _Closable:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True

    def size_mb(self):
        return 0.0


def _daemon_with_hanging_server() -> IMWDaemon:
    d = IMWDaemon.__new__(IMWDaemon)          # bypass __init__ / real sockets
    d._stop_event = asyncio.Event()
    d._server = _HangingServer()
    d._commit_task = None
    d._conn = _Closable()
    d._shadow_conn = _Closable()
    d._wal = _Closable()

    class _Cfg:
        socket_path = "/nonexistent/imw-test.sock"

    d._cfg = _Cfg()
    return d


def test_stop_completes_even_when_a_client_never_disconnects():
    """THE FALSIFIER — the live shape, bounded."""
    d = _daemon_with_hanging_server()

    async def _run():
        t0 = time.monotonic()
        await d.stop()
        return time.monotonic() - t0

    elapsed = asyncio.run(asyncio.wait_for(_run(), timeout=60))
    assert elapsed < 30, (
        f"IMWDaemon.stop() took {elapsed:.1f}s against a client that never "
        "disconnects. Unbounded, it blocks until the drain deadline and the "
        "process is SIGKILLed mid-teardown.")


def test_the_wal_is_closed_even_when_the_server_hangs():
    """THE POINT. Bounding the wait is only worth anything if the teardown BEHIND it still runs — the WAL close is
    the data-safety step.
    """
    d = _daemon_with_hanging_server()
    asyncio.run(asyncio.wait_for(d.stop(), timeout=60))

    assert d._wal.closed, (
        "the WAL was NOT closed — everything after the unbounded wait is unreachable, so a hung client leaves the WAL "
        "open until SIGKILL. That is the torn write / exists to prevent.")
    assert d._conn.closed and d._shadow_conn.closed, "DB connections left open"


def test_the_server_was_still_asked_to_close():
    """Bounding the WAIT must not skip the close() itself."""
    d = _daemon_with_hanging_server()
    asyncio.run(asyncio.wait_for(d.stop(), timeout=60))
    assert d._server.closed, "server.close() was skipped"


def test_a_well_behaved_server_is_not_penalised():
    """COUNTERWEIGHT — the normal path must stay fast and must not warn."""
    d = _daemon_with_hanging_server()

    class _Fast(_HangingServer):
        async def wait_closed(self):
            return None

    d._server = _Fast()

    async def _run():
        t0 = time.monotonic()
        await d.stop()
        return time.monotonic() - t0

    elapsed = asyncio.run(asyncio.wait_for(_run(), timeout=30))
    assert elapsed < 2.0, f"a clean close took {elapsed:.1f}s"
    assert d._wal.closed
