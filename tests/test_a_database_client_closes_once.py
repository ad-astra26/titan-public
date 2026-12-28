"""Closing a database client never raises, however slowly the closing side runs."""
import asyncio
import gc
import logging
import threading
import time

import pytest

from tests.test_observatory_canonical_e2e import _spawn_daemon, canonical_cfg  # noqa: F401
from titan_hcl.persistence.writer_client import InnerMemoryWriterClient


@pytest.fixture
def client(canonical_cfg):  # noqa: F811
    _daemon, stop = _spawn_daemon(canonical_cfg)
    client = InnerMemoryWriterClient(canonical_cfg, caller_name="closes_once")
    end = time.time() + 5
    while not client.ping(timeout=1.0) and time.time() < end:
        time.sleep(0.05)
    yield client
    stop()


def test_the_loop_may_be_faster_than_whoever_closes(client, monkeypatch):
    """The closing thread is held for a second after each thing it hands to the loop."""
    handed = asyncio.run_coroutine_threadsafe

    def slow(coro, loop):
        future = handed(coro, loop)
        future.result(3)
        time.sleep(1.0)
        return future
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", slow)
    client.close()
    client.close()
    assert client._loop.is_closed() and not client._thread.is_alive()


def test_nothing_is_left_behind(client, caplog, monkeypatch):
    """A connection that takes its time, and a question nobody answers any more."""
    let_go = client._transport.close

    async def slowly():
        await asyncio.sleep(0.4)
        await let_go()

    async def into_the_void(_frame):
        pass
    monkeypatch.setattr(client._transport, "close", slowly)
    monkeypatch.setattr(client._transport, "send_frame", into_the_void)
    answers = []
    asker = threading.Thread(target=lambda: answers.append(client.ping(timeout=20)), daemon=True)
    asker.start()
    time.sleep(0.3)
    client.close()
    assert not client._thread.is_alive(), "close() came back while its thread still ran"
    assert client._loop.is_closed()
    asker.join(2)
    assert answers == [False], "whoever asked still waits for an answer that cannot come"
    client._reader_task = None
    gc.collect()
    assert "destroyed but it is pending" not in caplog.text and "loop crashed" not in caplog.text, caplog.text


def test_closing_from_its_own_thread_does_not_wait_for_itself(client):
    done = threading.Event()
    client._loop.call_soon_threadsafe(lambda: (client.close(), done.set()))
    assert done.wait(3)
    client._thread.join(3)
    assert not client._thread.is_alive()


def test_closing_while_nobody_answers(canonical_cfg, caplog, monkeypatch):  # noqa: F811
    """No daemon: the client is still knocking when its start is given up, and closes itself. Nobody else could:
    nobody has it.
    """
    monkeypatch.setattr(threading.Event, "wait", lambda self, timeout=None, _w=threading.Event.wait: _w(self, 0.3))
    with pytest.raises(Exception, match="failed to start") as failed:           # `failed` keeps the client, so that it can be looked at
        InnerMemoryWriterClient(canonical_cfg, caller_name="nobody")
    monkeypatch.undo()
    client = next(o for o in gc.get_objects() if isinstance(o, InnerMemoryWriterClient) and o._cfg is canonical_cfg)
    assert failed and client._closed
    client._thread.join(timeout=10)
    assert not client._thread.is_alive() and "loop crashed" not in caplog.text, caplog.text
