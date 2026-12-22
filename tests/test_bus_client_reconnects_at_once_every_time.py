"""A worker that has lost its bus connection is back at once, however often that has happened before."""
import socket
import threading
import time

import pytest

from titan_hcl.core import bus_socket


@pytest.fixture
def bus(tmp_path, monkeypatch):
    """A listening socket, and a client that wants to connect to it."""
    monkeypatch.setattr(bus_socket, "RECONNECT_LASTED_S", 0.2, raising=False)
    path = tmp_path / "bus.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    listener.listen(8)
    listener.settimeout(10)
    client = bus_socket.BusSocketClient(titan_id="TEST", authkey=b"k" * 32, name="worker", sock_path=str(path), topics=["X"])
    threading.Thread(target=client.start, daemon=True).start()
    yield listener
    listener.close()
    client.stop()


def _waits(listener, lasts, times):
    """How long the client takes to be there again after each end of its connection."""
    waited = []
    ended = None
    for _ in range(times):
        connection, _ = listener.accept()
        if ended is not None:
            waited.append(time.monotonic() - ended)
        if lasts is not None:
            connection.sendall(b"c" * 32)
            assert connection.recv(4096)  # its answer
            time.sleep(lasts)
        connection.close()
        ended = time.monotonic()
    return waited


def test_a_connection_that_worked_is_replaced_at_once(bus):
    waited = _waits(bus, lasts=0.3, times=7)
    assert max(waited) < 0.4, waited


@pytest.mark.parametrize("lasts", [None, 0], ids=["no handshake", "our key is refused"])
def test_a_bus_that_does_not_want_us_is_asked_less_and_less_often(bus, lasts):
    waited = _waits(bus, lasts, times=6)
    assert waited[-1] > 3 * waited[0], waited
