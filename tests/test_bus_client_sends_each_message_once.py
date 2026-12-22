"""What a worker wanted to send while its connection was away is sent once, in order, when it is back."""
import socket
import threading

import msgpack

from titan_hcl.core._frame import recv_exact, recv_frame
from titan_hcl.core.bus_socket import BusSocketClient

MESSAGES = 300


def test_what_waited_for_the_connection_is_sent_once_and_in_order(tmp_path):
    path = tmp_path / "bus.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client = BusSocketClient(titan_id="TEST", authkey=b"k" * 32, name="worker", sock_path=str(path), topics=[])
    threading.Thread(target=client.start, daemon=True).start()
    for n in range(MESSAGES):
        client.publish({"type": "NUMBER", "src": "worker", "dst": "all", "payload": {"n": n}})
    listener.bind(str(path))
    listener.listen(1)
    listener.settimeout(10)
    connection, _ = listener.accept()
    connection.settimeout(1)
    connection.sendall(b"c" * 32)
    recv_exact(connection, 32)
    got = []
    try:
        while True:
            message = msgpack.unpackb(recv_frame(connection), raw=False)
            if message["type"] == "NUMBER":
                got.append(message["payload"]["n"])
    except TimeoutError:
        pass
    finally:
        client.stop()
        connection.close()
        listener.close()
    assert got == list(range(MESSAGES))
