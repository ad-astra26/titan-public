"""The API finds its way back when the main program is replaced."""
import socket
import threading
import time
import uuid

import pytest

from titan_hcl.core.kernel_rpc import KernelRPCClient, KernelRPCServer


class Main:
    def __init__(self, name):
        self.name, self.done, self.hold = name, 0, None

    def act(self):
        self.done += 1
        if self.hold:
            self.hold()
        return self.name


def _serve(titan_id, main):
    server = KernelRPCServer(main, titan_id, frozenset({"act"}))
    lines, handle = [], server._handle_client
    server._handle_client = lambda conn: (lines.append(conn), handle(conn))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def die():
        """As a killed process: the lines are cut, the files stay behind."""
        server._stop_evt.set()
        server._sock.shutdown(socket.SHUT_RDWR)
        server._sock.close()
        cut()

    def cut():
        for conn in lines:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()
    server.cut = cut
    return server, die


@pytest.fixture
def titan_id():
    return f"rc{uuid.uuid4().hex[:8]}"


def test_a_call_reaches_the_new_main_program(titan_id):
    server, die = _serve(titan_id, Main("old"))
    api = KernelRPCClient(titan_id, connect_timeout_s=5)
    api.connect()
    plugin = api.get_plugin_proxy()
    assert plugin.act() == "old"
    die()
    began = time.monotonic()
    with pytest.raises((RuntimeError, OSError)):
        plugin.act()                                   # nobody there: an error, and at once
    assert time.monotonic() - began < 1.0
    new = Main("new")
    server, _ = _serve(titan_id, new)
    try:
        assert plugin.act() == "new"
        assert plugin.act() == "new" and new.done == 2
    finally:
        server.stop()


def test_the_first_call_after_a_quick_replacement_already_works(titan_id):
    _, die = _serve(titan_id, Main("old"))
    api = KernelRPCClient(titan_id, connect_timeout_s=5)
    api.connect()
    assert api.call("act", [], {}) == "old"
    die()
    new = Main("new")
    server, _ = _serve(titan_id, new)
    try:
        assert api.call("act", [], {}) == "new" and new.done == 1
    finally:
        server.stop()


def test_what_was_asked_is_never_done_twice(titan_id):
    """The line breaks while he is at it: an error for this call, and the next one works."""
    main = Main("he")
    server, _ = _serve(titan_id, main)
    api = KernelRPCClient(titan_id, connect_timeout_s=5)
    api.connect()
    try:
        main.hold = server.cut                         # he lives on, so a repeat WOULD reach him
        with pytest.raises((RuntimeError, OSError)):
            api.call("act", [], {})
        main.hold = None
        time.sleep(0.2)
        assert main.done == 1
        assert api.call("act", [], {}) == "he" and main.done == 2
    finally:
        server.stop()
