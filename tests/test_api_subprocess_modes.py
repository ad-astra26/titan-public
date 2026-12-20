"""Tests for Microkernel (S5) — flag-aware API path selection."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest




def test_kernel_rpc_skipped_when_flag_off():
    """TitanKernel._start_kernel_rpc() is a no-op when flag is off."""
    from titan_hcl.core.kernel import TitanKernel

    k = MagicMock(spec=TitanKernel)
    k._config = {"microkernel": {"api_process_separation_enabled": False}}
    k._plugin_ref = "fake_plugin"

    # Should not raise; should not start anything
    TitanKernel._start_kernel_rpc(k)
    # _rpc_server should not have been assigned
    assert not hasattr(k, "_rpc_server") or k._rpc_server is None or \
        isinstance(k._rpc_server, MagicMock)  # MagicMock auto-creates attrs


def test_kernel_rpc_skipped_when_no_plugin_ref():
    """When flag is on but _plugin_ref isn't set yet, log warning + bail. Prevents crashing on misconfigured boot
    order.
    """
    from titan_hcl.core.kernel import TitanKernel

    k = MagicMock(spec=TitanKernel)
    k._config = {"microkernel": {"api_process_separation_enabled": True}}
    k._plugin_ref = None  # not set yet
    k.titan_id = "TEST"

    # Should not raise; should log warning + return
    TitanKernel._start_kernel_rpc(k)


def test_exposed_methods_includes_critical_paths():
    """Smoke check that the EXPOSED_METHODS list covers the most-used plugin paths from the audit."""
    from titan_hcl.core.kernel import KERNEL_RPC_EXPOSED_METHODS

    must_have = {
        "guardian.get_status",
        "guardian.start",
        "guardian.layer_stats",
        "soul",
        "soul.current_gen",
        "bus.publish",
        "bus.request",
        "_full_config",
        "_is_meditating",
        "_start_time",
        "memory",
        "metabolism",
        "reload_api",
        "get_v3_status",
    }
    missing = must_have - KERNEL_RPC_EXPOSED_METHODS
    assert not missing, f"EXPOSED_METHODS missing critical paths: {missing}"


def test_adopt_listen_fd_wraps_inherited_socket():
    """kernel socket activation: _adopt_listen_fd wraps a kernel-handed, already-bound+listening fd WITHOUT
    rebinding. In production the kernel binds the port once and hands every api child a dup of that fd (dup2→fd3);
    OLD + NEW serve on dups of the SAME socket (one accept queue → zero-drop handover). Here a stand-in 'kernel'
    socket + an os.dup model that handoff.
    """
    import os
    import socket
    from titan_hcl.api.api_subprocess import _adopt_listen_fd

    # Ephemeral high port; not the real api port (avoids clashing with a live api).
    port = 17790
    kernel_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    kernel_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    kernel_sock.bind(("0.0.0.0", port))
    kernel_sock.listen(8)
    try:
        # The api child inherits a dup of the kernel's listening fd.
        child_fd = os.dup(kernel_sock.fileno())
        adopted = _adopt_listen_fd("0.0.0.0", child_fd)
        try:
            # Same port, already listening — no rebind happened.
            assert adopted.getsockname()[1] == port
            assert adopted.family == socket.AF_INET
            # Non-blocking (asyncio create_server adopts it directly).
            assert adopted.getblocking() is False
        finally:
            adopted.close()  # owns + closes child_fd
    finally:
        kernel_sock.close()


def test_adopt_listen_fd_ipv6_family():
    """_adopt_listen_fd selects AF_INET6 for an IPv6 host literal."""
    import os
    import socket
    from titan_hcl.api.api_subprocess import _adopt_listen_fd

    kernel_sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    kernel_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    kernel_sock.bind(("::1", 17791))
    kernel_sock.listen(8)
    try:
        child_fd = os.dup(kernel_sock.fileno())
        s = _adopt_listen_fd("::1", child_fd)
        try:
            assert s.family == socket.AF_INET6
        finally:
            s.close()
    finally:
        kernel_sock.close()


def test_create_app_accepts_proxy_or_plugin(tmp_path):
    """create_app docstring states it accepts either real plugin or _RPCRemoteRef proxy. Behavior identical because
    app.state.titan_hcl is opaque to FastAPI — endpoint code does request.app.state.titan_hcl.X and the proxy
    intercepts.
    """
    from titan_hcl.api import create_app
    from titan_hcl.api.events import EventBus
    from titan_hcl.core.kernel_rpc import _RPCRemoteRef

    fake_client = MagicMock()
    proxy = _RPCRemoteRef(fake_client, ())

    event_bus = EventBus()
    # data_dir = the injected home of maker_proposals.db; omitted, create_app opened the repo's data/.
    app = create_app(proxy, event_bus, config={"cors_origins": [], "data_dir": str(tmp_path)})
    assert app.state.titan_hcl is proxy
    assert app.state.event_bus is event_bus
