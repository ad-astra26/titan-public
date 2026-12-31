"""Kernel RPC — Unix-socket transport for cross-process plugin attribute access."""
from __future__ import annotations

import asyncio
import inspect
import logging
import os
import secrets
import select
import socket
import stat
import threading
import time
from pathlib import Path
from typing import Any, Callable

import msgpack

from titan_hcl.core._frame import (
    AUTH_TAG_SIZE,
    CHALLENGE_SIZE,
    LENGTH_PREFIX_SIZE,
    MAX_FRAME_SIZE,
    compute_hmac as _compute_hmac,
    constant_time_eq,
    recv_exact as _recv_exact,
    recv_frame as _recv_frame,
    send_frame as _send_frame,
)

logger = logging.getLogger(__name__)

# ── Constants ───────────────────────────────────────────────────────
# Wire-protocol constants live in _frame.py (shared with bus_socket).
# kernel_rpc-specific constants:

CONNECT_TIMEOUT_S = 30.0    # client connect retry window
HANDSHAKE_TIMEOUT_S = 5.0   # one attempt to connect, handshake included


# ── Path resolution ────────────────────────────────────────────────


def kernel_sock_path(titan_id: str) -> Path:
    """Per-titan Unix socket path. Matches per-titan shm convention."""
    return Path(f"/tmp/titan_kernel_{titan_id}.sock")


def kernel_authkey_path(titan_id: str) -> Path:
    """Per-titan authkey file path (mode 0600)."""
    return Path(f"/tmp/titan_kernel_{titan_id}.authkey")


def generate_authkey() -> bytes:
    """Per-boot 32-byte authkey via secrets.token_bytes."""
    return secrets.token_bytes(32)




def _resolve_method(plugin_ref: Any, method_path: str) -> Callable | None:
    """Walk dotted path against plugin_ref; return callable or None."""
    obj = plugin_ref
    for part in method_path.split("."):
        if hasattr(obj, part):
            obj = getattr(obj, part)
        elif isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            return None
    if not callable(obj):
        # Some endpoints read attribute values directly (no call); we still
        # return the value as a "callable that takes no args" — wrapped here.
        return lambda: obj  # noqa: E731
    return obj


# Known proxy class name suffix — used by _dispatch to detect proxy returns
# from `_proxies.get(name)` and convert to chainable remote ref instead of
# trying to serialize the proxy object (which contains bus + guardian refs).
_PROXY_CLASS_SUFFIX = "Proxy"


def _is_proxy_object(obj: Any) -> bool:
    """True if obj's class name ends with 'Proxy' — heuristic that matches BodyProxy, MindProxy, MemoryProxy,
    LLMProxy, MediaProxy, TimechainProxy. Avoids hardcoding the full proxy class list.
    """
    return type(obj).__name__.endswith(_PROXY_CLASS_SUFFIX)


def _proxy_name_for(plugin_ref: Any, obj: Any) -> str | None:
    """Find which key in plugin._proxies maps to obj. Returns None if obj is not in plugin._proxies (e.g., it's a
    proxy from somewhere else).
    """
    proxies = getattr(plugin_ref, "_proxies", None)
    if not isinstance(proxies, dict):
        return None
    for k, v in proxies.items():
        if v is obj:
            return k
    return None


# ── Server ──────────────────────────────────────────────────────────


class KernelRPCServer:
    """Listens on Unix socket; serves transparent RPC against plugin_ref."""

    def __init__(
        self,
        plugin_ref: Any,
        titan_id: str,
        exposed_methods: frozenset[str],
        authkey: bytes | None = None,
        kernel_loop: "asyncio.AbstractEventLoop | None" = None,
    ):
        self._plugin_ref = plugin_ref
        self._titan_id = titan_id
        self._exposed_methods = exposed_methods
        self._authkey = authkey or generate_authkey()
        self.sock_path = kernel_sock_path(titan_id)
        self.authkey_path = kernel_authkey_path(titan_id)
        self._kernel_loop = kernel_loop

        self._sock: socket.socket | None = None
        self._stop_evt = threading.Event()
        self._accept_thread: threading.Thread | None = None

        self._setup_socket_and_authkey()

    def _setup_socket_and_authkey(self) -> None:
        """Bind socket + write authkey file, both with 0600 permissions."""
        # Remove stale socket file
        if self.sock_path.exists():
            self.sock_path.unlink()
        # Bind first, then chmod 0600 (defense-in-depth alongside HMAC).
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.sock_path))
        os.chmod(self.sock_path, stat.S_IRUSR | stat.S_IWUSR)  # 0600
        self._sock.listen(8)
        # Write authkey file with 0600 perms BEFORE returning so the
        # client can read it as soon as the socket is up.
        self.authkey_path.write_bytes(self._authkey)
        os.chmod(self.authkey_path, stat.S_IRUSR | stat.S_IWUSR)  # 0600

    def serve_forever(self) -> None:
        """Accept loop — blocking; spawn in a daemon thread."""
        self._sock.settimeout(1.0)  # cooperative shutdown via stop_evt
        logger.info(
            "[KernelRPC] Listening on %s (authkey at %s, %d exposed methods)",
            self.sock_path, self.authkey_path, len(self._exposed_methods))
        while not self._stop_evt.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError as e:
                if self._stop_evt.is_set():
                    break
                logger.warning("[KernelRPC] accept failed: %s", e)
                continue
            t = threading.Thread(
                target=self._handle_client,
                args=(conn,),
                daemon=True,
                name="kernel-rpc-client",
            )
            t.start()

    def _handle_client(self, conn: socket.socket) -> None:
        """Per-connection: HMAC handshake, then request/response loop."""
        try:
            # 1. Send challenge
            challenge = secrets.token_bytes(CHALLENGE_SIZE)
            conn.sendall(challenge)
            # 2. Receive client HMAC response
            client_hmac = _recv_exact(conn, AUTH_TAG_SIZE)
            expected = _compute_hmac(self._authkey, challenge)
            if not constant_time_eq(client_hmac, expected):
                logger.warning("[KernelRPC] auth failed — closing connection")
                conn.close()
                return
            # 3. Request loop
            while not self._stop_evt.is_set():
                try:
                    frame = _recv_frame(conn)
                except (ConnectionError, OSError):
                    break
                self._dispatch(conn, frame)
        except Exception as e:
            logger.warning("[KernelRPC] client handler error: %s", e)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _is_path_allowed(self, method_path: str) -> bool:
        """Method-path access policy."""
        if method_path in self._exposed_methods:
            return True
        parts = method_path.split(".", 2)
        if len(parts) >= 2 and parts[0] == "_proxies":
            proxies = getattr(self._plugin_ref, "_proxies", None)
            if isinstance(proxies, dict) and parts[1] in proxies:
                return True
        return False

    def _maybe_await(self, result: Any) -> Any:
        """If `result` is a coroutine/awaitable, await it on the kernel's event loop and return the actual value.
        Otherwise return as-is.
        """
        if not inspect.iscoroutine(result):
            return result
        if self._kernel_loop is not None and self._kernel_loop.is_running():
            future = asyncio.run_coroutine_threadsafe(result, self._kernel_loop)
            return future.result(timeout=180.0)
        return asyncio.run(result)

    def _dispatch(self, conn: socket.socket, frame: bytes) -> None:
        """Resolve method, execute, marshal response."""
        method_path = "<unknown>"  # for diagnostic logging on serialize-fail
        try:
            req = msgpack.unpackb(frame, raw=False)
            if (not isinstance(req, list) or len(req) != 4
                    or req[0] != "call"):
                response = ["err", "ProtocolError",
                            "Expected ['call', path, args, kwargs]"]
            else:
                _, method_path, args, kwargs = req
                if not self._is_path_allowed(method_path):
                    response = ["err", "MethodNotExposed",
                                f"{method_path!r} is not in EXPOSED_METHODS"]
                else:
                    fn = _resolve_method(self._plugin_ref, method_path)
                    if fn is None:
                        response = ["err", "AttributeError",
                                    f"{method_path!r} not resolvable on plugin"]
                    else:
                        try:
                            result = fn(*(args or []), **(kwargs or {}))
                            # Coroutine handling: many EXPOSED methods are
                            # async (e.g., network.get_balance). Run them on
                            # the kernel loop and ship the actual value.
                            result = self._maybe_await(result)
                            if _is_proxy_object(result):
                                proxy_name = _proxy_name_for(
                                    self._plugin_ref, result)
                                if proxy_name is not None:
                                    response = [
                                        "ok_proxy_ref",
                                        f"_proxies.{proxy_name}",
                                    ]
                                else:
                                    # Proxy not registered in plugin._proxies —
                                    # cannot construct a stable RPC path; let
                                    # the SerializationError path handle it.
                                    response = ["ok", result]
                            else:
                                response = ["ok", result]
                        except Exception as exc:
                            response = ["err", type(exc).__name__, str(exc)]
        except Exception as exc:
            response = ["err", type(exc).__name__, str(exc)]

        try:
            payload = msgpack.packb(response, use_bin_type=True)
            _send_frame(conn, payload)
        except Exception as e:
            logger.warning(
                "[KernelRPC] response serialization failed for %r: %s "
                "(sending SerializationError to client)",
                method_path, e)
            err_response = [
                "err", "SerializationError",
                f"Result of {method_path!r} not msgpack-serializable: {e}",
            ]
            try:
                err_payload = msgpack.packb(err_response, use_bin_type=True)
                _send_frame(conn, err_payload)
            except Exception as e2:
                # Last resort: close the connection so client gets a peer-reset
                # rather than an indefinite hang.
                logger.error(
                    "[KernelRPC] failed to send error frame for %r: %s — "
                    "closing connection",
                    method_path, e2)
                try:
                    conn.close()
                except Exception:
                    pass

    def stop(self) -> None:
        """Signal accept loop to exit; close socket; remove socket+authkey files."""
        self._stop_evt.set()
        try:
            if self._sock:
                self._sock.close()
        except Exception:
            pass
        for p in (self.sock_path, self.authkey_path):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass
        logger.info("[KernelRPC] stopped — socket + authkey unlinked")


# ── Client ──────────────────────────────────────────────────────────


class CoreIsNotThere(ConnectionRefusedError, RuntimeError):
    """His core is starting, or away. Nothing was asked of it, so asking again later is safe."""


class KernelRPCClient:
    """Connects to KernelRPCServer; performs HMAC handshake; serves proxy."""

    def __init__(self, titan_id: str, connect_timeout_s: float = CONNECT_TIMEOUT_S):
        self._titan_id = titan_id
        self._connect_timeout_s = connect_timeout_s
        self._sock: socket.socket | None = None
        self._was_connected = False
        self._lock = threading.Lock()
        self._second: KernelRPCClient | None = None

    def second_line(self) -> "KernelRPCClient":
        """A line of its own to the same main program, for calls that take long: this one stays free meanwhile."""
        with self._lock:
            if not self._was_connected:
                raise CoreIsNotThere("KernelRPCClient not connected — call connect() first")
            if self._second is None:
                second = KernelRPCClient(self._titan_id, self._connect_timeout_s)
                second._sock, second._was_connected = second._open(), True
                self._second = second
            return self._second

    def connect(self) -> None:
        """Connect to the main program and perform the HMAC handshake, waiting up to connect_timeout_s for its boot to
        complete.
        """
        deadline = time.monotonic() + self._connect_timeout_s
        while not (kernel_sock_path(self._titan_id).exists()
                   and kernel_authkey_path(self._titan_id).exists()):
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Kernel RPC socket not ready after {self._connect_timeout_s}s: "
                    f"{kernel_sock_path(self._titan_id)}")
            time.sleep(0.5)
        # connect() runs in a background thread while request handlers call call(): the socket is
        # exposed only after the handshake, or a request frame could land in the challenge window
        # and be read as the HMAC.
        sock = self._open()
        with self._lock:
            self._sock, self._was_connected = sock, True

    def _open(self) -> socket.socket:
        """One attempt, no waiting: a request handler must not hang on a main program that is away."""
        sock_path = kernel_sock_path(self._titan_id)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(HANDSHAKE_TIMEOUT_S)
            sock.connect(str(sock_path))
            # Read AFTER connecting: a new main program writes a new key.
            authkey = kernel_authkey_path(self._titan_id).read_bytes()
            sock.sendall(_compute_hmac(authkey, _recv_exact(sock, CHALLENGE_SIZE)))
            sock.settimeout(None)
        except OSError as e:
            sock.close()
            raise CoreIsNotThere(f"{sock_path}: {e}") from e
        except BaseException:
            sock.close()
            raise
        # No explicit ack — first successful request implies auth passed.
        logger.info("[KernelRPCClient] connected + handshaked at %s", sock_path)
        return sock

    def _line_is_cut(self) -> bool:
        """Between two calls nothing is due on this connection, so anything to read is its end."""
        line = select.poll()     # not select(): it refuses a process with more than 1,024 open files
        line.register(self._sock, select.POLLIN)
        return bool(line.poll(0))

    def call(self, method_path: str, args: list, kwargs: dict) -> Any:
        """Issue one RPC call. Raises a re-created exception on server-side error."""
        payload = msgpack.packb(["call", method_path, args, kwargs], use_bin_type=True)
        with self._lock:
            if self._sock is None and not self._was_connected:
                raise CoreIsNotThere("KernelRPCClient not connected — call connect() first")
            if self._sock is not None and self._line_is_cut():
                self._drop()
            if self._sock is None:
                logger.warning("[KernelRPCClient] the main program was replaced — connecting anew")
                self._sock = self._open()
            try:
                _send_frame(self._sock, payload)
                response_frame = _recv_frame(self._sock)
            except BaseException:
                self._drop()     # half a frame may be under way: this line is of no use any more
                raise
        response = msgpack.unpackb(response_frame, raw=False)
        if not isinstance(response, list) or len(response) < 2:
            raise RuntimeError(f"Malformed RPC response: {response!r}")
        if response[0] == "ok":
            return response[1]
        if response[0] == "ok_proxy_ref":
            ref_path = response[1]
            if not isinstance(ref_path, str) or not ref_path:
                raise RuntimeError(
                    f"Malformed ok_proxy_ref response: {response!r}")
            return _RPCRemoteRef(self, tuple(ref_path.split(".")))
        # ["err", type_name, message]
        type_name = response[1] if len(response) > 1 else "RuntimeError"
        message = response[2] if len(response) > 2 else "(no detail)"
        raise RuntimeError(f"[{type_name}] {message}")

    def get_plugin_proxy(self) -> "_RPCRemoteRef":
        """Return the transparent proxy. Endpoint code uses it like a normal plugin reference; attribute access + method
        calls route over RPC.
        """
        return _RPCRemoteRef(self, ())

    def _drop(self) -> None:
        sock, self._sock = self._sock, None
        try:
            if sock is not None:
                sock.close()
        except OSError:
            pass

    def close(self) -> None:
        self._was_connected = False
        second, self._second = self._second, None
        if second is not None:
            second._was_connected = False
            try:
                second._sock.shutdown(socket.SHUT_RDWR)     # a thread may be waiting on it: closing alone does not wake it
            except (AttributeError, OSError):
                pass
            second._drop()
        self._drop()


async def ask(method: Any, *args, **kwargs) -> Any:
    """Call a method of the main program from an endpoint: `await ask(plugin.memory.inject_memory, text)`."""
    answer = await asyncio.to_thread(method, *args, **kwargs)
    return await answer if inspect.isawaitable(answer) else answer


def on_second_line(plugin: "_RPCRemoteRef") -> "_RPCRemoteRef":
    """The same place in the main program, reached over the line for long calls."""
    return _RPCRemoteRef(plugin._client.second_line(), plugin._path)


class _RPCRemoteRef:
    """Transparent client proxy."""

    __slots__ = ("_client", "_path")

    def __init__(self, client: KernelRPCClient, path: tuple[str, ...]):
        self._client = client
        self._path = path

    def __getattr__(self, name: str) -> "_RPCRemoteRef":
        if name.startswith("_RPCRemoteRef__") or name in ("_client", "_path"):
            return object.__getattribute__(self, name)
        return _RPCRemoteRef(self._client, self._path + (name,))

    def __getitem__(self, key: Any) -> "_RPCRemoteRef":
        return _RPCRemoteRef(self._client, self._path + (str(key),))

    def __bool__(self) -> bool:
        return True

    def __call__(self, *args, **kwargs) -> Any:
        method_path = ".".join(self._path)
        return self._client.call(method_path, list(args), dict(kwargs))

    def __repr__(self) -> str:
        return f"<_RPCRemoteRef path={'.'.join(self._path) or '<root>'}>"
