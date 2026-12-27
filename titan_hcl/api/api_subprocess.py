"""api_subprocess.py — Guardian-supervised L3 API subprocess entry."""
from __future__ import annotations

import logging
import os
import threading
import time
from queue import Empty
from typing import Any

from titan_hcl.bus import (
    MODULE_HEARTBEAT,
    OBSERVATORY_EVENT,
    make_msg,
)
from titan_hcl import bus

logger = logging.getLogger(__name__)


HEARTBEAT_INTERVAL_S = 30.0
KERNEL_CONNECT_TIMEOUT_S = 30.0


def _adopt_listen_fd(host: str, fd: int):
    """kernel socket activation: wrap the listening socket fd the kernel pre-bound and handed us on
    `TITAN_API_LISTEN_FD` (dup'd onto a fixed descriptor in our pre-exec). We serve uvicorn on THIS socket instead
    of binding our own.
    """
    import socket as _socket
    fam = _socket.AF_INET6 if (host and ":" in host) else _socket.AF_INET
    # fileno=fd wraps the inherited descriptor without re-creating it.
    sock = _socket.socket(fam, _socket.SOCK_STREAM, fileno=fd)
    sock.setblocking(False)
    return sock


def _await_health_ready(plugin, kernel_proxy, timeout_s: float) -> None:
    """reload-child readiness gate."""
    import time as _t
    try:
        from titan_hcl.api.dashboard import (
            _get_health_summary_cached, _start_health_warmer)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "[api_subprocess] readiness-gate import failed (%s) — binding immediately", e)
        return
    try:
        _start_health_warmer(plugin, kernel_proxy)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "[api_subprocess] health-warmer start failed (%s) — binding immediately", e)
        return
    deadline = _t.time() + timeout_s
    while _t.time() < deadline:
        try:
            if _get_health_summary_cached() is not None:
                logger.info(
                    "[api_subprocess] reload child health-warm — starting accept loop on shared listen socket now (OLD kept all "
                    "traffic during warmup)")
                return
        except Exception:  # noqa: BLE001
            pass
        _t.sleep(0.2)
    logger.warning(
        "[api_subprocess] reload-child readiness gate timed out after %.0fs — binding anyway (may briefly 503 until "
        "warm)", timeout_s)


def _send_msg(send_queue, msg_type: str, src: str, dst: str,
              payload: dict, rid: str | None = None) -> None:
    """Standard worker → bus message helper. Mirrors emot_cgn_worker / etc."""
    try:
        send_queue.put_nowait(make_msg(msg_type, src, dst, payload, rid=rid))
    except Exception as e:
        logger.warning("[ApiSubprocess] _send_msg failed (%s): %s", msg_type, e)


def _send_heartbeat(send_queue, name: str) -> None:
    """Standard MODULE_HEARTBEAT — mirrors guardian's expected pattern."""
    _send_msg(send_queue, MODULE_HEARTBEAT, name, "guardian", {})


# ── Subprocess main ─────────────────────────────────────────────────


def api_subprocess_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """L3 module entry — Guardian supervised. Runs uvicorn in this process."""
    import asyncio
    import os

    from titan_hcl.core.state_registry import resolve_titan_id
    titan_id = resolve_titan_id()

    logger.info("[ApiSubprocess] starting (titan_id=%s, pid=%d)",
                titan_id, os.getpid())

    from titan_hcl.core.kernel_rpc import KernelRPCClient
    rpc_client = KernelRPCClient(
        titan_id=titan_id, connect_timeout_s=KERNEL_CONNECT_TIMEOUT_S)
    plugin_proxy = rpc_client.get_plugin_proxy()

    _rpc_connect_stop = threading.Event()

    def _kernel_rpc_connect_loop():
        attempt = 0
        while not _rpc_connect_stop.is_set():
            attempt += 1
            try:
                rpc_client.connect()
                logger.info(
                    "[ApiSubprocess] kernel_rpc connected (attempt %d) — "
                    "mutating/plugin-proxy endpoints now live", attempt)
                return
            except Exception as e:  # noqa: BLE001
                logger.info(
                    "[ApiSubprocess] kernel_rpc not ready yet (attempt %d): "
                    "%s — serving SHM-direct reads meanwhile, retrying in 5s",
                    attempt, e)
                _rpc_connect_stop.wait(5.0)

    _rpc_connect_thread = threading.Thread(
        target=_kernel_rpc_connect_loop, daemon=True,
        name="api-kernel-rpc-connect")
    _rpc_connect_thread.start()
    logger.info(
        "[ApiSubprocess] kernel_rpc connect deferred to background thread "
        "(standalone L3 — uvicorn + SHM reads do not block on L2)")

    from titan_hcl.api.shm_reader_bank import ShmReaderBank
    from titan_hcl.api.command_sender import CommandSender
    from titan_hcl.api.state_accessor import TitanStateAccessor

    shm_bank = ShmReaderBank(titan_id=titan_id)
    command_sender = CommandSender(send_queue=send_queue)
    titan_state = TitanStateAccessor(
        shm=shm_bank,
        commands=command_sender,
        full_config=config,
    )

    from titan_hcl.api.chat_bridge_client import ChatBridgeClient
    chat_bridge_client = ChatBridgeClient(send_queue=send_queue)

    from titan_hcl.api.agno_bridge_client import AgnoBridgeClient
    agno_bridge_client = AgnoBridgeClient(send_queue=send_queue)

    # 3. Build local EventBus (websocket subscribers live in THIS process)
    from titan_hcl.api.events import EventBus
    event_bus = EventBus()

    # 4. Heartbeat thread (sends MODULE_HEARTBEAT every 30s)
    _hb_stop = threading.Event()

    def _heartbeat_loop():
        while not _hb_stop.is_set():
            _send_heartbeat(send_queue, name)
            _hb_stop.wait(HEARTBEAT_INTERVAL_S)

    hb_thread = threading.Thread(
        target=_heartbeat_loop, daemon=True, name="api-heartbeat")
    hb_thread.start()

    _mh_stop = threading.Event()
    _mh_interval_s = float(config.get("microkernel", {}).get(
        "memory_hygiene_interval_s", 60.0))

    def _memory_hygiene_loop():
        if _mh_interval_s <= 0:
            logger.info("[MemHygiene:api] disabled (interval_s=%s)",
                        _mh_interval_s)
            return
        logger.info("[MemHygiene:api] starting (interval_s=%.1f)",
                    _mh_interval_s)
        libc = None
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
        except OSError as e:
            logger.warning("[MemHygiene:api] libc.so.6 unavailable (%s) — "
                           "running gc.collect() only", e)
        import gc
        while not _mh_stop.is_set():
            if _mh_stop.wait(_mh_interval_s):
                return
            try:
                t0 = time.time()
                n_collected = gc.collect()
                t1 = time.time()
                trim_result = -1
                if libc is not None:
                    try:
                        trim_result = libc.malloc_trim(0)
                    except Exception as trim_err:  # noqa: BLE001
                        logger.debug(
                            "[MemHygiene:api] malloc_trim failed: %s",
                            trim_err)
                t2 = time.time()
                logger.info(
                    "[MemHygiene:api] gc=%d freed (%.1fms) trim=%d (%.1fms)",
                    n_collected, (t1 - t0) * 1000,
                    trim_result, (t2 - t1) * 1000)
            except Exception as e:  # noqa: BLE001
                logger.warning("[MemHygiene:api] cycle failed: %s", e)

    mh_thread = threading.Thread(
        target=_memory_hygiene_loop, daemon=True, name="api-mem-hygiene")
    mh_thread.start()

    # 5. Bus listener thread — translate OBSERVATORY_EVENT → event_bus.emit()
    _bus_stop = threading.Event()
    _ws_loop_holder: dict[str, Any] = {"loop": None}

    def _bus_listener_loop():
        """Translate kernel-side OBSERVATORY_EVENT bus msgs into local event_bus.emit() calls for WebSocket subscribers."""
        while not _bus_stop.is_set():
            try:
                msg = recv_queue.get(timeout=1.0)
            except Empty:
                continue
            except Exception as e:
                logger.warning("[ApiSubprocess] bus recv error: %s", e)
                continue

            msg_type = msg.get("type")
            if chat_bridge_client.handle_response(msg):
                continue
            if agno_bridge_client.handle_response(msg):
                continue
            if msg_type == OBSERVATORY_EVENT:
                payload = msg.get("payload", {})
                ev_type = payload.get("event_type", "unknown")
                ev_data = payload.get("data", {})
                loop = _ws_loop_holder.get("loop")
                if loop is not None:
                    try:
                        asyncio.run_coroutine_threadsafe(
                            event_bus.emit(ev_type, ev_data), loop)
                    except Exception as e:
                        # Per directive_error_visibility: WARNING+ in critical
                        # paths so silent dispatch failures surface in logs.
                        logger.warning(
                            "[ApiSubprocess] event_bus dispatch err (%s): %s",
                            ev_type, e)
            elif msg_type == bus.RELOAD:
                # Hot-reload API routes (Layer 2 hot-reload — preserved across
                # subprocess boundary). Triggered via /v4/reload-api.
                logger.info("[ApiSubprocess] RELOAD received — rebuilding app")
                # Note: in subprocess mode reload-api is a kernel→api signal,
                # not the legacy in-process swap. We just exit; Guardian
                # restarts us with fresh code on next CONFIG_RELOAD or restart.
                _bus_stop.set()
                return
            # Other bus types ignored — not for the API.

    bus_thread = threading.Thread(
        target=_bus_listener_loop, daemon=True, name="api-bus-listener")
    bus_thread.start()

    from titan_hcl.api import create_app
    api_cfg = config.get("api", {})
    app = create_app(plugin_proxy, event_bus, api_cfg, agent=None,
                     titan_state=titan_state,
                     chat_bridge_bus=chat_bridge_client,
                     agno_bridge=agno_bridge_client)

    # 7. Start uvicorn (serve() blocks).: legacy
    # MODULE_READY emit DELETED — api readiness is its SHM slot (api_main
    # ModuleStateWriter), not a bus broadcast.
    import uvicorn
    host = api_cfg.get("host", "127.0.0.1")
    # TITAN_API_PORT env var override for shadow kernel boot
    # (titan_hcl.py sets it from --shadow-port). Falls back to config
    # api.port for normal boots.
    _env_port = os.environ.get("TITAN_API_PORT")
    if _env_port:
        try:
            port = int(_env_port)
            logger.info("[api_subprocess] B.1 shadow port override: TITAN_API_PORT=%d", port)
        except ValueError:
            logger.warning("[api_subprocess] invalid TITAN_API_PORT=%s — using config", _env_port)
            port = int(api_cfg.get("port", 7777))
    else:
        port = int(api_cfg.get("port", 7777))
    uvi_config = uvicorn.Config(
        app=app, host=host, port=port, log_level="info", access_log=False,
    )
    server = uvicorn.Server(uvi_config)

    _listen_sock = None
    _listen_fd_env = os.environ.get("TITAN_API_LISTEN_FD")
    if _listen_fd_env:
        if os.environ.get("TITAN_API_RELOAD_CHILD") == "1":
            _await_health_ready(titan_state, plugin_proxy, timeout_s=25.0)
        try:
            _listen_sock = _adopt_listen_fd(host, int(_listen_fd_env))
            logger.info(
                "[api_subprocess] socket activation — serving on kernel-owned listen fd %s (%s:%d)", _listen_fd_env, host, port)
        except (ValueError, OSError) as e:
            logger.error(
                "[api_subprocess] failed to adopt TITAN_API_LISTEN_FD=%s (%s) — falling back to self-bind (reload not "
                "zero-downtime)",
                _listen_fd_env, e)
            _listen_sock = None

    # Capture the event loop reference so the bus listener can schedule
    # event_bus.emit() coroutines on it.
    async def _set_loop_ref():
        _ws_loop_holder["loop"] = asyncio.get_running_loop()

    async def _serve_with_loop_capture():
        await _set_loop_ref()
        if _listen_sock is not None:
            # serve on the kernel-owned inherited listen socket
            # (uvicorn skips its own bind; one shared accept queue).
            await server.serve(sockets=[_listen_sock])
        else:
            await server.serve()

    try:
        logger.info(
            "[ApiSubprocess] uvicorn starting on %s:%d", host, port)
        asyncio.run(_serve_with_loop_capture())
    except Exception as e:
        logger.error("[ApiSubprocess] uvicorn failed: %s", e, exc_info=True)
    finally:
        _hb_stop.set()
        _bus_stop.set()
        _rpc_connect_stop.set()
        try:
            rpc_client.close()
        except Exception:
            pass
        logger.info("[ApiSubprocess] shutdown complete")
