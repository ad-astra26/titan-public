#!/usr/bin/env python3
"""scripts/_titan_bus_client_helpers.py — shared bus-client builder for the / peer-spawn process trio
(guardian_hcl, titan_hcl, titan_hcl_api).
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Optional

logger = logging.getLogger(__name__)


def _resolve_wallet_path(config: dict) -> str:
    """Resolve the identity keypair path from config, absolutized to repo root."""
    network_cfg = config.get("network", {})
    wallet_path = network_cfg.get(
        "wallet_keypair_path", "data/titan_identity_keypair.json")
    # Expand ~ FIRST: a "~/.config/solana/id.json" value is not os.path.isabs(),
    # so without this it would be joined onto the repo root as a literal "~"
    # path (ENXIO at load). expanduser makes it the real absolute home path.
    wallet_path = os.path.expanduser(wallet_path)
    if not os.path.isabs(wallet_path):
        wallet_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", wallet_path))
    return wallet_path


def seed_broker_env(titan_id: str, config: dict) -> None:
    """Seed the legacy broker env vars that `setup_worker_bus` reads."""
    from titan_hcl.core.bus_socket import bus_sock_path
    from titan_hcl.core.worker_bus_bootstrap import (
        ENV_BUS_SOCKET_PATH, ENV_BUS_TITAN_ID, ENV_BUS_KEYPAIR_PATH,
    )
    os.environ[ENV_BUS_SOCKET_PATH] = str(bus_sock_path(titan_id))
    os.environ[ENV_BUS_TITAN_ID] = str(titan_id)
    os.environ[ENV_BUS_KEYPAIR_PATH] = str(_resolve_wallet_path(config))


def build_bus_and_client(
    titan_id: str,
    config: dict,
    *,
    subscriber_name: str,
    broadcast_topics: Optional[list] = None,
    reply_only: bool = False,
):
    """Construct DivineBus + outbound BusSocketClient."""
    from titan_hcl.bus import DivineBus
    from titan_hcl.core.bus_authkey import derive_bus_authkey
    from titan_hcl.core.bus_socket import BusSocketClient, bus_sock_path
    from titan_hcl.core.worker_bus_bootstrap import _try_load_identity_secret

    wallet_path = _resolve_wallet_path(config)

    identity_secret = _try_load_identity_secret(wallet_path)
    if identity_secret is None:
        raise RuntimeError(
            f"{subscriber_name} cannot start — identity keypair unreadable at '{wallet_path}'. broker requires the Solana keypair to derive the bus "
            f"authkey (HKDF-SHA256).")

    authkey = derive_bus_authkey(identity_secret)
    # bus_sock_path returns pathlib.Path; coerce to str so env-var
    # assignments + BusSocketClient (which accepts either, but we set
    # os.environ below which requires str) are happy.
    sock_path = str(bus_sock_path(titan_id))

    bus = DivineBus(maxsize=10000)

    client = BusSocketClient(
        titan_id=titan_id,
        authkey=authkey,
        name=subscriber_name,
        sock_path=sock_path,
        topics=broadcast_topics,
        reply_only=reply_only,
    )
    client.start()
    bus.attach_client(client)

    from titan_hcl.core.worker_bus_bootstrap import (
        ENV_BUS_SOCKET_PATH, ENV_BUS_TITAN_ID, ENV_BUS_KEYPAIR_PATH,
    )
    os.environ[ENV_BUS_SOCKET_PATH] = str(sock_path)
    os.environ[ENV_BUS_TITAN_ID] = str(titan_id)
    os.environ[ENV_BUS_KEYPAIR_PATH] = str(wallet_path)

    return bus, client


def start_inbound_dispatcher(bus, client, stop_event: threading.Event) -> threading.Thread:
    """Drain the BusSocketClient inbound deque into the local DivineBus."""
    inbound_lock = client._inbound_lock
    wake_cond = client._wake_cond
    inbound_deque = client._inbound
    stop_evt = client._stop_event  # client's own stop

    def _loop():
        predicate = lambda: bool(inbound_deque) or stop_evt.is_set() or stop_event.is_set()
        while not stop_event.is_set():
            with inbound_lock:
                wake_cond.wait_for(predicate, timeout=1.0)
                drained = list(inbound_deque)
                inbound_deque.clear()
            for msg in drained:
                try:
                    bus.publish_in_process(msg)
                except Exception as e:  # noqa: BLE001
                    logger.debug("[%s] inbound re-publish error: %s",
                                 client.name, e)

    t = threading.Thread(
        target=_loop, name=f"{client.name}-inbound", daemon=True)
    t.start()
    return t
