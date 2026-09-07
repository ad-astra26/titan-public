"""worker_bus_bootstrap — env-driven dual-mode helper for Guardian-spawned workers."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# Env variable names — keep in one place; kernel writes, worker reads
ENV_BUS_SOCKET_PATH = "TITAN_BUS_SOCKET_PATH"
ENV_BUS_TITAN_ID = "TITAN_BUS_TITAN_ID"
ENV_BUS_KEYPAIR_PATH = "TITAN_BUS_KEYPAIR_PATH"


def _try_load_identity_secret(keypair_path: str) -> Optional[bytes]:
    """Read a Solana keypair JSON file and return its 32-byte Ed25519 secret_seed."""
    try:
        path = Path(keypair_path)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if not isinstance(data, list) or len(data) == 0:
            return None
        full = bytes(int(b) & 0xFF for b in data)
        # 32-byte raw seed → use as-is. 64-byte Solana keypair → take first 32.
        # Other lengths → reject (not a recognized format).
        if len(full) == 32:
            return full
        if len(full) == 64:
            return full[:32]
        return None
    except (OSError, ValueError, TypeError):
        return None


def setup_worker_bus(name: str, recv_q, send_q,
                     *, env=None,
                     topics: Optional[list] = None,
                     reply_only: bool = False,
                     phase_b_reload_swap_id: Optional[str] = None,
                     ) -> Tuple[object, object, Optional[object]]:
    """Resolve the worker's bus transport."""
    env = env if env is not None else os.environ
    sock_path = env.get(ENV_BUS_SOCKET_PATH)
    titan_id = env.get(ENV_BUS_TITAN_ID)
    keypair_path = env.get(ENV_BUS_KEYPAIR_PATH)
    if not sock_path or not titan_id or not keypair_path:
        missing = [
            v for v, present in [
                (ENV_BUS_SOCKET_PATH, sock_path),
                (ENV_BUS_TITAN_ID, titan_id),
                (ENV_BUS_KEYPAIR_PATH, keypair_path),
            ] if not present
        ]
        raise RuntimeError(
            f"setup_worker_bus for '{name}' requires bus-socket env vars (missing: {','.join(missing)}). Under fleet-wide the kernel-rs broker "
            f"is the only supported transport; mp.Queue legacy-fallback was retired in D8-2 2026-05-16."
        )
    secret = _try_load_identity_secret(keypair_path)
    if secret is None:
        raise RuntimeError(
            f"setup_worker_bus for '{name}' requires readable identity "
            f"keypair at '{keypair_path}' (file missing, malformed, or "
            f"chmod 0600 violated). mp.Queue legacy-fallback retired in "
            f"D8-2 2026-05-16."
        )
    # All systems go for socket mode
    try:
        from titan_hcl.core.bus_authkey import derive_bus_authkey
        from titan_hcl.core.bus_socket import BusSocketClient
        authkey = derive_bus_authkey(secret)

        if phase_b_reload_swap_id is not None:
            logger.info(
                "[worker_bus_bootstrap] worker '%s' is a reload-spawn "
                "(swap_id=%s) — readiness via pid-validated SHM slot, "
                "no adopt emit", name, str(phase_b_reload_swap_id)[:8])

        client = BusSocketClient(
            titan_id=titan_id,
            authkey=authkey,
            name=name,
            sock_path=Path(sock_path),
            topics=list(topics) if topics else None,
            reply_only=reply_only,
            on_subscribe_ack=None,
        )
        client.start()
        sq = client.inbound_queue()
        # Boot log mirrors subscriber-intent declarations.
        # reply_only=True wins the log even with topics — it's the canonical
        # intent for RPC-only / writer-service / proxy-alias workers.
        if reply_only:
            logger.info(
                "[worker_bus_bootstrap] worker '%s' attached to bus broker at %s (reply_only=True — receives ONLY targeted "
                "dst=%s messages)",
                name, sock_path, name)
        elif topics:
            logger.info(
                "[worker_bus_bootstrap] worker '%s' attached to bus broker at %s "
                "(topics=%s)", name, sock_path, list(topics))
        else:
            logger.warning(
                "[worker_bus_bootstrap] worker '%s' attached to bus broker at %s WITH NEITHER topics NOR reply_only=True — "
                "regression: broker will WARN+drop every broadcast. Declare ModuleSpec.broadcast_topics OR set reply_only=True.",
                name, sock_path)
        return sq, sq, client
    except Exception as e:  # noqa: BLE001
        logger.error(
            "[worker_bus_bootstrap] worker '%s' SOCKET MODE INIT FAILED: %s — "
            "falling back to mp.Queue LEGACY MODE. Worker is off-contract; "
            "rest of fleet expects socket mode. Investigate the exception "
            "trace below + restore socket mode for this worker.",
            name, e, exc_info=True)
        if recv_q is None or send_q is None:
            raise RuntimeError(
                f"setup_worker_bus for '{name}' must succeed in socket mode — "
                f"Guardian set queues to None (broker attached) but socket "
                f"setup failed (see prior WARNING/ERROR for cause). Worker "
                f"cannot run without queues."
            )
        return recv_q, send_q, None
