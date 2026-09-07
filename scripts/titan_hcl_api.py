#!/usr/bin/env python3
"""scripts/titan_hcl_api.py — kernel-rs peer (L3 api)."""
import logging
import os
import sys

# Ensure project root is on path
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

# ps identity as first I/O.
try:
    import setproctitle as _spt
    _spt.setproctitle("titan_hcl_api")
except ImportError:
    pass


def setup_logging() -> None:
    """Configure logging based on merged config plugin_log_level."""
    try:
        from titan_hcl.params import load_titan_params as load_titan_config
        level_str = load_titan_config().get("openclaw", {}).get("plugin_log_level", "INFO")
    except Exception:
        level_str = "INFO"
    level = getattr(logging, level_str.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] [titan_hcl_api] %(message)s",
        datefmt="%H:%M:%S",
    )


def run() -> int:
    setup_logging()
    logger = logging.getLogger(__name__)

    from titan_hcl.params import load_titan_params as load_titan_config
    from titan_hcl.core.state_registry import resolve_titan_id

    cfg = load_titan_config()
    titan_id = resolve_titan_id()
    logger.info("[titan_hcl_api] booting for titan_id=%s pid=%d",
                titan_id, os.getpid())

    api_cfg = cfg.get("api", {}) or {}
    sub_config = {
        "api": api_cfg,
        "microkernel": cfg.get("microkernel", {}),
        "network": cfg.get("network", {}),
        "frontend": cfg.get("frontend", {}),
    }

    subscriber_name = "api"

    broadcast_topics: list = []
    reply_only = True

    import multiprocessing as mp
    legacy_recv = mp.Queue()
    legacy_send = mp.Queue()

    from scripts._titan_bus_client_helpers import seed_broker_env
    seed_broker_env(titan_id, cfg)

    from titan_hcl.core.worker_bus_bootstrap import setup_worker_bus
    bus_client = None
    try:
        recv_queue, send_queue, bus_client = setup_worker_bus(
            subscriber_name, legacy_recv, legacy_send,
            topics=broadcast_topics,
            reply_only=reply_only,
        )
        from titan_hcl.core.worker_lifecycle import install_full_protection
        _wl = install_full_protection()
        logger.info(
            "[titan_hcl_api] worker lifecycle protection: pdeathsig=%s watcher=%s",
            _wl["pdeathsig_installed"], _wl["watcher_started"],
        )
        from titan_hcl.core.worker_swap_handler import (
            SwapHandlerState, set_active_swap_state, start_supervision_thread,
        )
        swap_state = SwapHandlerState(
            name=subscriber_name,
            start_method="spawn",
            watcher_state=_wl["watcher_state"],
            bus_client=bus_client,
        )
        set_active_swap_state(swap_state)
        start_supervision_thread(swap_state)
        logger.info(
            "[titan_hcl_api] bus client attached (name=%s, reply_only=True) "
            "+ swap-handler supervision active",
            subscriber_name)
    except Exception as e:  # noqa: BLE001
        logger.error("[titan_hcl_api] setup_worker_bus failed: %s",
                     e, exc_info=True)
        return 2

    try:
        from titan_hcl.api.api_main import entry as api_entry
        api_entry(recv_queue, send_queue, subscriber_name, sub_config)
        return 0
    except KeyboardInterrupt:
        logger.info("[titan_hcl_api] interrupted")
        return 0
    except Exception as e:  # noqa: BLE001
        logger.error("[titan_hcl_api] crashed: %s", e, exc_info=True)
        return 1
    finally:
        if bus_client is not None:
            try:
                bus_client.stop()
            except Exception:
                pass


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
