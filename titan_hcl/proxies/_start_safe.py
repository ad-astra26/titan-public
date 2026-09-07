"""Shared helper for proxy _ensure_started — detects asyncio context and avoids blocking the event loop."""
import asyncio
import logging
import threading
from typing import Callable

logger = logging.getLogger(__name__)

# One lock per (proxy_instance, module_name) so multiple concurrent
# endpoint calls don't spawn duplicate start threads.
_start_locks: dict[tuple, threading.Lock] = {}
_start_locks_lock = threading.Lock()


def _get_lock(proxy_id: int, module: str) -> threading.Lock:
    key = (proxy_id, module)
    with _start_locks_lock:
        lock = _start_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _start_locks[key] = lock
        return lock


def ensure_started_async_safe(
    guardian,
    module: str,
    proxy_id: int,
    proxy_label: str = "Proxy",
) -> bool:
    """Start the module if not running, safe to call from both sync (worker) and async (FastAPI) contexts."""
    if guardian is None:
        try:
            from titan_hcl.core.module_ready_shm import (
                get_module_ready_reader,
            )
            reader = get_module_ready_reader()
            if reader.is_running(module):
                return True
            return True
        except Exception:
            # SHM totally unavailable — optimistic-True fallback.
            return True
    is_alive = getattr(guardian, "is_started", guardian.is_running)
    if is_alive(module):
        return True
    try:
        asyncio.get_running_loop()
        in_event_loop = True
    except RuntimeError:
        in_event_loop = False

    if not in_event_loop:
        # Sync caller (worker process) — safe to block.
        logger.info("[%s] First use — starting %s module (sync)...",
                    proxy_label, module)
        guardian.start(module)
        return True

    lock = _get_lock(proxy_id, module)
    if lock.acquire(blocking=False):
        def _go():
            try:
                logger.info(
                    "[%s] First use from async context — starting %s "
                    "in background thread (event loop unblocked)...",
                    proxy_label, module,
                )
                guardian.start(module)
            except Exception as e:
                logger.warning("[%s] Async start for %s failed: %s",
                               proxy_label, module, e)
            finally:
                lock.release()
        threading.Thread(
            target=_go, name=f"{proxy_label}-start-{module}", daemon=True
        ).start()
    return False
