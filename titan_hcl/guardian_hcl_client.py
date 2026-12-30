"""titan_hcl/guardian_hcl_client.py — Bus-message client replacing the in-process Guardian attribute on
TitanKernel + TitanHCL.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from typing import Any, Optional

from titan_hcl.bus import (
    MODULE_CRASHED,
    MODULE_HEARTBEAT,
    MODULE_READY,
    MODULE_RELOAD_REQUEST,
    MODULE_RESTART_REQUEST,
    MODULE_SHUTDOWN,
    MODULE_START_REQUEST,
    MODULE_STOP_REQUEST,
    MODULE_NAME_ALL,
    SUPERVISION_CHILD_DOWN,
    SUPERVISION_CHILD_RESTARTED,
    make_msg,
)
from titan_hcl._phase_c_constants import MODULE_RELOAD_DEFAULT_TIMEOUT_S

# Longer than loading the code (60 s), the end of the old one (15 s) and the start of the new one (60 s) together: MODULE_*_LIMIT_S in the orchestrator.
MODULE_RESTART_ANSWER_LIMIT_S = 140.0

logger = logging.getLogger(__name__)


class GuardianHCLClient:
    """Thin bus-message client mirroring Guardian's public API."""

    def __init__(self, bus):
        self._bus = bus
        self._shm_reader = None
        try:
            from titan_hcl.api.shm_reader_bank import ShmReaderBank
            from titan_hcl.core.state_registry import resolve_titan_id
            self._shm_reader = ShmReaderBank(titan_id=resolve_titan_id())
        except Exception as _shm_init_err:  # noqa: BLE001
            logger.debug(
                "[GuardianHCLClient] SHM reader init deferred (test "
                "harness or pre-boot): %s — falling back to event cache",
                _shm_init_err)
        # State cache populated by bus events. Each value is a dict with
        # keys: state, restart_count, last_event_ts.
        self._modules_cache: dict[str, dict] = {}
        self._reload_status_reader = None
        # Subscribe to status-population events. The bus.subscribe API
        # returns a queue; for our event-driven cache we want a callback
        # pattern instead. We attach a small dispatcher thread.
        self._stop_event = threading.Event()
        self._cache_queue = self._bus.subscribe(
            "guardian",
            types=[
                MODULE_READY, MODULE_HEARTBEAT, MODULE_CRASHED, MODULE_SHUTDOWN,
                SUPERVISION_CHILD_RESTARTED, SUPERVISION_CHILD_DOWN,
            ],
            reply_only=False,
        )
        self._dispatcher_thread = threading.Thread(
            target=self._dispatch_loop,
            name="guardian-hcl-client-dispatcher",
            daemon=True,
        )
        self._dispatcher_thread.start()

    # ─────────────── Cache event handling ───────────────

    def _dispatch_loop(self) -> None:
        from queue import Empty
        while not self._stop_event.is_set():
            try:
                msg = self._cache_queue.get(timeout=0.5)
            except Empty:
                continue
            except Exception:
                continue
            try:
                self._handle_event(msg)
            except Exception as e:  # noqa: BLE001
                logger.debug("[GuardianHCLClient] event handler error: %s", e)

    def _handle_event(self, msg: dict) -> None:
        mtype = msg.get("type")
        payload = msg.get("payload", {}) or {}
        name = payload.get("name") or payload.get("module")

        if not name:
            return

        if mtype == MODULE_READY:
            slot = self._modules_cache.setdefault(name, {})
            slot["state"] = "running"
            slot["last_event_ts"] = time.time()
        elif mtype == MODULE_HEARTBEAT:
            slot = self._modules_cache.setdefault(name, {})
            slot["state"] = "running"
            slot["last_event_ts"] = time.time()
        elif mtype == MODULE_CRASHED:
            slot = self._modules_cache.setdefault(name, {})
            slot["state"] = "crashed"
            slot["last_event_ts"] = time.time()
        elif mtype == MODULE_SHUTDOWN:
            slot = self._modules_cache.setdefault(name, {})
            slot["state"] = "stopped"
            slot["last_event_ts"] = time.time()
        elif mtype == SUPERVISION_CHILD_RESTARTED:
            slot = self._modules_cache.setdefault(name, {})
            slot["restart_count"] = slot.get("restart_count", 0) + 1
            slot["last_event_ts"] = time.time()
        elif mtype == SUPERVISION_CHILD_DOWN:
            slot = self._modules_cache.setdefault(name, {})
            slot["state"] = "crashed"
            slot["last_event_ts"] = time.time()

    # ─────────────── Guardian API surface (thin) ───────────────

    def register(self, spec) -> None:
        """Catalog ownership moved to guardian_hcl process — registers are no-ops from the plugin side. Raises so any
        straggler call is found loudly.
        """
        raise RuntimeError(
            "Guardian.register() is not callable from the titan_hcl process "
            "under Phase 6. The module catalog is owned by guardian_hcl "
            "(see titan_hcl/module_catalog.py:build_catalog). "
            f"Attempted spec name={getattr(spec, 'name', '?')!r}.")

    def start(self, name: str) -> bool:
        self._bus.publish(make_msg(
            MODULE_START_REQUEST, src="titan_hcl", dst="guardian_hcl_lifecycle",
            payload={"name": name},
        ))
        return True

    def stop(self, name: str, reason: str = "requested") -> bool:
        self._bus.publish(make_msg(
            MODULE_STOP_REQUEST, src="titan_hcl", dst="guardian_hcl_lifecycle",
            payload={"name": name, "reason": reason},
        ))
        return True

    def restart_module(self, name: str, reason: str = "requested",
                       timeout: float = MODULE_RESTART_ANSWER_LIMIT_S) -> dict:
        """Ask for a restart and wait for its end: {ok, module, status, reason, new_pid, …}."""
        swap_id = uuid.uuid4().hex
        self._bus.publish(make_msg(
            MODULE_RESTART_REQUEST, src="titan_hcl", dst="guardian_hcl_lifecycle",
            payload={"name": name, "reason": reason, "swap_id": swap_id},
        ))
        end = self._wait_for_the_end(name, swap_id, timeout) or {
            "status": "timeout", "reason": f"no_answer_in_{timeout:.0f}s", "new_pid": 0}
        return {**end, "module": name, "ok": end["status"] == "ready"}

    def _wait_for_the_end(self, name: str, swap_id: str, timeout: float) -> Optional[dict]:
        """How the exchange with this number ended, from reload_status.bin; None after the timeout."""
        reader = self._ensure_reload_status_reader()
        deadline = time.time() + timeout
        while time.time() < deadline:
            if reader is not None:
                try:
                    entry = reader.read_swap(name, swap_id)
                except Exception:  # noqa: BLE001
                    entry = None
                if entry is not None and entry.is_terminal:
                    return entry.as_result_dict()
            time.sleep(0.1)
        return None

    async def reload_module(self, name: str,
                            timeout: float = MODULE_RELOAD_DEFAULT_TIMEOUT_S,
                            **kwargs) -> dict:
        """Publish MODULE_RELOAD_REQUEST + poll the reload_status SHM slot."""
        swap_id = uuid.uuid4().hex

        payload = {"module_name": name, "swap_id": swap_id}
        for k, v in kwargs.items():
            if isinstance(v, (str, int, float, bool, type(None), dict, list, tuple)):
                payload[k] = v

        self._bus.publish(make_msg(
            # reload EXECUTES in titan_hcl (real Orchestrator) via the lifecycle
            # subscriber — NOT guardian_hcl's metadata-only orch.
            MODULE_RELOAD_REQUEST, src="titan_hcl", dst="guardian_hcl_lifecycle",
            payload=payload,
        ))

        t0 = time.time()
        result = await asyncio.get_event_loop().run_in_executor(
            None, self._wait_for_the_end, name, swap_id, timeout)
        if result is not None:
            return result
        return {"status": "timeout", "name": name,
                "elapsed_s": time.time() - t0}

    def _ensure_reload_status_reader(self):
        """Lazy-construct the reload_status.bin reader."""
        existing = getattr(self, "_reload_status_reader", None)
        if existing is not None:
            return existing
        try:
            from titan_hcl.core.reload_status import ReloadStatusReader
            from titan_hcl.core.state_registry import resolve_titan_id
            self._reload_status_reader = ReloadStatusReader(
                titan_id=resolve_titan_id())
        except Exception as e:  # noqa: BLE001
            logger.debug(
                "[GuardianHCLClient] reload_status reader init deferred "
                "(pre-boot / test harness): %s", e)
            self._reload_status_reader = None
        return self._reload_status_reader

    def stop_all(self, reason: str = "shutdown") -> None:
        """Broadcast a stop request to guardian_hcl."""
        self._bus.publish(make_msg(
            MODULE_STOP_REQUEST, src="titan_hcl", dst="guardian_hcl_lifecycle",
            payload={"name": MODULE_NAME_ALL, "reason": reason},
        ))

    def start_all(self) -> None:
        """No-op from plugin side — guardian_hcl boots autostart modules at its own start (see
        scripts/guardian_hcl.py:run). Provided so legacy callers continue to work without raising.
        """
        return

    # ─────────────── Read paths (cache-served) ───────────────

    def is_running(self, name: str) -> bool:
        # Match legacy Guardian.is_running which reads ModuleState.RUNNING.value
        # = "running" (lowercase). dashboard.py:2182 also tests against
        # "running" — keep the case consistent fleet-wide.
        return self._modules_cache.get(name, {}).get("state") == "running"

    def get_status(self) -> dict:
        """Return `{module_name: {state, pid, rss_mb, uptime, layer, ...}}` matching the legacy in-process
        Guardian.get_status() shape.
        """
        # PRIMARY — SHM (guardian_state.bin) path
        if self._shm_reader is not None:
            try:
                payload = self._shm_reader.read_guardian_state() or {}
                modules = payload.get("modules") or {}
                if modules:
                    return dict(modules)
            except Exception as e:  # noqa: BLE001
                logger.debug(
                    "[GuardianHCLClient] SHM read failed, falling back to "
                    "event cache: %s", e)
        return {
            name: {
                "state": info.get("state", "stopped"),
                "restart_count": info.get("restart_count", 0),
                # Legacy fields — not tracked in cache; consumers .get() them.
                "pid": info.get("pid", 0),
                "rss_mb": info.get("rss_mb", 0.0),
                "uptime": info.get("uptime", 0),
                "restarts_in_window": info.get("restarts_in_window", 0),
                "last_heartbeat_age": info.get("last_heartbeat_age", -1),
                "layer": info.get("layer", "L?"),
                "start_method": info.get("start_method", "fork"),
                "adopted": info.get("adopted", False),
                "adopt_ts": info.get("adopt_ts", 0.0),
            }
            for name, info in self._modules_cache.items()
        }

    def get_modules_by_layer(self) -> dict[str, list[str]]:
        return {}

    def layer_stats(self) -> dict:
        return {}

    def enable(self, name: str) -> bool:
        """Enable a previously-disabled module. Forwards to guardian_hcl via a START_REQUEST (Guardian.enable()
        reinitializes the slot then calls start()). guardian_hcl process handles the enable+start sequence in its
        existing Guardian.start() implementation.
        """
        return self.start(name)

    @property
    def _modules(self) -> dict:
        """Snapshot of the module-state cache. Used by plugin.py for status logging; mutation is not supported (event-
        driven).
        """
        return dict(self._modules_cache)

    def drain_send_queues(self) -> int:
        """worker send queues live in guardian_hcl process; the kernel-rs broker fans messages by name. The bus _poll_fn
        historically called this; we keep it as a no-op so any residual wiring stays safe.
        """
        return 0

    def monitor_tick(self) -> None:
        """Supervision loop runs in guardian_hcl process."""
        return

    # ─────────────── Cleanup ───────────────

    def shutdown(self) -> None:
        self._stop_event.set()
