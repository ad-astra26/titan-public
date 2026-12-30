"""titan_hcl.reload — the exchange of a living module for a fresh one, for a restart and for a hot reload."""
from __future__ import annotations
import asyncio
import logging
import os
import signal
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from multiprocessing import Process
from queue import Empty
from typing import Callable, Optional

from titan_hcl.bus import (
    AnyQueue,
    BUS_PEER_DIED,
    DivineBus,
    MODULE_CRASHED,
    MODULE_HEARTBEAT,
    MODULE_READY,
    MODULE_RELOAD_REQUEST,
    MODULE_SHUTDOWN,
    SUPERVISION_CHILD_DOWN,
    SUPERVISION_CHILD_RESTARTED,
    SUPERVISION_DEPENDENCY_ACTIVATING,
    SUPERVISION_DEPENDENCY_BLOCKED,
    SUPERVISION_DEPENDENCY_DEGRADED,
    SUPERVISION_DEPENDENCY_RECOVERED,
    SUPERVISION_ESCALATION,
    make_msg,
)
from titan_hcl import bus
from titan_hcl._phase_c_constants import (
    MODULE_RELOAD_DEFAULT_TIMEOUT_S,
    SUPERVISION_DEPENDENCY_ACTIVATION_TIMEOUT_S,
)
from titan_hcl.supervision import (
    Dependency,
    DependencyAction,
    DependencyKind,
    DependencySeverity,
    EscalationDecision,
    ReasonRecord,
    SupervisionReason,
    classify_exit_code,
    kernel_default_decision,
    most_common_reason,
)

logger = logging.getLogger(__name__)

# ── Constants ───────────────────────────────────────────────────────

HEARTBEAT_INTERVAL = 10.0       # seconds between expected heartbeats
HEARTBEAT_TIMEOUT = 90.0        # seconds before declaring a module dead (mainnet-safe: ~Schumann×27)
DEFAULT_RSS_LIMIT_MB = 1500     # per-module RSS limit (MB)
RESTART_BACKOFF_BASE = 2.0      # exponential backoff base (seconds)
MAX_RESTARTS_IN_WINDOW = 5      # max restarts allowed in the sliding window
RESTART_WINDOW_SECONDS = 600.0  # 10-minute sliding window for restart tracking
SUSTAINED_UPTIME_RESET = 300.0  # 5 minutes of uptime before restart count resets
REENABLE_COOLDOWN_S = 180.0    # 3min (was 600) auto-re-enable cooldown
MIN_CPU_DELTA_FOR_ALIVE = 1.0   # seconds of CPU time per heartbeat window proves liveness
MAX_STARVED_CYCLES = 5          # how many consecutive starved-but-alive cycles to tolerate



from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from titan_hcl.orchestrator.module_registry import (
        ModuleInfo,
        ModuleSpec,
        ModuleState,
        ReloadState,
    )


def _mr_symbols():
    """Return (ModuleInfo, ModuleSpec, ModuleState, ReloadState) lazily."""
    from titan_hcl.orchestrator.module_registry import (
        ModuleInfo, ModuleSpec, ModuleState, ReloadState,
    )
    return ModuleInfo, ModuleSpec, ModuleState, ReloadState


class OrchestratorReloadMixin:
    """How a living module is put in the place of itself, for a restart and for a hot reload."""

    async def reload_module(self, module_name: str,
                            new_module_path: Optional[str] = None,
                            timeout_s: float = MODULE_RELOAD_DEFAULT_TIMEOUT_S
                            ) -> dict:
        """initiate per-module hot-reload."""
        swap_id = str(uuid.uuid4())
        return await asyncio.to_thread(
            self._reload_module_sync,
            module_name, new_module_path, timeout_s, swap_id,
        )

    def _reload_module_sync(self, module_name: str,
                            new_module_path: Optional[str],
                            timeout_s: float, swap_id: str) -> dict:
        """Synchronous orchestrator for `reload_module()` + bus MODULE_RELOAD_REQUEST entry point. Runs on
        `_restart_executor`.
        """
        # lazy import to break the
        # titan_hcl.reload ↔ titan_hcl.guardian_hcl circular import.
        from titan_hcl.orchestrator.module_registry import (
            ModuleState, ReloadState,
        )
        started_ts = time.time()

        # ── Step 1: validate + register reload state ──────────────────
        with self._reload_lock:
            info = self._modules.get(module_name)
            if info is None:
                self._write_reload_status(
                    swap_id, module_name, "failed",
                    "unknown_module", started_ts)
                return self._reload_result(
                    swap_id, module_name, "failed",
                    "unknown_module", started_ts)
            if module_name in self._reloads_in_flight or info.reload_in_flight:
                self._write_reload_status(
                    swap_id, module_name, "failed",
                    "reload_in_flight", started_ts)
                return self._reload_result(
                    swap_id, module_name, "failed",
                    "reload_in_flight", started_ts)
            if info.state != ModuleState.RUNNING:
                _orig_state = info.state
                synced = False
                if info.pid is not None and self._pid_alive(info.pid):
                    reader_bank = self._ensure_module_state_reader_bank()
                    slot = reader_bank.read(module_name) if reader_bank else None
                    if (slot is not None and slot.state == "running"
                            and slot.pid == info.pid):
                        info.state = ModuleState.RUNNING
                        synced = True
                        logger.info(
                            "[Guardian] reload '%s': info.state was %s but its SHM slot shows running (pid=%s) — synced to RUNNING before "
                            "reload",
                            module_name, _orig_state.value, info.pid)
                if not synced:
                    self._write_reload_status(
                        swap_id, module_name, "failed",
                        f"not_running:state={_orig_state.value}", started_ts)
                    return self._reload_result(
                        swap_id, module_name, "failed",
                        f"not_running:state={_orig_state.value}", started_ts)
            if info.process is None or info.pid is None:
                self._write_reload_status(
                    swap_id, module_name, "failed",
                    "no_process", started_ts)
                return self._reload_result(
                    swap_id, module_name, "failed",
                    "no_process", started_ts)
            old_pid = info.pid
            rs = ReloadState(
                swap_id=swap_id,
                module_name=module_name,
                old_pid=old_pid,
                started_ts=started_ts,
            )
            self._reloads_in_flight[module_name] = rs
            info.reload_in_flight = True

        deadline = started_ts + timeout_s
        try:
            # ── Step 2: ACK status="spawning" ──────────────────────────
            self._write_reload_status(
                swap_id, module_name, "spawning", None, started_ts)

            # ── Step 3: the exchange ───────────────────────────────────
            stays = self._exchange(info, reason="reload", swap_id=swap_id,
                                   limit_s=max(1.0, deadline - time.time()))
            if stays is not None:
                self._write_reload_status(
                    swap_id, module_name, "rolled_back", stays, started_ts,
                    new_pid=0, old_pid=old_pid)
                return self._reload_result(
                    swap_id, module_name, "rolled_back", stays, started_ts)
            new_pid = info.pid
            self._write_reload_status(
                swap_id, module_name, "adopted", None, started_ts,
                new_pid=new_pid, old_pid=old_pid)

            if not self._wait_for_reload_running(
                    module_name, new_pid, max(1.0, deadline - time.time())):
                self._write_reload_status(
                    swap_id, module_name, "failed",
                    "ready_timeout", started_ts,
                    new_pid=new_pid, old_pid=old_pid)
                return self._reload_result(
                    swap_id, module_name, "failed",
                    "ready_timeout", started_ts)

            # `_wait_for_reload_running` only reads; the state of the module is ours to set.
            with self._module_lock:
                if info.state != ModuleState.RUNNING:
                    info.state = ModuleState.RUNNING
                    info.ready_time = time.time()
                    info.last_heartbeat = time.time()
                    logger.info(
                        "[Guardian] Module '%s' state finalized RUNNING "
                        "post-reload (pid=%s, swap_id=%s)",
                        module_name, info.pid, swap_id)
            self._write_reload_status(
                swap_id, module_name, "ready", None, started_ts,
                new_pid=info.pid, old_pid=old_pid)
            return self._reload_result(
                swap_id, module_name, "ready", None, started_ts)
        finally:
            # Always release supervision authority on this module so
            # monitor_tick can resume per contract.
            with self._reload_lock:
                info.reload_in_flight = False
                self._reloads_in_flight.pop(module_name, None)

    def _exchange(self, info: "ModuleInfo", *, reason: str, limit_s: float,
                  swap_id: Optional[str] = None) -> Optional[str]:
        """Put a fresh process in the place of a living one, without losing what it knows."""
        import multiprocessing
        from titan_hcl.core.spawn_owner import run_on_owner
        name, old = info.spec.name, info.process
        ours, its = multiprocessing.Pipe()
        proc, queue, send_queue = self._make_process(info, gate=its)

        def send_away(why: str) -> str:
            logger.warning("[Guardian] '%s' stays as it is (pid=%s): %s", name, info.pid, why)
            ours.close()
            if proc.pid is not None:
                proc.kill()
                proc.join(timeout=2.0)
            return why

        try:
            run_on_owner(proc.start)
        except Exception as e:  # noqa: BLE001 — the old one is untouched
            return send_away(f"not_started:{e!r}")
        finally:
            its.close()
        until, loaded = time.monotonic() + limit_s, False
        while not loaded and time.monotonic() < until and proc.is_alive():
            try:
                loaded = ours.poll(0.1) and ours.recv() == "loaded"
            except (EOFError, OSError):
                break
        if not loaded:
            proc.join(timeout=1.0)
            return send_away("not_loaded:" + ("too_slow" if proc.is_alive() else f"exit_{proc.exitcode}"))
        with self._module_lock:
            if self._stop_requested or info.process is not old:
                return send_away("stopped_meanwhile")
            self.stop(name, reason=reason, swap_id=swap_id)
            info.queue, info.send_queue = queue, send_queue
            self._listen(info)
            self._is_now(info, proc)
            try:
                ours.send("go")
            except OSError:
                # It died while it waited, and the old one is gone: a plain start is what is left.
                logger.error("[Guardian] '%s': the new process died at the gate; starting another", name)
                self.start(name)
            finally:
                ours.close()
        return None

    def _write_reload_status(self, swap_id: str, module_name: str, status: str,
                             reason: Optional[str], started_ts: float,
                             *, new_pid: int = 0, old_pid: int = 0) -> None:
        """Write one reload status transition to the orchestrator-owned `reload_status.bin` SHM slot."""
        from titan_hcl.core.reload_status import ReloadStatusEntry
        writer = self._ensure_reload_status_writer()
        if writer is None:
            # No SHM (test fixture / non-canonical process) — reload still
            # completes; only the SHM status mirror is skipped.
            return
        entry = ReloadStatusEntry(
            module_name=module_name,
            swap_id=swap_id,
            status=status,
            reason=reason,
            new_pid=int(new_pid or 0),
            old_pid=int(old_pid or 0),
            total_elapsed_ms=int((time.time() - started_ts) * 1000),
            written_at=time.time(),
        )
        try:
            writer.write(module_name, entry)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "[Guardian] reload_status write failed for '%s' "
                "(swap_id=%s, status=%s): %s",
                module_name, swap_id, status, e)

    @staticmethod
    def _reload_result(swap_id: str, module_name: str, status: str,
                       reason: Optional[str], started_ts: float) -> dict:
        """Build the dict returned by `reload_module()` / `_reload_module_sync`. Mirrors MODULE_RELOAD_ACK payload shape"""
        return {
            "swap_id": swap_id,
            "module_name": module_name,
            "status": status,
            "reason": reason,
            "total_elapsed_ms": int((time.time() - started_ts) * 1000),
            "ts": time.time(),
        }

    def _reason_string_to_canonical(self, reason: str) -> SupervisionReason:
        """Map Guardian's free-form reason strings to canonical SupervisionReason enum values per step 2."""
        r = reason.lower()
        if "heartbeat" in r or "starved" in r or "stall" in r:
            return SupervisionReason.HANG
        if "rss" in r or "oom" in r or "memory" in r:
            return SupervisionReason.OOM
        if "exitcode" in r:
            # Try to extract trailing integer
            import re as _re
            m = _re.search(r"(\d+)", reason)
            if m:
                return classify_exit_code(int(m.group(1)))
            return SupervisionReason.PANIC
        if "config" in r:
            return SupervisionReason.CONFIG_ERROR
        if "boot" in r:
            return SupervisionReason.BOOT_FAILURE
        if "killed" in r or "sigkill" in r:
            return SupervisionReason.KILLED
        if "broker_peer_dead" in r or "peer_died" in r:
            return SupervisionReason.PANIC  # broker observed peer death
        if "dependency" in r:
            return SupervisionReason.DEPENDENCY_BLOCKED
        return SupervisionReason.OTHER

    def _dispatch_reload_request(self, msg: dict) -> None:
        """entry point — submit a MODULE_RELOAD_REQUEST to the reload orchestrator on _restart_executor."""
        payload = msg.get("payload", {}) or {}
        module_name = payload.get("module_name")
        new_module_path = payload.get("new_module_path")
        swap_id = payload.get("swap_id") or str(uuid.uuid4())
        if not module_name or not isinstance(module_name, str):
            logger.warning(
                "[Guardian] MODULE_RELOAD_REQUEST malformed: %r", payload)
            self._write_reload_status(
                swap_id, str(module_name or ""),
                status="failed",
                reason="malformed_request",
                started_ts=time.time())
            return
        # Submit to _restart_executor — reuses the same thread pool that
        # owns restart() so we share its 4-worker capacity (more than
        # enough for realistic concurrent reload requests).
        try:
            self._restart_executor.submit(
                self._reload_module_sync,
                module_name,
                new_module_path,
                MODULE_RELOAD_DEFAULT_TIMEOUT_S,
                swap_id,
            )
        except Exception as e:  # noqa: BLE001
            logger.error(
                "[Guardian] MODULE_RELOAD_REQUEST dispatch failed for "
                "'%s': %s", module_name, e)
            self._write_reload_status(
                swap_id, module_name,
                status="failed",
                reason=f"dispatch_error:{e!r}",
                started_ts=time.time())
