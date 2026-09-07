"""titan_hcl.orchestrator.core — Orchestrator class ( role split)."""
"""Guardian — Module supervisor for Titan V4.0 microkernel."""
import asyncio
import logging
import os
import queue as _queue_mod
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
    BUS_WORKER_ADOPT_ACK,
    BUS_WORKER_ADOPT_REQUEST,
    DivineBus,
    MODULE_CRASHED,
    MODULE_CRITICAL_DOWN,
    MODULE_HEARTBEAT,
    MODULE_PROBE_REQUEST,
    MODULE_RELOAD_ACK,
    MODULE_RELOAD_REQUEST,
    MODULE_SHUTDOWN,
    SUPERVISION_CHILD_DOWN,
    SUPERVISION_CHILD_RESTARTED,
    SUPERVISION_DEPENDENCY_ACTIVATING,
    SUPERVISION_DEPENDENCY_BLOCKED,
    SUPERVISION_DEPENDENCY_BLOCKED_ESCALATED,
    SUPERVISION_DEPENDENCY_DEGRADED,
    SUPERVISION_DEPENDENCY_RECOVERED,
    SUPERVISION_ESCALATION,
    make_msg,
)
from titan_hcl import bus
from titan_hcl._phase_c_constants import (
    ADOPTION_TIMEOUT_S,
    MODULE_RELOAD_DEFAULT_TIMEOUT_S,
    MODULE_RELOAD_HAPPY_PATH_S,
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
RESTART_WINDOW_SECONDS = 60.0   # OTP-standard sliding window for restart tracking
SUSTAINED_UPTIME_RESET = 300.0  # 5 minutes of uptime before restart count resets
BOOT_GRACE_SECONDS = 180.0      # boot+settle window during which rss faults are uncounted
# only modules at/above this rss_limit are
# "heavy" enough to starve the box on boot; lighter ones are never throttled.
BOOT_THROTTLE_HEAVY_MIN_RSS_MB = 400.0
BOOT_PACING_MEM_FLOOR_MB = 1536.0  # MemAvailable below this → throttle the wave
BOOT_PACING_LOAD_FACTOR = 1.5      # load1 > cores×this → throttle the wave
BOOT_PACING_SWAP_FLOOR_MB = 3072.0 # swap_used above this → box is thrashing →
                                   # throttle even when MemAvailable reads OK
BOOT_PACING_CAP_FLOOR = 2          # never drop in-flight below this (keeps progress)
BOOT_PACING_STAGGER_MAX_S = 4.0    # hard ceiling on the adaptive stagger
REENABLE_COOLDOWN_S = 180.0    # 3min (was 600) auto-re-enable cooldown
MIN_CPU_DELTA_FOR_ALIVE = 1.0   # seconds of CPU time per heartbeat window proves liveness
MAX_STARVED_CYCLES = 5          # how many consecutive starved-but-alive cycles to tolerate



from titan_hcl.orchestrator.module_registry import (
    ModuleState,
    ModuleSpec,
    ModuleInfo,
    ReloadState,
    _append_meta_cgn_emission_log,
)
from titan_hcl.reload import OrchestratorReloadMixin
from titan_hcl.orchestrator.dep_activation import OrchestratorDepActivationMixin
from titan_hcl.core.spawn_owner import run_on_owner
from titan_hcl._phase_c_constants import (
    STOP_ALL_DRAIN_BUDGET_S,
    STOP_ALL_SAVE_WINDOW_S,
)


class Orchestrator(OrchestratorReloadMixin, OrchestratorDepActivationMixin):
    """Orchestrator: supervises module processes — starts, monitors, restarts. Owns the lifecycle surface; the
    Supervisor class (titan_hcl.supervisor.core) wraps an Orchestrator and emits MODULE_RESTART_REQUEST on fault
    detection.
    """

    def __init__(self, bus: DivineBus, config: dict | None = None,
                 subscribe_guardian: bool = True):
        self.bus = bus
        self._modules: dict[str, ModuleInfo] = {}
        self._module_recv_queues: dict[str, AnyQueue] = {}  # name → recv queue (for bus routing)
        if subscribe_guardian:
            self._guardian_queue = bus.subscribe(
                "guardian",
                types=[
                    MODULE_HEARTBEAT,
                    MODULE_SHUTDOWN,
                    BUS_WORKER_ADOPT_REQUEST,
                    BUS_PEER_DIED,
                    MODULE_RELOAD_REQUEST,
                ],
            )
        else:
            # titan_hcl: no broker-routed "guardian" queue. Keep a
            # valid empty local queue so the (guardian_hcl-only) drain API never
            # NPEs; titan_hcl never drains it (no monitor_tick in this process).
            self._guardian_queue = bus.subscribe(
                f"_orphan_guardian_unused_{id(self)}",
                types=[MODULE_SHUTDOWN],
            )
        self._stop_requested = False
        self._module_lock = threading.RLock()  # serialize start/stop/restart to prevent duplicate spawns

        import concurrent.futures
        self._restart_executor: concurrent.futures.ThreadPoolExecutor = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=4, thread_name_prefix="guardian-restart")
        )
        self._restarts_in_flight: set[str] = set()
        self._restart_lock = threading.Lock()
        self._reloads_in_flight: dict[str, ReloadState] = {}
        self._reload_lock = threading.Lock()
        self._kernel_ref = None

        self._module_ready_shm_writer = None
        self._module_ready_publisher_stop = threading.Event()
        self._module_ready_publisher_thread: Optional[threading.Thread] = None
        try:
            from titan_hcl.core.module_ready_shm import ModuleReadyShmWriter
            self._module_ready_shm_writer = ModuleReadyShmWriter()
            self._module_ready_publisher_thread = threading.Thread(
                target=self._module_ready_publish_loop,
                name="guardian-module-ready-shm",
                daemon=True,
            )
            self._module_ready_publisher_thread.start()
            logger.info(
                "[Guardian] module_ready.bin SHM publisher started (1Hz snapshot)")
        except Exception as _mr_err:
            logger.warning(
                "[Guardian] module_ready.bin SHM writer init failed: %s "
                "(proxies fall back to optimistic-True liveness path)",
                _mr_err)

        cfg = config or {}
        self._heartbeat_timeout = float(cfg.get("heartbeat_timeout_default", HEARTBEAT_TIMEOUT))
        self._heartbeat_timeout_spirit = float(cfg.get("heartbeat_timeout_spirit", 120.0))
        self._max_restarts_in_window = int(cfg.get("max_restarts_in_window", MAX_RESTARTS_IN_WINDOW))
        self._restart_window_seconds = float(cfg.get("restart_window", RESTART_WINDOW_SECONDS))
        self._sustained_uptime_reset = float(cfg.get("sustained_uptime_reset", SUSTAINED_UPTIME_RESET))
        # boot-grace window for transient rss faults.
        self._boot_grace_seconds = float(cfg.get("boot_grace_seconds", BOOT_GRACE_SECONDS))
        self._dep_block_escalate_s = float(cfg.get("dep_block_escalate_s", 600.0))
        # predictive boot back-pressure. Enabled
        # by default (fail-open + cgroup-gated: without Delegate=yes it degrades to
        # predictive-defer = behavior, so default-on is safe).
        self._boot_throttle_enabled = bool(cfg.get("boot_throttle_enabled", True))
        self._boot_throttle_cgroup = bool(cfg.get("boot_throttle_cgroup", True))
        self._rss_over_throttles = bool(cfg.get("rss_over_limit_throttles_not_restarts", True))
        self._boot_stagger_delay_s = max(
            0.0, float(cfg.get("boot_stagger_delay_s", 1.5)))
        # (OPTIONAL_POST_BOOT) uses a
        # longer default stagger (5s) so the post-boot wave does not pile
        # CPU pressure on top of an already-serving fleet.
        self._post_boot_stagger_delay_s = max(
            0.0, float(cfg.get("post_boot_stagger_delay_s", 5.0)))
        self._boot_concurrency_cap = int(cfg.get("boot_concurrency_cap", 8))
        self._probe_wait_timeout_s = max(
            0.0, float(cfg.get("probe_wait_timeout_s", 30.0)))
        self._phase_11_pipeline_enabled = bool(cfg.get(
            "phase_11_pipeline_enabled", True))
        self._titan_hcl_state_writer = None  # set lazily on first phase write
        self._roster_priority: dict = {}  # name→boot_priority; set in start_all
        self._probe_poll_interval_s: float = max(
            0.2, float(cfg.get("probe_poll_interval_s", 1.0)))
        self._probe_refire_interval_s: float = max(
            1.0, float(cfg.get("probe_refire_interval_s", 3.0)))
        self._probe_dispatched_at: dict[str, float] = {}
        self._probe_poller_stop = threading.Event()
        self._probe_poller_thread: Optional[threading.Thread] = None

    def register(self, spec: ModuleSpec) -> None:
        """Register a module specification. Does not start the module."""
        # Microkernel — validate layer before registering.
        from titan_hcl._layer_canon import validate_layer
        validate_layer(spec.layer)
        if spec.name in self._modules:
            logger.warning("[Guardian] Module '%s' already registered, updating spec", spec.name)
        self._modules[spec.name] = ModuleInfo(spec=spec)
        logger.info("[Guardian] Registered module '%s' [%s] (autostart=%s, lazy=%s, rss_limit=%dMB, hb_timeout=%.0fs)",
                     spec.name, spec.layer, spec.autostart, spec.lazy, spec.rss_limit_mb, spec.heartbeat_timeout)

    # ── Microkernel — worker supervision transfer ──────────

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        """Check liveness without sending a signal (signal 0 = existence check)."""
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # PID exists but we don't own it (different uid). For our purposes,
            # alive — we still tracked an externally-spawned worker.
            return True

    def adopt_worker(self, name: str, pid: int,
                     spec: Optional[ModuleSpec] = None) -> bool:
        """register an externally-spawned worker without spawning."""
        with self._module_lock:
            existing = self._modules.get(name)
            if spec is None and existing is None:
                logger.warning("[Guardian] adopt_worker: unknown name '%s'", name)
                return False
            if not self._pid_alive(pid):
                logger.warning("[Guardian] adopt_worker: pid %d not alive", pid)
                return False
            # If a fresh worker is already running here, reject — double-claim
            # would corrupt _modules state.
            if existing is not None and existing.state == ModuleState.RUNNING \
                    and not existing.adopted:
                logger.warning(
                    "[Guardian] adopt_worker: '%s' already running fresh "
                    "(pid=%s, state=%s) — rejecting adoption of pid=%d",
                    name, existing.pid, existing.state.value, pid,
                )
                return False
            now = time.time()
            actual_spec = spec or existing.spec
            info = ModuleInfo(spec=actual_spec)
            info.pid = pid
            info.process = None  # we don't own a multiprocessing.Process
            info.state = ModuleState.RUNNING
            info.start_time = now
            info.last_heartbeat = now
            info.ready_time = now  # adopted = ready by definition
            info.adopted = True
            info.adopt_ts = now
            self._modules[name] = info
            logger.info(
                "[Guardian] Adopted worker '%s' (pid=%d) from prior kernel "
                "[layer=%s, start_method=%s]",
                name, pid, actual_spec.layer, actual_spec.start_method,
            )
            return True

    def start(self, name: str, activate_deps: bool = True) -> bool:
        """Start a specific module process. Thread-safe via _module_lock."""
        _ks_info = self._modules.get(name)
        if _ks_info is not None and getattr(_ks_info.spec, "kernel_supervised", False):
            logger.warning(
                "[Guardian] start('%s') REFUSED — kernel-supervised peer (an orchestrator spawn would race the kernel-rs "
                "lifecycle and zombie).", name)
            return False

        if (self._kernel_ref is not None
                and hasattr(self._kernel_ref, "is_shadow_swap_active")
                and self._kernel_ref.is_shadow_swap_active()):
            logger.info(
                "[Guardian] start('%s') deferred — shadow swap in flight; "
                "waiting for completion (max 60s)", name,
            )
            try:
                self._kernel_ref.wait_for_swap_completion(timeout=60.0)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[Guardian] start('%s') swap-wait failed: %s; "
                    "proceeding anyway", name, e,
                )

        if activate_deps:
            self._activate_dependencies(name)

        with self._module_lock:
            info = self._modules.get(name)
            if not info:
                logger.error("[Guardian] Cannot start unknown module '%s'", name)
                return False

            if info.state in (ModuleState.RUNNING, ModuleState.STARTING):
                # Double-check process is actually alive
                if info.process and info.process.is_alive():
                    logger.debug("[Guardian] Module '%s' already %s (pid=%s)", name, info.state.value, info.pid)
                    return True
                else:
                    logger.warning("[Guardian] Module '%s' marked %s but process dead — cleaning up",
                                   name, info.state.value)
                    self._cleanup_module(name)

            if info.state == ModuleState.DISABLED:
                logger.warning("[Guardian] Module '%s' is disabled, not starting", name)
                return False

            # Safety: kill any orphaned process before spawning
            if info.process is not None:
                try:
                    if info.process.is_alive():
                        logger.warning("[Guardian] Pre-spawn cleanup: killing orphaned process '%s' (pid=%s)",
                                       name, info.pid)
                        info.process.kill()
                        info.process.join(timeout=3.0)
                    info.process.close()
                except Exception:
                    pass
                info.process = None
                info.pid = None

            # Clean up stale bus subscriptions before re-registering
            if info.queue:
                self.bus.unsubscribe(name, info.queue)
            if name in self._module_recv_queues:
                del self._module_recv_queues[name]

            import multiprocessing
            method = info.spec.start_method
            if method not in ("fork", "spawn"):
                logger.warning(
                    "[Guardian] Module '%s' has unknown start_method=%r — "
                    "falling back to 'fork'", name, method)
                method = "fork"
            ctx = multiprocessing.get_context(method)
            if self.bus.has_socket_broker:
                info.queue = None
                info.send_queue = None
            else:
                info.queue = ctx.Queue(maxsize=10000)
                info.send_queue = ctx.Queue(maxsize=10000)

            if info.queue is not None:
                self._module_recv_queues[name] = info.queue
                if not self.bus.has_socket_broker:
                    self.bus._subscribers.setdefault(name, []).append(info.queue)
            self.bus._modules.add(name)
            # reply_only modules skip dst="all" broadcasts — they only receive
            # targeted messages (QUERY dst=name, MODULE_SHUTDOWN, etc.)
            if info.spec.reply_only:
                self.bus._reply_only.add(name)

            # Spawn process
            try:
                proc = ctx.Process(
                    target=_module_wrapper,
                    args=(
                        info.spec.entry_fn,
                        name,
                        info.queue,
                        info.send_queue,
                        info.spec.config,
                        info.spec.start_method,
                        info.spec.broadcast_topics,
                        info.spec.reply_only,
                    ),
                    name=f"titan-{name}",
                    daemon=True,
                )
                run_on_owner(proc.start)
                info.process = proc
                info.pid = proc.pid
                info.state = ModuleState.STARTING
                info.start_time = time.time()
                info.last_heartbeat = time.time()
                logger.info("[Guardian] Started module '%s' (pid=%d)", name, proc.pid)
                # predictive boot back-pressure.
                self._maybe_boot_throttle(name, info, proc.pid)
                return True
            except Exception as e:
                logger.error("[Guardian] Failed to start module '%s': %s", name, e)
                info.state = ModuleState.CRASHED
                return False

    def _maybe_boot_throttle(self, name: str, info: "ModuleInfo", pid: int) -> None:
        """at spawn, predict whether this (heavy) module can boot without starving the box; if not, throttle it via
        cgroup memory.high (graceful paging) — or predictive-defer when cgroup delegation is unavailable — instead of
        letting it spike → OOM-flap → DISABLE. The throttle decision + mechanism is cascaded to the journal as a
        single greppable `MODULE_BOOT_THROTTLED` line. FAIL-OPEN: never breaks a boot.
        """
        if not self._boot_throttle_enabled:
            return
        rss_limit = float(getattr(info.spec, "rss_limit_mb", 0.0) or 0.0)
        if rss_limit < BOOT_THROTTLE_HEAVY_MIN_RSS_MB:
            return  # light module — cannot starve the box on its own
        try:
            from titan_hcl.orchestrator.boot_throttle import evaluate_and_throttle
            d = evaluate_and_throttle(
                pid, name, rss_limit, current_rss_mb=0.0,
                cgroup_enabled=self._boot_throttle_cgroup)
            if d.throttled:
                logger.warning(
                    "[Guardian] MODULE_BOOT_THROTTLED module=%s mechanism=%s "
                    "rss_limit=%.0fMB mem_avail=%.0fMB swap_used=%.0fMB load=%.2f "
                    "memory_high=%.0fMB — booting under back-pressure (NOT killed)",
                    name, d.mechanism, rss_limit, d.box.mem_available_mb,
                    d.box.swap_used_mb, d.box.load1, d.high_mb)
        except Exception as e:  # noqa: BLE001 — throttle must NEVER break a boot
            logger.debug("[Guardian] boot-throttle eval for '%s' failed: %s", name, e)

    def _cleanup_module(self, name: str) -> None:
        """Clean up a module's state, force-killing any surviving process and its children."""
        info = self._modules.get(name)
        if not info:
            return

        if getattr(info, 'adopted', False):
            self._kill_adopted_process(info, name)
        else:
            self._kill_owned_process(info, name)
        self._finalize_module_cleanup(info, name)

    def _kill_adopted_process(self, info: ModuleInfo, name: str) -> None:
        """gentle SIGTERM → 2s grace → SIGKILL for adopted workers."""
        if info.pid is None:
            return
        try:
            os.kill(info.pid, signal.SIGTERM)
        except ProcessLookupError:
            return  # already gone
        except OSError as e:
            logger.warning("[Guardian] adopted '%s' SIGTERM failed: %s", name, e)
            return
        # 2s graceful grace
        deadline = time.time() + 2.0
        while time.time() < deadline:
            try:
                os.kill(info.pid, 0)
            except ProcessLookupError:
                return  # exited cleanly
            time.sleep(0.1)
        # Still alive — force
        try:
            os.kill(info.pid, signal.SIGKILL)
            logger.info("[Guardian] adopted '%s' (pid=%s) SIGKILL after grace", name, info.pid)
        except ProcessLookupError:
            pass

    def _kill_owned_process(self, info: ModuleInfo, name: str) -> None:
        """"""
        if info.pid is not None:
            try:
                worker_pgid = os.getpgid(info.pid)
                my_pgid = os.getpgid(0)
                if worker_pgid != my_pgid:
                    os.killpg(worker_pgid, signal.SIGKILL)
                    logger.info("[Guardian] Killed process group for '%s' (pid=%s, pgid=%s)",
                                name, info.pid, worker_pgid)
                # If same pgid: rely on info.process.kill() below to target
                # the worker only. Orphaned grandchildren (e.g. DuckDB procs)
                # get reparented to init and exit cleanly on their own.
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if info.process is not None:
            try:
                if info.process.is_alive():
                    logger.warning("[Guardian] Cleanup: force-killing surviving process '%s' (pid=%s)", name, info.pid)
                    info.process.kill()
                    info.process.join(timeout=3.0)
                # Reap zombie even if not alive
                info.process.close()
            except Exception:
                pass

    def _finalize_module_cleanup(self, info: ModuleInfo, name: str) -> None:
        """Queue + state cleanup — runs after both adopted-kill and owned-kill paths."""
        if info.queue:
            self.bus.unsubscribe(name, info.queue)
            try:
                info.queue.cancel_join_thread()
                info.queue.close()
            except Exception:
                pass
        if info.send_queue:
            try:
                info.send_queue.cancel_join_thread()
                info.send_queue.close()
            except Exception:
                pass
        if name in self._module_recv_queues:
            del self._module_recv_queues[name]
        info.state = ModuleState.STOPPED
        info.process = None
        info.pid = None
        info.queue = None
        info.send_queue = None
        # clear adoption sentinel on cleanup (next start_module
        # via spawn would set adopted=False fresh anyway, but be explicit).
        info.adopted = False
        info.adopt_ts = 0.0

    def stop(self, name: str, reason: str = "requested",
             save_first: bool = True, save_timeout: float = 30.0) -> None:
        """Gracefully stop a module (SAVE_NOW → SAVE_DONE → SIGTERM → wait → SIGKILL)."""
        with self._module_lock:
            info = self._modules.get(name)
            if info is None:
                logger.warning(
                    "[Orchestrator] stop(%r) — no such module is registered; nothing was "
                    "stopped. This is a ROUTING defect in the caller, not a no-op.", name)
                return
            if not info.process:
                return  # registered but idle: stop-after-stop / boot. Normal, stays quiet.

            try:
                _death_ctx = any(_k in reason for _k in
                                 ("shm_pid_dead", "crash", "peer_dead", "died"))
                if _death_ctx or not info.process.is_alive():
                    try:
                        info.process.join(timeout=1.0)  # reap the zombie
                    except Exception:  # noqa: BLE001
                        pass
                    _dead = not info.process.is_alive()
                    _ec = info.process.exitcode if _dead else None
                    if _dead and _ec is not None and _ec not in (0, -signal.SIGTERM):
                        if _ec < 0:
                            _sig = -_ec
                            try:
                                _signame = signal.Signals(_sig).name
                            except ValueError:
                                _signame = f"signal {_sig}"
                            _hint = ("OOM / RSS-kill / external" if _sig == signal.SIGKILL
                                     else "native crash (C extension)"
                                     if _sig in (signal.SIGSEGV, signal.SIGABRT,
                                                 signal.SIGBUS, signal.SIGFPE)
                                     else "")
                            logger.error(
                                "[Guardian] Module '%s' DIED by signal %d (%s) "
                                "[exitcode=%d]%s — restart ctx: %s",
                                name, _sig, _signame, _ec,
                                f" -> {_hint}" if _hint else "", reason)
                        else:
                            logger.error(
                                "[Guardian] Module '%s' DIED — exited code %d "
                                "(Python sys.exit / uncaught) — restart ctx: %s",
                                name, _ec, reason)
                    elif _dead and _ec is None and _death_ctx:
                        # Zombie reaped by the subreaper before us → exit code
                        # lost. Still record the death; for a catchable signal
                        # the faulthandler traceback above carries the crash site.
                        logger.error(
                            "[Guardian] Module '%s' DIED — exit code unavailable "
                            "(reaped before orchestrator; see any faulthandler "
                            "traceback above for the crash site) — restart ctx: %s",
                            name, reason)
            except Exception:  # noqa: BLE001
                pass

            logger.info("[Guardian] Stopping module '%s' (reason: %s, save_first=%s)",
                        name, reason, save_first)

            if save_first and info.process.is_alive():
                import uuid as _uuid
                save_rid = _uuid.uuid4().hex[:8]
                try:
                    self.bus.publish(make_msg(
                        bus.SAVE_NOW, "guardian", name,
                        {"module": name, "request_id": save_rid,
                         "reason": reason}))
                except Exception as _pub_err:
                    logger.warning("[Guardian] SAVE_NOW publish failed: %s",
                                   _pub_err)
                save_deadline = time.time() + save_timeout
                save_done_seen = False
                drained_msgs: list = []  # re-enqueue non-heartbeat-class msgs
                inline_processed = 0
                while time.time() < save_deadline:
                    try:
                        m = self._guardian_queue.get(timeout=0.5)
                    except Exception:
                        continue
                    _mt = m.get("type")
                    if (_mt == bus.SAVE_DONE
                            and m.get("payload", {}).get("module") == name
                            and m.get("payload", {}).get("request_id") == save_rid):
                        _p = m.get("payload", {})
                        logger.info("[Guardian] SAVE_DONE from '%s': "
                                    "saved=%s errors=%s (%dms)",
                                    name, _p.get("saved"), _p.get("errors"),
                                    _p.get("duration_ms", 0))
                        save_done_seen = True
                        break
                    # Inline heartbeat/ready handler (Option A) — no need
                    # to round-trip through the queue + monitor_tick later.
                    if _mt == MODULE_HEARTBEAT:
                        _src = m.get("src", "")
                        _info = self._modules.get(_src)
                        if _info is not None:
                            _info.last_heartbeat = time.time()
                            self._ingest_hb_self_metrics(_info, m.get("payload", {}))
                            inline_processed += 1
                        continue  # don't stash; consumed inline
                    # Other types (rare during SAVE_NOW): stash for re-publish
                    drained_msgs.append(m)
                # Re-publish remaining drained messages so we don't lose them
                for _dm in drained_msgs:
                    try:
                        self.bus.publish(_dm)
                    except Exception:
                        pass
                if inline_processed:
                    logger.info(
                        "[Guardian] processed %d inline heartbeat/ready msg(s) "
                        "during '%s' SAVE_NOW wait (Option A — prevents "
                        "cascade-restart starvation)",
                        inline_processed, name)
                if not save_done_seen:
                    logger.info("[Guardian] No SAVE_DONE from '%s' within "
                                "%.1fs — module may not handle SAVE_NOW; "
                                "proceeding with SHUTDOWN (post-loop cleanup "
                                "still runs as fallback save)",
                                name, save_timeout)

            self.bus.publish(make_msg(MODULE_SHUTDOWN, "guardian", name, {
                "reason": reason, "target_pid": info.process.pid}))

            try:
                if info.process.is_alive():
                    info.process.terminate()
                    info.process.join(timeout=15.0)
            except Exception:
                pass

            # SIGKILL if still alive. Same pgid-guard as _cleanup_module —
            # never killpg our own process group (parent-suicide).
            try:
                if info.process.is_alive():
                    logger.warning("[Guardian] Module '%s' didn't terminate, sending SIGKILL", name)
                    try:
                        import signal
                        worker_pgid = os.getpgid(info.pid)
                        my_pgid = os.getpgid(0)
                        if worker_pgid != my_pgid:
                            os.killpg(worker_pgid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
                    info.process.kill()  # SIGKILL to worker PID only
                    info.process.join(timeout=3.0)
            except Exception:
                pass

            # Reap the process object to prevent zombies
            try:
                if info.process is not None:
                    info.process.close()
            except Exception:
                pass

            # Cleanup
            self._cleanup_module(name)

    def restart_async(self, name: str, reason: str = "requested"):
        """"""
        info = self._modules.get(name)
        if info is not None and info.reload_in_flight:
            logger.debug(
                "[Guardian] restart_async('%s', reason=%s) skipped — reload in flight", name, reason)
            return None
        if info is not None and info.state == ModuleState.STARTING:
            _booting_for = time.time() - float(info.start_time or 0.0)
            if _booting_for < self._probe_wait_timeout_s:
                logger.info(
                    "[Guardian] restart_async('%s', reason=%s) skipped — a "
                    "spawn from %.1fs ago is still booting (state=STARTING, "
                    "pid=%s); the SHM slot and the supervisor's expected pid "
                    "both still hold the OLD pid, so this is a duplicate, not "
                    "a fault. Bounded by probe_wait_timeout=%.0fs.",
                    name, reason, _booting_for, info.pid,
                    self._probe_wait_timeout_s)
                return None
        with self._restart_lock:
            if name in self._restarts_in_flight:
                logger.debug(
                    "[Guardian] restart_async('%s', reason=%s) skipped — "
                    "already in flight", name, reason)
                return None
            self._restarts_in_flight.add(name)

        def _run() -> bool:
            try:
                return self.restart(name, reason=reason)
            finally:
                with self._restart_lock:
                    self._restarts_in_flight.discard(name)

        return self._restart_executor.submit(_run)

    def restart(self, name: str, reason: str = "requested") -> bool:
        """Stop then start a module, with sliding-window restart limit. Thread-safe via _module_lock."""
        with self._module_lock:
            info = self._modules.get(name)
            if not info:
                return False

            now = time.time()

            # pre-respawn dependency check. Only
            # runs when the module declares dependencies; default-empty
            # path is byte-identical to today.
            if info.spec.dependencies:
                blocked_dep = self._check_critical_dependencies(name, info)
                if blocked_dep is not None:
                    info.blocked_dependency = blocked_dep
                    if info.blocked_since == 0.0:
                        info.blocked_since = now
                    self.bus.publish(make_msg(
                        SUPERVISION_DEPENDENCY_BLOCKED, "guardian", "kernel", {
                            "child_name": name,
                            "supervisor": "guardian_HCL",
                            "blocked_dependency": blocked_dep,
                            "since_ts": info.blocked_since,
                            "since_s": now - info.blocked_since,
                        }))
                    logger.warning(
                        "[Guardian] Module '%s' respawn blocked on critical "
                        "dependency '%s' (since %.0fs ago)",
                        name, blocked_dep, now - info.blocked_since)
                    block_age = now - info.blocked_since
                    if (block_age >= self._dep_block_escalate_s
                            and info.dep_block_escalated_at == 0.0):
                        info.dep_block_escalated_at = now
                        self.bus.publish(make_msg(
                            SUPERVISION_DEPENDENCY_BLOCKED_ESCALATED,
                            "guardian", "kernel", {
                                "child_name": name,
                                "supervisor": "guardian_HCL",
                                "blocked_dependency": blocked_dep,
                                "since_ts": info.blocked_since,
                                "block_age_s": block_age,
                            }))
                        logger.critical(
                            "[Guardian] Module '%s' respawn BLOCKED %.0fs (>%.0fs) "
                            "on critical dependency '%s' — escalating to Maker. The "
                            "dependency is unavailable/wedged; '%s' cannot respawn "
                            "until it recovers.",
                            name, block_age, self._dep_block_escalate_s,
                            blocked_dep, name)
                        try:
                            from titan_hcl.core.state_registry import (
                                resolve_titan_id)
                            from titan_hcl.utils.maker_alert import (
                                send_maker_alert)
                            tid = resolve_titan_id()
                            send_maker_alert(
                                f"⛔ *Titan {tid} supervision*\n"
                                f"Module `{name}` respawn BLOCKED "
                                f"{block_age / 3600:.1f}h on critical dependency "
                                f"`{blocked_dep}` (unavailable/wedged).\n"
                                f"`{name}` cannot restart until `{blocked_dep}` "
                                f"recovers.",
                                alert_key=f"depblock.{tid}.{name}.{blocked_dep}")
                        except Exception as e:  # noqa: BLE001 — alert never crashes restart
                            logger.debug(
                                "[Guardian] dep-block Maker alert failed: %s", e)
                    return False
                # All critical deps OK — clear blocked state if previously set.
                if info.blocked_dependency is not None:
                    self.bus.publish(make_msg(
                        SUPERVISION_DEPENDENCY_RECOVERED, "guardian", "kernel", {
                            "child_name": name,
                            "supervisor": "guardian_HCL",
                            "dependency_name": info.blocked_dependency,
                            "total_blocked_s": now - info.blocked_since,
                        }))
                    info.blocked_dependency = None
                    info.blocked_since = 0.0
                    info.dep_block_escalated_at = 0.0  # arm next episode (claim B)

            _in_boot_grace = (
                info.start_time > 0.0
                and (now - info.start_time) < self._boot_grace_seconds)
            if _in_boot_grace and reason.startswith("rss"):
                logger.info(
                    "[Guardian] Module '%s' resource fault '%s' during boot-grace "
                    "(%.0fs/%.0fs uptime) — not counted toward escalation, letting "
                    "it finish booting", name, reason,
                    now - info.start_time, self._boot_grace_seconds)
                return False

            if (info.last_restart > 0.0
                    and (now - info.last_restart) > self._sustained_uptime_reset
                    and info.restart_timestamps):
                logger.info(
                    "[Guardian] Module '%s' stable for %.0fs (>%.0fs) — resetting "
                    "restart history (%d cleared)", name, now - info.last_restart,
                    self._sustained_uptime_reset, len(info.restart_timestamps))
                info.restart_timestamps.clear()

            # Sliding window: count restarts in the last _restart_window_seconds
            # Prune old timestamps
            while info.restart_timestamps and (now - info.restart_timestamps[0]) > self._restart_window_seconds:
                info.restart_timestamps.popleft()

            if len(info.restart_timestamps) >= self._max_restarts_in_window:
                self._handle_escalation(name, info, reason, now)
                return False

            sup_reason = self._reason_string_to_canonical(reason)
            info.reason_buffer.append(ReasonRecord.make(
                sup_reason, detail=f"reason={reason}", exit_code=None))
            self.bus.publish(make_msg(
                SUPERVISION_CHILD_DOWN, "guardian", "kernel", {
                    "child_name": name,
                    "supervisor": "guardian_HCL",
                    "reason": sup_reason.value,
                    "reason_detail": reason,
                    "restart_count": len(info.restart_timestamps),
                    "ts": now,
                }))

            # Exponential backoff based on recent restart count
            recent_count = len(info.restart_timestamps)
            backoff = RESTART_BACKOFF_BASE ** min(recent_count, 5)  # cap at 32s
            since_last = now - info.last_restart if info.last_restart > 0 else float('inf')
            if since_last < backoff:
                logger.debug("[Guardian] Module '%s' restart backoff (%.1fs remaining)",
                             name, backoff - since_last)
                return False

            info.reload_in_flight = True
            try:
                self.stop(name, reason=f"restart:{reason}")
                info.restart_timestamps.append(now)
                info.restart_count += 1
                info.last_restart = now
                ok = self.start(name)
            finally:
                info.reload_in_flight = False
            if ok:
                # emit SUPERVISION_CHILD_RESTARTED on success.
                self.bus.publish(make_msg(
                    SUPERVISION_CHILD_RESTARTED, "guardian", "kernel", {
                        "child_name": name,
                        "supervisor": "guardian_HCL",
                        "restart_count": info.restart_count,
                        "reason": sup_reason.value,
                        "ts": time.time(),
                    }))
            return ok

    def restart_module(self, name: str, reason: str = "requested",
                       start_method: str | None = None) -> dict:
        """Public, kernel_rpc-exposable wrapper around `restart()`."""
        info = self._modules.get(name)
        if info is None:
            return {"ok": False, "module": name, "restart_initiated": False,
                    "process_alive": False, "start_method_used": None,
                    "error": f"unknown module: {name}"}

        original_method = None
        if start_method is not None and start_method != info.spec.start_method:
            if start_method not in ("fork", "spawn"):
                return {"ok": False, "module": name, "restart_initiated": False,
                        "process_alive": False, "start_method_used": None,
                        "error": f"invalid start_method: {start_method!r} "
                                 f"(must be 'fork' or 'spawn')"}
            original_method = info.spec.start_method
            info.spec.start_method = start_method
            logger.info(
                "[Guardian] restart_module %s: start_method override "
                "%r → %r (one-shot)", name, original_method, start_method)

        try:
            ok = self.restart(name, reason=reason)
        finally:
            if original_method is not None:
                info.spec.start_method = original_method

        # Re-fetch info; restart may have mutated process refs
        info = self._modules.get(name)
        is_alive = bool(info and info.process and info.process.is_alive())
        return {
            "ok": bool(ok),
            "module": name,
            "restart_initiated": bool(ok),
            "process_alive": is_alive,
            "start_method_used": start_method or (info.spec.start_method if info else None),
            "error": None,
        }

    def _write_disabled_to_slot(self, name: str) -> None:
        """Publish the terminal `disabled` state to a module's SHM slot after the orchestrator disables it."""
        try:
            from titan_hcl.core.module_state import write_terminal_module_state
            from titan_hcl.core.state_registry import resolve_titan_id
            write_terminal_module_state(
                name, "disabled", titan_id=resolve_titan_id())
        except Exception as e:  # noqa: BLE001 — best-effort terminal write
            logger.debug(
                "[Orchestrator] disabled-slot write for '%s' failed: %s",
                name, e)

    def _emit_module_critical_down(
        self, name: str, *, error_code: str, severity: str,
        count: int, reason: str,
    ) -> None:
        """Publish the MODULE_CRITICAL_DOWN CRITICAL line + render the greppable kernel-journal tag. Emitted whenever a
        module is DISABLED and will NOT auto-recover on its own (escalation HALT/TERMINATE, or the taxonomy FATAL-
        ModuleError gate). One known tag to grep — the operator sees what died + why without scanning 1000 lines.
        """
        logger.critical(
            "[ERR] MODULE_CRITICAL_DOWN{module=%s,error_code=%s,severity=%s,"
            "count=%d,reason=%s}",
            name, error_code, severity, count, reason)
        try:
            # dst="all": this is an observer/operator signal (observatory renders
            # it, operators grep it) — broadcast like MODULE_ERROR, not targeted.
            self.bus.publish(make_msg(MODULE_CRITICAL_DOWN, "guardian", "all", {
                "module": name, "error_code": error_code, "severity": severity,
                "count": count, "reason": reason, "ts": time.time(),
            }))
        except Exception as e:  # noqa: BLE001 — never let the CRITICAL emit crash the gate
            logger.debug("[Orchestrator] MODULE_CRITICAL_DOWN emit for '%s' failed: %s", name, e)

    def disable(
        self, name: str, reason: str, *,
        error_code: str = "UNKNOWN", severity: str = "FATAL", count: int = 0,
    ) -> bool:
        """Disable a module from outside the restart-window escalation path — the taxonomy DISABLE gate (repeated FATAL /
        unrecoverable ModuleError). Mirrors the escalation HALT branch's terminal steps (stop → DISABLED → terminal-
        slot write → MODULE_CRASHED) and additionally emits MODULE_CRITICAL_DOWN. The auto-re-enable cooldown applies
        via `disabled_at`, so this is recoverable, not permanent. RLock-guarded (re-entrant — safe if a caller already
        holds it).
        """
        with self._module_lock:
            info = self._modules.get(name)
            if not info:
                logger.error("[Guardian] Cannot disable unknown module '%s'", name)
                return False
            if info.state == ModuleState.DISABLED:
                return True  # already disabled — idempotent
            now = time.time()
            logger.critical(
                "[Guardian] Taxonomy DISABLE for '%s' [%s] — reason=%s "
                "error_code=%s severity=%s count=%d (auto-re-enable in %.0fs)",
                name, info.spec.layer, reason, error_code, severity, count,
                REENABLE_COOLDOWN_S)
            self.stop(name, reason=f"taxonomy_disable:{reason}")
            info.state = ModuleState.DISABLED
            info.disabled_at = now
            self._write_disabled_to_slot(name)
            self.bus.publish(make_msg(MODULE_CRASHED, "guardian", "core", {
                "module": name, "reason": f"taxonomy_disable:{reason}",
                "error_code": error_code, "severity": severity,
            }))
        # CRITICAL_DOWN outside the lock (bus publish must never hold the lifecycle lock).
        self._emit_module_critical_down(
            name, error_code=error_code, severity=severity, count=count, reason=reason)
        return True

    def _handle_escalation(
        self, name: str, info: "ModuleInfo", reason: str, now: float,
    ) -> None:
        """escalation handshake. In-process short-circuit via kernel_default_decision (same as Rust kernel's kernel-self
        path).
        """
        import uuid
        escalation_id = str(uuid.uuid4())
        info.last_escalation_id = escalation_id
        # Compute most_common_reason from per-child rolling buffer.
        common_reason = most_common_reason(info.reason_buffer)
        last_detail = (
            info.reason_buffer[-1].detail
            if info.reason_buffer else f"reason={reason}"
        )
        reasons_observed = [r.reason.value for r in info.reason_buffer]

        # Audit emit — kernel writes this to supervision.jsonl when it
        # subscribes to SUPERVISION_ESCALATION (today: live observability).
        self.bus.publish(make_msg(
            SUPERVISION_ESCALATION, "guardian", "kernel", {
                "escalation_id": escalation_id,
                "child_name": name,
                "supervisor_name": "guardian_HCL",
                "restart_count": len(info.restart_timestamps),
                "window_s": self._restart_window_seconds,
                "reasons_observed": reasons_observed,
                "most_common_reason": common_reason.value,
                "last_reason_detail": last_detail,
                "ts": now,
            }))

        # Apply default policy in-process (Maker-confirmed simplification —
        # bus round-trip would time out anyway since Rust kernel doesn't
        # implement an escalation-response server yet).
        decision = kernel_default_decision(common_reason)
        logger.error(
            "[Guardian] Module '%s' [%s] hit max_restarts (%d in %.0fs) — "
            "escalation %s most_common_reason=%s decision=%s",
            name, info.spec.layer, len(info.restart_timestamps),
            self._restart_window_seconds, escalation_id,
            common_reason.value, decision.value,
        )

        if decision == EscalationDecision.CONTINUE:
            # Reset counter so module gets fresh restart budget. Keep state
            # RUNNING/CRASHED depending on current; Guardian's monitor_tick
            # will respawn naturally.
            info.restart_timestamps.clear()
            info.reason_buffer.clear()
            logger.warning(
                "[Guardian] Continue policy — resetting restart counter "
                "for '%s'; will retry on next monitor_tick", name)
        elif decision == EscalationDecision.TERMINATE:
            logger.critical(
                "[Guardian] Terminate escalation for '%s' [%s] disabling module locally; orchestrator does NOT self-exit. "
                "escalation_id=%s", name, info.spec.layer, escalation_id)
            self.stop(name, reason="escalation_terminate")
            info.state = ModuleState.DISABLED
            info.disabled_at = now
            self._write_disabled_to_slot(name)
            self.bus.publish(make_msg(MODULE_CRASHED, "guardian", "core", {
                "module": name, "reason": "escalation_terminate",
                "restarts": len(info.restart_timestamps),
                "window_seconds": self._restart_window_seconds,
                "escalation_id": escalation_id,
            }))
            self._emit_module_critical_down(
                name, error_code=common_reason.value, severity="FATAL",
                count=len(info.restart_timestamps), reason="escalation_terminate")
        else:  # HALT
            self.stop(name, reason="escalation_halt")
            info.state = ModuleState.DISABLED
            info.disabled_at = now
            self._write_disabled_to_slot(name)
            self.bus.publish(make_msg(MODULE_CRASHED, "guardian", "core", {
                "module": name, "reason": "escalation_halt",
                "restarts": len(info.restart_timestamps),
                "window_seconds": self._restart_window_seconds,
                "escalation_id": escalation_id,
            }))
            self._emit_module_critical_down(
                name, error_code=common_reason.value, severity="FATAL",
                count=len(info.restart_timestamps), reason="escalation_halt")
            logger.warning(
                "[Guardian] Halt policy — '%s' disabled; Maker must "
                "intervene (auto-re-enable in %.0fs)",
                name, REENABLE_COOLDOWN_S)

    def enable(self, name: str) -> bool:
        """Re-enable a DISABLED module: reset counters + initiate a NON-BLOCKING start."""
        with self._module_lock:
            info = self._modules.get(name)
            if not info:
                logger.error("[Guardian] Cannot enable unknown module '%s'", name)
                return False
            if info.state != ModuleState.DISABLED:
                logger.info("[Guardian] Module '%s' is not disabled (state=%s)", name, info.state)
                return True  # already enabled
            logger.info(
                "[Guardian] Re-enabling module '%s' — resetting counters, "
                "initiating non-blocking start", name)
            info.state = ModuleState.STOPPED
            info.restart_count = 0
            info.restart_timestamps.clear()
            info.disabled_at = 0.0  # no longer disabled — clears the reenable-eta
        # Outside the lock: initiate start in the background so neither the enable
        # RPC nor the monitor loop blocks on dep-activation.
        try:
            self._restart_executor.submit(self.start, name)
        except Exception as e:  # noqa: BLE001 — executor shut down during teardown
            logger.warning("[Guardian] enable('%s') start-submit failed: %s", name, e)
            return False
        return True

    def _compute_boot_order(self, names: list[str]) -> list[str]:
        """order autostart modules: dependency-correct topological sort, then layer-ascending (L1→L2→L3) + alphabetic
        within each topo level. Returns a flat list — Guardian.start_all walks it with `boot_stagger_delay_s` between
        calls.
        """
        name_set = set(names)
        incoming: dict[str, set[str]] = {n: set() for n in names}
        for n in names:
            spec = self._modules[n].spec
            for dep in spec.dependencies:
                if dep.kind == DependencyKind.MODULE and dep.name in name_set:
                    incoming[n].add(dep.name)

        ordered: list[str] = []
        remaining = set(names)
        while remaining:
            ready = [n for n in remaining if not (incoming[n] & remaining)]
            if not ready:
                logger.warning(
                    "[Guardian] boot dep cycle detected among %s — "
                    "flat-ordering remaining modules", sorted(remaining))
                ready = sorted(remaining)
            ready.sort(key=lambda n: (self._modules[n].spec.layer, n))
            ordered.extend(ready)
            for n in ready:
                remaining.discard(n)
        return ordered

    # ── — BootPriority partition helper ──────────────

    def _partition_autostart_by_boot_priority(
        self,
        names: list[str],
    ) -> tuple[list[str], list[str], list[str]]:
        """split autostart names into (mandatory, post_boot, lazy) buckets per ModuleSpec.boot_priority."""
        mandatory: list[str] = []
        post_boot: list[str] = []
        lazy: list[str] = []
        for n in names:
            spec = self._modules[n].spec
            bp = (spec.boot_priority or "mandatory").lower()
            if bp == "mandatory":
                mandatory.append(n)
            elif bp == "post_boot":
                post_boot.append(n)
            elif bp == "lazy":
                lazy.append(n)
                logger.warning(
                    "[Orchestrator] Module '%s' has autostart=True + boot_priority=lazy — requires LAZY modules to be "
                    "pre-activated via instead. Skipping autostart.", n)
            else:
                logger.warning(
                    "[Orchestrator] Module '%s' has unknown boot_priority=%r — defaulting to MANDATORY",
                    n, spec.boot_priority)
                mandatory.append(n)
        return mandatory, post_boot, lazy

    # ── / 11D — continuous probe poller (sole prober) ──

    def _maybe_dispatch_probe(self, name: str, sstate: str, now: float) -> None:
        """Dispatch MODULE_PROBE_REQUEST to `name` iff its slot is at `booted` and the per-module re-fire window has
        elapsed.
        """
        if sstate != "booted":
            # Not awaiting a probe (starting / probing / running / terminal):
            # clear the marker so a future re-boot of this slot re-probes
            # without waiting out a stale window.
            self._probe_dispatched_at.pop(name, None)
            return
        last = self._probe_dispatched_at.get(name, 0.0)
        if now - last < self._probe_refire_interval_s:
            return
        self._probe_dispatched_at[name] = now
        try:
            self.bus.publish(make_msg(
                MODULE_PROBE_REQUEST, "titan_hcl", name,
                {"name": name, "probe_id": uuid.uuid4().hex}))
        except Exception:  # noqa: BLE001 — probe publish must never crash poll
            pass

    def _ensure_probe_poller_started(self) -> None:
        """Start the continuous 1Hz probe poller thread once (idempotent)."""
        if (self._probe_poller_thread is not None
                and self._probe_poller_thread.is_alive()):
            return
        self._probe_poller_stop.clear()
        t = threading.Thread(
            target=self._probe_poll_loop,
            name="orchestrator-probe-poller",
            daemon=True,
        )
        self._probe_poller_thread = t
        t.start()
        logger.info(
            "[Orchestrator] probe poller started — 1Hz SHM scan, probes any module observed at state=booted")

    def _probe_poll_loop(self) -> None:
        """1Hz loop: 'titan_hcl detects BOOTED via 1Hz SHM poll → emits MODULE_PROBE_REQUEST', applied continuously (boot
        + steady-state). Also refreshes titan_hcl_state.bin live fleet counters (Fix 4). Errors are swallowed +
        throttled — the poller must NEVER die (a dead poller = modules stuck booted again).
        """
        bank = self._ensure_module_state_reader_bank()
        if bank is None:
            logger.info(
                "[Orchestrator] probe poller idle — no SHM reader bank "
                "(test fixture / no /dev/shm); modules self-attest via boot wait")
            return
        last_err_log = 0.0
        while not self._probe_poller_stop.wait(self._probe_poll_interval_s):
            try:
                self._probe_poll_tick(bank)
            except Exception as exc:  # noqa: BLE001
                now = time.time()
                if now - last_err_log > 60.0:
                    logger.warning(
                        "[Orchestrator] probe poll tick failed: %s", exc)
                    last_err_log = now

    def _probe_poll_tick(self, bank) -> None:
        """One poll pass: probe every `booted` slot + recompute live fleet counters from SHM truth (kills the boot-tally
        vs SHM divergence).
        """
        now = time.time()
        mandatory_running = 0
        post_boot_running = 0
        roster_priority = getattr(self, "_roster_priority", {})
        live_pids: dict[str, int] = {}  # name→live pid from slot
        for name, info in list(self._modules.items()):
            # Intentionally-down modules own no live slot to probe.
            if info.state == ModuleState.DISABLED:
                continue
            try:
                entry = bank.read(name)
            except Exception:  # noqa: BLE001 — a bad read must not stop the scan
                entry = None
            sstate = (entry.state if entry is not None else "") or ""
            slot_pid = int(getattr(entry, "pid", 0) or 0) if entry is not None else 0
            if slot_pid:
                live_pids[name] = slot_pid
            if (sstate == "running"
                    and info.state in (ModuleState.STARTING,
                                        ModuleState.BOOTED,
                                        ModuleState.PROBING)
                    and slot_pid > 0
                    and self._pid_alive(slot_pid)):
                prev = info.state
                info.state = ModuleState.RUNNING
                if info.ready_time == 0.0:
                    info.ready_time = now
                logger.info(
                    "[Orchestrator] readiness reconciled — '%s' %s→RUNNING from live SHM slot (pid=%d); registry was stale "
                    "(boot/dep probe-wait timed out). Closes the is_running() false-negative that can block a dependent's respawn.",
                    name, prev.value, slot_pid)
            # Fix 1 — probe any booted slot (boot, post-restart, lazy-activate).
            self._maybe_dispatch_probe(name, sstate, now)
            if sstate == "running":
                bp = roster_priority.get(name)
                if bp == "mandatory":
                    mandatory_running += 1
                elif bp == "post_boot":
                    post_boot_running += 1
        writer = getattr(self, "_titan_hcl_state_writer", None)
        if writer is not None:
            try:
                roster3 = tuple(
                    (n, p, live_pids.get(n, 0))
                    for n, p in roster_priority.items())
                writer.update(
                    mandatory_ready=mandatory_running,
                    post_boot_ready=post_boot_running,
                    roster=roster3 if roster3 else None)
            except Exception:  # noqa: BLE001
                pass

    # ── / 11F — wave-based boot ──────────────────────

    def _wait_for_wave_running(
        self, names: list[str], timeout_s: float,
    ) -> int:
        """Wait until every module in `names` shows state=running in SHM (or timeout). The continuous poller drives
        booted→running concurrently; this just observes + mirrors SHM truth into in-process ModuleInfo. Also nudges a
        probe per pass (shared throttle → no double-probe) so wave readiness never depends on poll-loop timing.
        Returns the count that reached RUNNING.
        """
        bank = self._ensure_module_state_reader_bank()
        if bank is None:
            return len(names)  # no SHM (tests) — assume ready so boot proceeds
        deadline = time.time() + timeout_s
        pending = set(names)
        ready: set[str] = set()
        while pending and time.time() < deadline:
            now = time.time()
            for name in list(pending):
                info = self._modules.get(name)
                if info is None:
                    pending.discard(name)
                    continue
                try:
                    entry = bank.read(name)
                except Exception:  # noqa: BLE001
                    entry = None
                sstate = (entry.state if entry is not None else "") or ""
                self._maybe_dispatch_probe(name, sstate, now)
                if sstate == "running":
                    info.state = ModuleState.RUNNING
                    if info.ready_time == 0.0:
                        info.ready_time = now
                    ready.add(name)
                    pending.discard(name)
                elif sstate in ("disabled", "crashed"):
                    # Terminal for boot purposes — stop waiting (supervisor owns
                    # recovery). `unhealthy` is NOT terminal: the poller keeps
                    # re-probing; a transient probe failure may still recover.
                    pending.discard(name)
            if pending:
                time.sleep(0.1)
        return len(ready)

    def _adaptive_boot_pacing(
        self, base_cap: int, base_stagger: float,
        _state: Optional[list] = None,
    ) -> "tuple[int, float]":
        """Mem/CPU-aware boot-wave pacing."""
        try:
            from titan_hcl.orchestrator.boot_throttle import read_box_pressure
            box = read_box_pressure()
            cores = os.cpu_count() or 4
            mem_tight = 0.0 < box.mem_available_mb < BOOT_PACING_MEM_FLOOR_MB
            load_high = box.load1 > cores * BOOT_PACING_LOAD_FACTOR
            swap_pressure = box.swap_used_mb > BOOT_PACING_SWAP_FLOOR_MB
            if mem_tight or load_high or swap_pressure:
                # SEVERE = ≥2 independent distress signals → tightest (floor) cap.
                severe = sum((mem_tight, load_high, swap_pressure)) >= 2
                cap = (BOOT_PACING_CAP_FLOOR if severe
                       else max(BOOT_PACING_CAP_FLOOR, base_cap // 2))
                eff_stagger = min(base_stagger * (2.5 if severe else 1.7),
                                  BOOT_PACING_STAGGER_MAX_S)
                if _state is not None and not _state[0]:
                    _state[0] = True
                    logger.info(
                        "[Guardian] boot-wave pacing ENGAGED — cap %d→%d, stagger %.1f→%.1fs (MemAvailable=%.0fMB swap=%.0fMB "
                        "load1=%.2f cores=%d) — smooth boot under box pressure",
                        base_cap, cap, base_stagger, eff_stagger,
                        box.mem_available_mb, box.swap_used_mb, box.load1, cores)
                return cap, eff_stagger
            if _state is not None and _state[0]:
                _state[0] = False
                logger.info("[Guardian] boot-wave pacing RELEASED — box headroom "
                            "recovered, resuming full-speed boot")
        except Exception:  # noqa: BLE001 — fail-open: pacing never breaks a boot
            pass
        return base_cap, base_stagger

    def _spawn_capped(
        self, order: list[str], stagger: float, ready_timeout: float,
    ) -> int:
        """"""
        bank = self._ensure_module_state_reader_bank()
        base_cap = self._boot_concurrency_cap

        def _running(n: str) -> bool:
            if bank is None:
                return True
            try:
                e = bank.read(n)
                return bool(e) and e.state == "running"
            except Exception:  # noqa: BLE001
                return False

        spawned: list[str] = []
        _pacing_state = [False]   # transition-logging latch for the pacer
        for name in order:
            cap, eff_stagger = self._adaptive_boot_pacing(
                base_cap, stagger, _pacing_state)
            # Gate: bound in-flight (spawned, not yet running) to `cap`. Bounded
            # by ready_timeout so a stuck module can't stall the whole boot.
            if cap > 0 and bank is not None:
                gate_deadline = time.time() + ready_timeout
                while (time.time() < gate_deadline
                       and sum(1 for n in spawned if not _running(n)) >= cap):
                    time.sleep(0.3)
            if spawned and eff_stagger > 0:
                time.sleep(eff_stagger)
            self.start(name, activate_deps=False)  # poller drives readiness
            spawned.append(name)
        return self._wait_for_wave_running(order, ready_timeout)

    def _wait_for_module_running(
        self,
        name: str,
        timeout_s: Optional[float] = None,
    ) -> bool:
        """drive the module through the probe contract and block until its SHM slot reports `state=running`."""
        deadline = time.time() + (timeout_s if timeout_s is not None
                                  else self._probe_wait_timeout_s)
        reader_bank = self._ensure_module_state_reader_bank()
        if reader_bank is None:
            # No SHM (test fixtures without /dev/shm): cannot verify via the
            # canonical path. Treat as ready so boot proceeds; real fleets
            # always have SHM provisioned.
            return True
        while time.time() < deadline:
            info = self._modules.get(name)
            if info is None:
                return False
            try:
                entry = reader_bank.read(name)
            except Exception:  # noqa: BLE001
                entry = None
            sstate = entry.state if entry is not None else None
            if sstate == "running":
                # Mirror SHM truth into the in-process info dict (no bus event).
                info.state = ModuleState.RUNNING
                if info.ready_time == 0.0:
                    info.ready_time = time.time()
                return True
            self._maybe_dispatch_probe(name, sstate or "", time.time())
            time.sleep(0.1)
        return False

    def _wait_for_reload_running(
        self,
        name: str,
        new_pid: int,
        timeout_s: float,
    ) -> bool:
        """block until the NEW reload worker (identified by `new_pid`) reaches `state=running` in its
        `module_<name>_state.bin` SHM slot.
        """
        deadline = time.time() + timeout_s
        reader_bank = self._ensure_module_state_reader_bank()
        if reader_bank is None:
            # No SHM (test fixtures without /dev/shm) — cannot pid-validate;
            # treat as ready so the swap proceeds (real fleets always have SHM).
            return True
        while time.time() < deadline:
            try:
                entry = reader_bank.read(name)
            except Exception:  # noqa: BLE001
                entry = None
            if (entry is not None and entry.state == "running"
                    and entry.pid == new_pid):
                return True
            self._maybe_dispatch_probe(
                name, entry.state if entry is not None else "", time.time())
            time.sleep(0.1)
        return False

    def _ensure_module_state_reader_bank(self):
        """Lazy-construct the per-Titan ModuleStateReaderBank."""
        existing = getattr(self, "_module_state_reader_bank", None)
        if existing is not None:
            return existing
        try:
            from titan_hcl.core.module_state import ModuleStateReaderBank
            from titan_hcl.core.state_registry import resolve_titan_id
            titan_id = resolve_titan_id()
            bank = ModuleStateReaderBank(titan_id=titan_id)
        except Exception as e:  # noqa: BLE001
            logger.info(
                "[Orchestrator] module_state.bin reader bank unavailable "
                "(%s) — Phase 11 probe-wait falls back to in-process info",
                e)
            self._module_state_reader_bank = None
            return None
        self._module_state_reader_bank = bank
        return bank

    def _ensure_titan_hcl_state_writer(self):
        """Lazy-construct the orchestrator's own SHM state writer."""
        existing = getattr(self, "_titan_hcl_state_writer", None)
        if existing is not None:
            return existing
        # single-writer enforcement.
        if os.environ.get("TITAN_HCL_STATE_WRITER_CANONICAL", "") != "1":
            logger.info(
                "[Orchestrator] titan_hcl_state.bin writer suppressed: TITAN_HCL_STATE_WRITER_CANONICAL!=1 in this process "
                "(only the canonical orchestrator publishes fleet_ready)")
            self._titan_hcl_state_writer = None
            return None
        try:
            from titan_hcl.core.titan_hcl_state import TitanHclStateWriter
            from titan_hcl.core.state_registry import resolve_titan_id
            titan_id = resolve_titan_id()
            writer = TitanHclStateWriter(titan_id=titan_id)
        except Exception as e:  # noqa: BLE001
            logger.info(
                "[Orchestrator] titan_hcl_state.bin writer unavailable "
                "(%s) — Phase 11 fleet_ready publication disabled "
                "(in-process boot continues)", e)
            self._titan_hcl_state_writer = None
            return None
        self._titan_hcl_state_writer = writer
        return writer

    def _ensure_reload_status_writer(self):
        """Lazy-construct the orchestrator's reload-status SHM writer."""
        existing = getattr(self, "_reload_status_writer", None)
        if existing is not None:
            return existing
        try:
            from titan_hcl.core.reload_status import ReloadStatusWriter
            from titan_hcl.core.state_registry import resolve_titan_id
            writer = ReloadStatusWriter(titan_id=resolve_titan_id())
        except Exception as e:  # noqa: BLE001
            logger.info(
                "[Orchestrator] reload_status.bin writer unavailable (%s) — "
                "reload status SHM mirror disabled (reload still completes)", e)
            self._reload_status_writer = None
            return None
        self._reload_status_writer = writer
        return writer

    def start_all(self) -> None:
        """orchestrator boot pipeline."""
        adoption_pending = (
            os.environ.get("TITAN_B2_1_ADOPTION_PENDING", "") == "1"
        )
        skipped_b2_1: list[str] = []
        autostart_names: list[str] = []
        for name, info in self._modules.items():
            if not info.spec.autostart:
                continue
            if adoption_pending and info.spec.start_method == "spawn":
                skipped_b2_1.append(name)
                continue
            autostart_names.append(name)
        if skipped_b2_1:
            logger.info(
                "[Orchestrator] B.2.1 adoption-pending: skipped autostart "
                "for spawn-mode workers (%d): %s — awaiting "
                "BUS_WORKER_ADOPT_REQUEST",
                len(skipped_b2_1), sorted(skipped_b2_1))

        if not self._phase_11_pipeline_enabled:
            order = self._compute_boot_order(autostart_names)
            start_all_t0 = time.time()
            logger.info(
                "[Orchestrator] start_all (legacy flat walk): %d modules; "
                "stagger %.1fs", len(order), self._boot_stagger_delay_s)
            for idx, name in enumerate(order, start=1):
                if idx > 1 and self._boot_stagger_delay_s > 0:
                    time.sleep(self._boot_stagger_delay_s)
                self.start(name)
            logger.info(
                "[Orchestrator] start_all (legacy) complete in %.1fs",
                time.time() - start_all_t0)
            return

        # partition autostart by boot_priority.
        mandatory, post_boot, _lazy_skipped = (
            self._partition_autostart_by_boot_priority(autostart_names))
        # Lazy bucket (autostart=True + boot_priority=lazy) was already
        # logged in the partition helper; nothing else to do here. LAZY
        # modules with autostart=False fall through on first use.
        lazy_total = sum(
            1 for n, info in self._modules.items()
            if (info.spec.boot_priority or "").lower() == "lazy")

        roster = tuple(
            (name, (info.spec.boot_priority or "mandatory").lower())
            for name, info in self._modules.items()
            if (info.spec.autostart
                or (info.spec.boot_priority or "").lower() == "lazy")
            and getattr(info.spec, "reports_lifecycle_slot", True))

        _roster_mandatory_total = sum(1 for _, p in roster if p == "mandatory")
        _roster_post_boot_total = sum(1 for _, p in roster if p == "post_boot")
        self._roster_priority = dict(roster)

        writer = self._ensure_titan_hcl_state_writer()
        if writer is not None:
            writer.update(
                boot_phase="booting_a",
                mandatory_total=_roster_mandatory_total,
                post_boot_total=_roster_post_boot_total,
                lazy_total=lazy_total,
                roster=roster)

        # Continuous probe poller live BEFORE the first spawn so it drives
        # every wave's booted→running concurrently (11D).
        self._ensure_probe_poller_started()

        phase_a_t0 = time.time()
        order = self._compute_boot_order(mandatory)
        logger.info(
            "[Orchestrator] Phase A (MANDATORY) start: %d modules CONCURRENT "
            "(dep+layer order); stagger %.1fs; cap %d in-flight; readiness wait "
            "≤%.0fs", len(order), self._boot_stagger_delay_s,
            self._boot_concurrency_cap, self._probe_wait_timeout_s)
        ready_count = self._spawn_capped(
            order, self._boot_stagger_delay_s, self._probe_wait_timeout_s)
        phase_a_dt = time.time() - phase_a_t0
        if ready_count < len(order):
            logger.warning(
                "[Orchestrator] Phase A: %d/%d MANDATORY RUNNING in %.1fs "
                "(readiness wait ≤%.0fs) — publishing fleet_ready; poller keeps "
                "probing stragglers", ready_count, len(order), phase_a_dt,
                self._probe_wait_timeout_s)
        else:
            logger.info(
                "[Orchestrator] Phase A complete in %.1fs — %d/%d MANDATORY "
                "RUNNING; publishing fleet_ready",
                phase_a_dt, ready_count, len(order))
        if writer is not None:
            writer.update(
                fleet_ready=True,
                boot_phase="phase_a_done",
                mandatory_ready=ready_count)

        # OPTIONAL_POST_BOOT in background daemon thread.
        if post_boot:
            t = threading.Thread(
                target=self._run_phase_b,
                args=(post_boot,),
                name="orchestrator-phase-b",
                daemon=True,
            )
            t.start()
            logger.info(
                "[Orchestrator] Phase B (OPTIONAL_POST_BOOT) scheduled in "
                "background: %d modules; stagger %.1fs; thread=%s",
                len(post_boot), self._post_boot_stagger_delay_s, t.name)
        else:
            if writer is not None:
                writer.update(
                    fleet_optional_ready=True,
                    boot_phase="quiescent")
            logger.info(
                "[Orchestrator] Phase B skipped — no OPTIONAL_POST_BOOT "
                "modules registered; quiescent")

    def _run_phase_b(self, names: list[str]) -> None:
        """(OPTIONAL_POST_BOOT) background walk. Same probe-gated semantics as but with the longer
        `post_boot_stagger_delay_s` between spawns. Runs in a daemon thread so start_all() can return once 's
        fleet_ready publication completes.
        """
        writer = self._ensure_titan_hcl_state_writer()
        if writer is not None:
            writer.update(boot_phase="booting_b")
        # Poller is already live; ensure it (defensive).
        self._ensure_probe_poller_started()
        order = self._compute_boot_order(names)
        t0 = time.time()
        ready_count = self._spawn_capped(
            order, self._post_boot_stagger_delay_s, self._probe_wait_timeout_s)
        dt = time.time() - t0
        logger.info(
            "[Orchestrator] Phase B complete in %.1fs — %d/%d "
            "OPTIONAL_POST_BOOT modules RUNNING; publishing "
            "fleet_optional_ready", dt, ready_count, len(order))
        if writer is not None:
            writer.update(
                fleet_optional_ready=True,
                boot_phase="quiescent",
                post_boot_ready=ready_count)

    def _module_ready_publish_loop(self) -> None:
        """1Hz loop: snapshot {name: state.value} for every module and publish to module_ready.bin SHM ( follow-up Option
        B).
        """
        while not self._module_ready_publisher_stop.is_set():
            try:
                snapshot = {
                    name: info.state.value
                    for name, info in list(self._modules.items())
                }
                if self._module_ready_shm_writer is not None:
                    self._module_ready_shm_writer.publish(snapshot)
            except Exception as exc:
                # Throttled — one log per 60s.
                now = time.time()
                last = getattr(
                    self, "_module_ready_publish_last_err_log", 0.0)
                if now - last > 60.0:
                    logger.warning(
                        "[Guardian] module_ready.bin publish failed: %s",
                        exc)
                    self._module_ready_publish_last_err_log = now
            # 1Hz cadence. Use Event.wait so shutdown is responsive.
            self._module_ready_publisher_stop.wait(1.0)

    def stop_all(self, reason: str = "shutdown",
                 drain_budget_s: Optional[float] = None) -> int:
        """Gracefully stop all running modules. Returns the count stopped."""
        self._stop_requested = True
        # Stop the continuous probe poller (11D).
        try:
            self._probe_poller_stop.set()
        except Exception:
            pass
        # Stop module-ready SHM publisher.
        try:
            self._module_ready_publisher_stop.set()
            if self._module_ready_shm_writer is not None:
                self._module_ready_shm_writer.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._restart_executor.shutdown(wait=False, cancel_futures=True)
        except Exception:  # noqa: BLE001
            pass
        budget = (float(drain_budget_s) if drain_budget_s is not None
                  else STOP_ALL_DRAIN_BUDGET_S)
        deadline = time.monotonic() + budget

        targets = [(n, i) for n, i in list(self._modules.items())
                   if i.state in (ModuleState.RUNNING, ModuleState.STARTING,
                                  ModuleState.UNHEALTHY)]
        if not targets:
            return 0

        # broadcast SAVE_NOW to EVERY module. A publish costs
        # microseconds, so the fleet gets its checkpoint window simultaneously.
        for name, _info in targets:
            try:
                self.bus.publish(make_msg(
                    bus.SAVE_NOW, "guardian", name,
                    {"module": name, "reason": reason}))
            except Exception:  # noqa: BLE001 — a dead bus must not stall the drain
                pass

        # ONE shared save window for the whole fleet.
        _save_until = min(deadline, time.monotonic() + STOP_ALL_SAVE_WINDOW_S)
        while time.monotonic() < _save_until:
            time.sleep(0.05)

        # SIGTERM every module at once. THIS is the trigger.
        for name, info in targets:
            if info.process is None:
                continue
            try:
                info.process.terminate()
            except Exception:  # noqa: BLE001
                pass

        # one shared bounded reap; each join gets whatever is left.
        for _name, info in targets:
            if info.process is None:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                info.process.join(timeout=remaining)
            except Exception:  # noqa: BLE001
                pass

        # SIGKILL anything still alive. It had the full window; a
        # survivor here becomes the orphan ExecStopPost would have to kill.
        for name, info in targets:
            if info.process is None:
                continue
            try:
                if info.process.is_alive():
                    logger.warning(
                        "[Guardian] Module '%s' still alive after the %.0fs "
                        "drain — SIGKILL", name, budget)
                    info.process.kill()
            except Exception:  # noqa: BLE001
                pass

        # per-module bookkeeping (queues, state, death-cause logging).
        # `save_first=False`: the save window already happened above, and the
        # processes are gone, so this is fast.
        stopped = 0
        for name, _info in targets:
            try:
                self.stop(name, reason=reason, save_first=False)
            except Exception:  # noqa: BLE001
                pass
            stopped += 1
        return stopped

    def fast_kill(self, name: str) -> bool:
        """Fast SIGTERM-then-SIGKILL on a module — NO SAVE_NOW dance."""
        info = self._modules.get(name)
        if info is None:
            logger.warning("[Guardian] fast_kill: unknown module '%s'", name)
            return False
        if info.process is None or not info.process.is_alive():
            # Already exited via HIBERNATE — make sure state is clean
            self._finalize_module_cleanup(info, name)
            return True
        logger.info("[Guardian] fast_kill('%s') — straggler cleanup post-HIBERNATE", name)
        if getattr(info, 'adopted', False):
            self._kill_adopted_process(info, name)
        else:
            self._kill_owned_process(info, name)
        self._finalize_module_cleanup(info, name)
        return True

    def pause(self) -> None:
        """Mute monitor_tick + auto-restart WITHOUT iterating modules."""
        if self._stop_requested:
            logger.debug("[Guardian] pause() — already paused, no-op")
            return
        self._stop_requested = True
        logger.info("[Guardian] paused — monitor_tick muted, auto-restart "
                    "disabled (resume() to restore)")

    def resume(self) -> None:
        """Re-enable monitor_tick + auto-restart after a stop_all() pause."""
        if not self._stop_requested:
            logger.info("[Guardian] resume() called but already running — no-op")
            return
        self._stop_requested = False
        logger.info("[Guardian] resumed — monitor_tick re-enabled, "
                    "auto-restart back online")


    def _process_guardian_messages(self) -> None:
        """Drain guardian queue and process control messages."""
        msgs = self.bus.drain(self._guardian_queue, max_msgs=50)
        for msg in msgs:
            msg_type = msg.get("type")
            src = msg.get("src", "")

            if msg_type == MODULE_HEARTBEAT:
                info = self._modules.get(src)
                if info:
                    info.last_heartbeat = time.time()
                    self._ingest_hb_self_metrics(info, msg.get("payload", {}))

            elif msg_type == BUS_PEER_DIED:
                payload = msg.get("payload", {}) or {}
                name = payload.get("name", "")
                peer_pid = payload.get("pid")
                was_anon = bool(payload.get("was_anon", False))
                silent_for_s = float(payload.get("silent_for_s", 0.0))
                if was_anon:
                    logger.warning(
                        "[Guardian] anon connection died pre-subscribe "
                        "(pid=%s, silent=%.1fs); polling-path will discover "
                        "the actual module within ~1s", peer_pid, silent_for_s)
                    continue
                # Named worker died. Trigger restart now (faster than polling).
                info = self._modules.get(name)
                if info is None:
                    logger.warning(
                        "[Guardian] BUS_PEER_DIED for unknown module '%s' "
                        "(pid=%s) — ignoring", name, peer_pid)
                    continue
                if not info.spec.restart_on_crash:
                    logger.info(
                        "[Guardian] '%s' (pid=%s) died but restart_on_crash="
                        "False — leaving stopped", name, peer_pid)
                    continue
                logger.error(
                    "[Guardian] '%s' (pid=%s) DIED — broker peer-dead signal "
                    "(silent=%.1fs); restart triggered (idempotent w.r.t. "
                    "polling path)", name, peer_pid, silent_for_s)
                info.state = ModuleState.CRASHED
                self.bus.publish(make_msg(MODULE_CRASHED, "guardian", "core", {
                    "module": name, "exitcode": None,
                    "source": "broker_peer_dead",
                }))
                self.restart_async(name, reason="broker_peer_dead")

            elif msg_type == BUS_WORKER_ADOPT_REQUEST:
                self._handle_worker_adopt_request(msg)

            elif msg_type == MODULE_RELOAD_REQUEST:
                self._dispatch_reload_request(msg)

    def _handle_worker_adopt_request(self, msg: dict) -> None:
        """Handle one BUS_WORKER_ADOPT_REQUEST on the REAL Orchestrator."""
        payload = msg.get("payload", {}) or {}
        worker_name = payload.get("name")
        worker_pid = payload.get("pid")
        rid = msg.get("rid")
        if not worker_name or not isinstance(worker_pid, int):
            logger.warning(
                "[Guardian] BUS_WORKER_ADOPT_REQUEST malformed: %r", payload,
            )
            return
        rs = self._reloads_in_flight.get(worker_name)
        if rs is not None:
            try:
                rs.adoption_q.put_nowait(msg)
            except _queue_mod.Full:
                pass
            return
        ok = self.adopt_worker(worker_name, worker_pid)
        ack_payload = {
            "name": worker_name,
            "pid": worker_pid,
            "shadow_pid": os.getpid(),
        }
        if ok:
            ack_payload["status"] = "adopted"
            ack_payload["reason"] = None
        else:
            ack_payload["status"] = "rejected"
            if not self._pid_alive(worker_pid):
                ack_payload["reason"] = "pid_not_alive"
            elif worker_name not in self._modules:
                ack_payload["reason"] = "unknown_name"
            else:
                ack_payload["reason"] = "already_running"
        self.bus.publish(make_msg(
            BUS_WORKER_ADOPT_ACK,
            "guardian",
            worker_name,
            ack_payload,
            rid=rid,
        ))

    @staticmethod
    def _get_rss_mb(pid: int) -> float:
        """Read REAL resident memory from /proc/{pid}/status — RssAnon, NOT VmRSS."""
        try:
            _anon: Optional[float] = None
            _vmrss: Optional[float] = None
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("RssAnon:"):
                        _anon = int(line.split()[1]) / 1024.0  # kB → MB
                        if _vmrss is not None:
                            break
                    elif line.startswith("VmRSS:"):
                        _vmrss = int(line.split()[1]) / 1024.0
                        if _anon is not None:
                            break
            if _anon is not None:
                return _anon
            if _vmrss is not None:
                return _vmrss
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
        return 0.0

    @staticmethod
    def _get_cpu_time_seconds(pid: int) -> float:
        """Read total CPU time (utime+stime) from /proc/{pid}/stat in seconds."""
        try:
            with open(f"/proc/{pid}/stat") as f:
                fields = f.read().split()
            # Fields per proc(5): utime=14, stime=15 (1-indexed). Account for
            # the comm field which can contain spaces wrapped in parentheses.
            # Easier: take last close-paren and slice from there.
            raw = open(f"/proc/{pid}/stat").read()
            tail = raw.rsplit(")", 1)[1].split()
            # After ')' the indices shift: state=0, ppid=1, ..., utime=11, stime=12.
            utime = int(tail[11])
            stime = int(tail[12])
            ticks_per_sec = os.sysconf("SC_CLK_TCK") or 100
            return (utime + stime) / float(ticks_per_sec)
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError, OSError):
            pass
        return 0.0

    def _ingest_hb_self_metrics(self, info, payload: dict) -> None:
        """Ingest MODULE_HEARTBEAT self-metrics → ModuleInfo."""
        if not isinstance(payload, dict):
            return
        rss = payload.get("rss_mb", 0)
        if rss:
            info.rss_mb = rss
        pid = payload.get("pid", 0)
        if pid:
            info.pid = pid
        cpu_delta = payload.get("cpu_delta_s", None)
        if cpu_delta is not None:
            info.cpu_delta_s = cpu_delta
        if info.state == ModuleState.STOPPED:
            info.state = ModuleState.RUNNING

    def get_status(self) -> dict:
        """Return a dict of module statuses for the Observatory API."""
        result = {}
        for name, info in self._modules.items():
            result[name] = {
                "state": info.state.value,
                "pid": info.pid,
                "rss_mb": round(info.rss_mb, 1),
                "cpu_delta_s": round(info.cpu_delta_s, 3),  # per-interval CPU seconds
                "uptime": round(time.time() - info.start_time, 1) if info.start_time else 0,
                "restart_count": info.restart_count,
                "restarts_in_window": len(info.restart_timestamps),
                "last_heartbeat_age": round(time.time() - info.last_heartbeat, 1) if info.last_heartbeat else -1,
                # Microkernel — layer exposed per module.
                "layer": info.spec.layer,
                # Microkernel (S6) — start method for hybrid policy.
                "start_method": info.spec.start_method,
                # Microkernel — adoption sentinel + timestamp.
                "adopted": info.adopted,
                "adopt_ts": info.adopt_ts if info.adopted else 0.0,
                # seconds until the supervisor
                # auto-re-enables this DISABLED module ("re-enabling in Ns"
                # observable); None when not disabled.
                "reenable_eta_s": (
                    round(max(0.0, REENABLE_COOLDOWN_S - (time.time() - info.disabled_at)), 1)
                    if info.state == ModuleState.DISABLED and info.disabled_at > 0
                    else None),
            }
        return result

    # ── Microkernel — layer queries ─────────────────────

    def get_layer(self, name: str) -> str | None:
        """Return the layer tag for a registered module, or None."""
        info = self._modules.get(name)
        return info.spec.layer if info else None

    def get_modules_by_layer(self, layer: str) -> list[str]:
        """Return sorted list of module names registered at the given layer."""
        return sorted(
            n for n, info in self._modules.items() if info.spec.layer == layer
        )

    def layer_stats(self) -> dict:
        """Return per-layer counters (total + per-state) for dashboard exposure. Used by /v4/guardian-status and arch_map
        layers.
        """
        stats: dict[str, dict[str, int]] = {
            "L0": {"total": 0, "running": 0, "crashed": 0, "disabled": 0},
            "L1": {"total": 0, "running": 0, "crashed": 0, "disabled": 0},
            "L2": {"total": 0, "running": 0, "crashed": 0, "disabled": 0},
            "L3": {"total": 0, "running": 0, "crashed": 0, "disabled": 0},
        }
        for info in self._modules.values():
            bucket = stats.get(info.spec.layer)
            if bucket is None:
                continue  # unknown layer — shouldn't happen after register() validation
            bucket["total"] += 1
            if info.state == ModuleState.RUNNING:
                bucket["running"] += 1
            elif info.state == ModuleState.CRASHED:
                bucket["crashed"] += 1
            elif info.state == ModuleState.DISABLED:
                bucket["disabled"] += 1
        return stats

    def is_running(self, name: str) -> bool:
        info = self._modules.get(name)
        return info is not None and info.state == ModuleState.RUNNING

    def is_started(self, name: str) -> bool:
        """True if the module's worker process is spawned (RUNNING or STARTING)."""
        info = self._modules.get(name)
        return info is not None and info.state in (
            ModuleState.RUNNING, ModuleState.STARTING)

    def query_module(self, name: str, action: str, payload: dict | None = None,
                     timeout: float = 5.0) -> dict | None:
        """Send a QUERY to a running module and wait for its RESPONSE."""
        import uuid
        info = self._modules.get(name)
        if info is None or info.state != ModuleState.RUNNING:
            return None

        # Socket-mode path: route via bus.request (broker delivers QUERY,
        # worker publishes RESPONSE back to "guardian_query_<rid>", we
        # consume one message off that reply queue).
        if self.bus.has_socket_broker:
            rid = str(uuid.uuid4())
            reply_name = f"guardian_query_{rid[:8]}"
            reply_q = self.bus.subscribe(reply_name, reply_only=True)
            try:
                req_msg = {
                    "type": "QUERY",
                    "src": reply_name,  # worker echoes RESPONSE back to here
                    "dst": name,
                    "rid": rid,
                    "payload": {"action": action, **(payload or {})},
                    "ts": time.time(),
                }
                self.bus.publish(req_msg)
                deadline = time.time() + timeout
                while time.time() < deadline:
                    try:
                        resp = reply_q.get(timeout=min(0.2, max(0.01, deadline - time.time())))
                    except Empty:
                        continue
                    except Exception:
                        return None
                    if resp.get("rid") == rid:
                        return resp.get("payload")
                return None
            finally:
                # Always tear down the transient reply subscription.
                try:
                    self.bus.unsubscribe(reply_name, reply_q)
                except Exception:
                    pass

        # Legacy (no-broker) path — kept for tests + legacy fallback only.
        if info.queue is None:
            return None
        rid = str(uuid.uuid4())
        msg = {
            "type": "QUERY",
            "src": "guardian",
            "dst": name,
            "rid": rid,
            "payload": {"action": action, **(payload or {})},
            "ts": time.time(),
        }
        try:
            info.queue.put_nowait(msg)
        except Exception:
            return None
        deadline = time.time() + timeout
        stashed: list = []
        result = None
        while time.time() < deadline:
            try:
                resp = info.send_queue.get(timeout=0.2)
                if resp.get("rid") == rid:
                    result = resp.get("payload")
                    break
                stashed.append(resp)
            except Exception:
                continue
        for m in stashed:
            try:
                info.send_queue.put_nowait(m)
            except Exception:
                pass
        return result

    def drain_send_queues(self) -> int:
        """Drain all module send queues and publish their messages to the bus. Called by Core in its monitor loop to
        route worker responses back. Returns total messages routed.
        """
        from queue import Empty
        from titan_hcl.bus import META_CGN_SIGNAL
        try:
            from titan_hcl.core.bus_health import get_global_monitor
            _bh_monitor = get_global_monitor()
        except Exception:
            _bh_monitor = None

        total = 0
        for name, info in self._modules.items():
            if info.send_queue is None:
                continue
            for _ in range(100):  # max 100 msgs per module per tick
                try:
                    msg = info.send_queue.get_nowait()
                    # Observe META_CGN_SIGNAL in the parent so /v4/bus-health
                    # reflects actual worker emissions.
                    if msg.get("type") == META_CGN_SIGNAL:
                        p = msg.get("payload", {}) or {}
                        if _bh_monitor is not None:
                            try:
                                _bh_monitor.record_emission(
                                    producer_src=msg.get("src", "unknown"),
                                    consumer=str(p.get("consumer", "")),
                                    event_type=str(p.get("event_type", "")),
                                    intensity=float(p.get("intensity", 1.0)),
                                )
                            except Exception as _rec_err:
                                logger.debug(
                                    "[Guardian] BusHealthMonitor.record_emission "
                                    "failed: %s", _rec_err)
                        # Persistent append to data/meta_cgn_emissions.jsonl
                        try:
                            _append_meta_cgn_emission_log(msg, p)
                        except Exception as _log_err:
                            # Best-effort: don't let disk issues break bus drain.
                            # WARN because silent failure would hide an observability
                            # gap (e.g. disk full, permission issue).
                            logger.warning(
                                "[Guardian] Persistent emission log append failed: "
                                "%s (emission still bus-delivered)", _log_err)
                    self.bus.publish(msg)
                    total += 1
                except Empty:
                    break
        return total


def _module_wrapper(entry_fn: Callable, name: str, recv_queue, send_queue,
                    config: dict, start_method: str = "fork",
                    broadcast_topics: Optional[list] = None,
                    reply_only: bool = False) -> None:
    """Wrapper that runs in the child process. Sets up logging, lifecycle protection, bus bootstrap, swap- handler
    bootstrap, then calls the entry function and handles crashes.
    """
    try:
        import setproctitle as _spt
        _spt.setproctitle(f"titan_hcl:{name}")
    except Exception:  # noqa: BLE001 — identity is best-effort, never fatal
        pass
    try:
        from titan_hcl.core.worker_lifecycle import set_proc_name
        set_proc_name(name)
    except Exception:  # noqa: BLE001 — identity is best-effort, never fatal
        pass

    try:
        import faulthandler as _faulthandler
        if not _faulthandler.is_enabled():
            _faulthandler.enable()  # default sink = sys.stderr → journal
    except Exception:  # noqa: BLE001
        pass

    # Configure logging for child process
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [%(levelname)s] [{name}] %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        from titan_hcl.utils.blank_exception_filter import (
            install as _install_blank_exc)
        _install_blank_exc()
    except Exception:  # noqa: BLE001 — logging hygiene must never break boot
        pass
    logger = logging.getLogger(name)
    logger.info("Module '%s' process started (pid=%d)", name, os.getpid())

    from titan_hcl.core.worker_lifecycle import install_full_protection
    _wl = install_full_protection()
    from titan_hcl.core.worker_shutdown import install_worker_sigterm_handler
    _sig_ok = install_worker_sigterm_handler()
    logger.info(
        "Module '%s' lifecycle protection: pdeathsig=%s watcher=%s sigterm_floor=%s",
        name, _wl["pdeathsig_installed"], _wl["watcher_started"], _sig_ok,
    )

    phase_b_reload_swap_id = None
    if isinstance(config, dict):
        phase_b_reload_swap_id = config.pop("_phase_b_reload_swap_id", None)

    bus_client = None
    try:
        from titan_hcl.core.worker_bus_bootstrap import setup_worker_bus
        recv_queue, send_queue, bus_client = setup_worker_bus(
            name, recv_queue, send_queue,
            topics=broadcast_topics,
            reply_only=reply_only,
            phase_b_reload_swap_id=phase_b_reload_swap_id,
        )
        if bus_client is not None:
            from titan_hcl.core.worker_swap_handler import (
                SwapHandlerState,
                set_active_swap_state,
                start_supervision_thread,
            )
            swap_state = SwapHandlerState(
                name=name,
                start_method=start_method,
                watcher_state=_wl["watcher_state"],
                bus_client=bus_client,
            )
            set_active_swap_state(swap_state)
            if start_method == "spawn":
                start_supervision_thread(swap_state)
                logger.info(
                    "Module '%s' B.2.1 wiring active (start_method=%s, "
                    "supervision daemon ticking)",
                    name, start_method,
                )
            else:
                logger.info(
                    "Module '%s' B.2.1 wiring active (start_method=%s, supervision skipped — fork-mode dies with parent, adoption "
                    "not applicable)",
                    name, start_method,
                )
    except Exception as e:  # noqa: BLE001 — never crash worker boot on wiring
        logger.warning(
            "Module '%s' B.2.1 wiring init failed: %s — continuing in legacy mode",
            name, e, exc_info=True,
        )

    try:
        from titan_hcl import params as _params
        _params.start_config_watch()
    except Exception as e:  # noqa: BLE001
        logger.warning("Module '%s' config-watch start failed: %s", name, e)

    try:
        entry_fn(recv_queue, send_queue, name, config)
    except KeyboardInterrupt:
        logger.info("Module '%s' interrupted", name)
    except Exception as e:
        logger.error("Module '%s' crashed: %s", name, e, exc_info=True)
        raise
    finally:
        try:
            from titan_hcl.core.worker_shutdown import run_shutdown_saves
            _n_saved = run_shutdown_saves()
            if _n_saved:
                logger.info("Module '%s' bus-independent shutdown saves: %d", name, _n_saved)
        except Exception:  # noqa: BLE001 — never let save-teardown mask the exit
            logger.warning("Module '%s' run_shutdown_saves error", name, exc_info=True)
        if bus_client is not None:
            try:
                bus_client.stop()
            except Exception:  # noqa: BLE001
                pass
        try:
            from titan_hcl.core.worker_swap_handler import set_active_swap_state
            set_active_swap_state(None)
        except Exception:  # noqa: BLE001
            pass
        logger.info("Module '%s' process exiting", name)


Guardian = Orchestrator
