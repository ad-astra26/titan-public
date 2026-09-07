"""titan_hcl.supervisor.core — Supervisor class."""
from __future__ import annotations

import logging

from titan_hcl.utils.silent_swallow import swallow_warn
import queue as _queue
import time
from collections import deque
from typing import TYPE_CHECKING, Optional

from titan_hcl.bus import (
    DivineBus,
    MODULE_ERROR,
    MODULE_RESTART_REQUEST,
    make_msg,
)
from titan_hcl.errors import Severity, is_unrecoverable

if TYPE_CHECKING:
    from titan_hcl.orchestrator import Orchestrator

logger = logging.getLogger(__name__)


# Constants imported lazily from orchestrator/core to avoid circular import
# at module load time. lazy-binding keeps the supervisor
# module standalone-loadable for the future 11E.b.2 split.
_MIN_CPU_DELTA_FOR_ALIVE: Optional[float] = None
_MAX_STARVED_CYCLES: Optional[int] = None
_REENABLE_COOLDOWN_S: Optional[float] = None
_RSS_SUSTAINED_OVER_CYCLES: int = 30

_RESTART_REQUEST_COOLDOWN_S: float = 90.0

_FATAL_MODULE_ERROR_DISABLE_THRESHOLD: int = 3
# Max ModuleError messages drained per monitor_tick — backstop against a flood
# (the bus already rate-limits to 100/s per (module,code); this bounds journal
# render + processing cost on a 1 Hz tick to a known ceiling).
_MODULE_ERROR_DRAIN_CAP_PER_TICK: int = 200


def _load_constants() -> None:
    global _MIN_CPU_DELTA_FOR_ALIVE, _MAX_STARVED_CYCLES, _REENABLE_COOLDOWN_S
    if _MIN_CPU_DELTA_FOR_ALIVE is None:
        from titan_hcl.orchestrator.core import (
            MAX_STARVED_CYCLES,
            MIN_CPU_DELTA_FOR_ALIVE,
            REENABLE_COOLDOWN_S,
        )
        _MIN_CPU_DELTA_FOR_ALIVE = MIN_CPU_DELTA_FOR_ALIVE
        _MAX_STARVED_CYCLES = MAX_STARVED_CYCLES
        _REENABLE_COOLDOWN_S = REENABLE_COOLDOWN_S


class _UnknownRegistryPid(RuntimeError):
    """Marker for the skipped-pid-policing counter."""


class Supervisor:
    """supervisor — fault detection + restart trigger."""

    def __init__(
        self,
        bus: DivineBus,
        orchestrator: "Orchestrator",
        config: Optional[dict] = None,
    ):
        self.bus = bus
        self.orchestrator = orchestrator
        self._config = config or {}
        self._restart_requested_at: dict[str, float] = {}

        self._module_error_journal_render = bool(
            self._config.get("module_error_journal_render", True))
        self._taxonomy_disable_gate = bool(
            self._config.get("taxonomy_fatal_disable_gate", True))
        self._fatal_disable_threshold = int(
            self._config.get("fatal_module_error_disable_threshold",
                             _FATAL_MODULE_ERROR_DISABLE_THRESHOLD))
        # Per-module rolling timestamps of FATAL ModuleErrors (window = the
        # orchestrator restart_window). deque so old entries age out cheaply.
        self._fatal_error_ts: dict[str, deque] = {}
        self._module_error_queue = None
        if self._module_error_journal_render or self._taxonomy_disable_gate:
            try:
                self._module_error_queue = bus.subscribe(
                    "guardian_module_errors", types=[MODULE_ERROR])
            except Exception as e:  # noqa: BLE001 — never crash supervision boot
                logger.warning(
                    "[Supervisor] MODULE_ERROR subscription failed: %s — "
                    "taxonomy journal/disable gate inactive this boot", e)

    # ── restart-trigger emission ──────────────────────────────────────────

    def publish_module_restart_request(
        self,
        name: str,
        reason: str = "supervisor_request",
        **extra,
    ) -> None:
        """Locked — emit MODULE_RESTART_REQUEST(name, reason) to the bus."""
        payload = {"name": name, "reason": reason, **extra}
        self.bus.publish(make_msg(
            MODULE_RESTART_REQUEST,
            src="supervisor",
            dst="guardian_hcl_lifecycle",
            payload=payload,
        ))
        logger.info(
            "[Supervisor] published MODULE_RESTART_REQUEST(name=%s, reason=%s)",
            name, reason,
        )

    # ── — structured-error taxonomy consumer ────────────────────────

    def _process_module_errors(self) -> None:
        """Drain the dedicated MODULE_ERROR queue."""
        q = self._module_error_queue
        if q is None:
            return
        window = float(getattr(self.orchestrator, "_restart_window_seconds", 60.0))
        drained = 0
        while drained < _MODULE_ERROR_DRAIN_CAP_PER_TICK:
            try:
                msg = q.get_nowait()
            except _queue.Empty:
                break
            except Exception:  # noqa: BLE001 — a bad msg must never break the tick
                break
            drained += 1
            payload = msg.get("payload") if isinstance(msg, dict) else None
            if not isinstance(payload, dict):
                continue
            module = str(payload.get("module_name") or payload.get("module") or "unknown")
            code = str(payload.get("error_code") or "UNKNOWN")
            severity = str(payload.get("severity") or "ERROR")
            summary = str(payload.get("message") or "")

            # (b) greppable journal tag — one stable shape per ModuleError.
            if self._module_error_journal_render:
                logger.error("[ERR][%s][%s][%s] %s", module, code, severity, summary)

            # (c) DISABLE gate — FATAL only.
            if not self._taxonomy_disable_gate or severity != Severity.FATAL.value:
                continue
            now = time.time()
            buf = self._fatal_error_ts.get(module)
            if buf is None:
                buf = deque()
                self._fatal_error_ts[module] = buf
            buf.append(now)
            while buf and (now - buf[0]) > window:
                buf.popleft()

            unrecoverable = is_unrecoverable(code)
            if unrecoverable or len(buf) >= self._fatal_disable_threshold:
                reason = ("unrecoverable_fatal_module_error" if unrecoverable
                          else "repeated_fatal_module_error")
                logger.critical(
                    "[Supervisor] DISABLE gate fired for '%s' — %s "
                    "(error_code=%s, fatal_count=%d/%d in %.0fs window)",
                    module, reason, code, len(buf),
                    self._fatal_disable_threshold, window)
                try:
                    self.orchestrator.disable(
                        module, reason, error_code=code,
                        severity=severity, count=len(buf))
                except Exception as e:  # noqa: BLE001 — disable failure must not break the tick
                    logger.error(
                        "[Supervisor] disable('%s') failed: %s", module, e,
                        exc_info=True)
                buf.clear()  # reset so auto-re-enable gets a clean window

    # ── Supervisory loop (monitor_tick) ────────────────────

    def monitor_tick(self) -> None:
        """Periodic supervisory sweep — fault detection + restart triggering."""
        from titan_hcl.bus import MODULE_CRASHED  # lazy, avoid circular
        from titan_hcl.orchestrator.module_registry import ModuleState

        _load_constants()
        orch = self.orchestrator

        if orch._stop_requested:
            return

        orch._process_guardian_messages()

        # drain the dedicated MODULE_ERROR queue: render greppable
        # journal tags + run the taxonomy DISABLE gate. Separate queue from the
        # liveness drain above, so a ModuleError flood never crowds heartbeats.
        self._process_module_errors()

        now = time.time()
        bank = None
        try:
            bank = orch._ensure_module_state_reader_bank()
        except Exception:  # noqa: BLE001
            bank = None

        for name, info in orch._modules.items():
            # 1. Auto-re-enable disabled modules after cooldown (orchestrator
            # lifecycle state, not a SHM-slot transition).
            if info.state == ModuleState.DISABLED and info.disabled_at > 0:
                elapsed = now - info.disabled_at
                if elapsed >= _REENABLE_COOLDOWN_S:
                    logger.info(
                        "[Supervisor] Auto-re-enabling module '%s' after "
                        "%.0fs cooldown", name, elapsed)
                    orch.enable(name)
                continue

            # supervision suppressed during
            # reload-in-flight; orchestrator owns lifecycle of OLD pid.
            if info.reload_in_flight:
                continue

            if getattr(info.spec, "kernel_supervised", False):
                continue

            # Modules the orchestrator never autostarted / deliberately stopped
            # have no live slot to police.
            if not info.spec.autostart and info.state in (
                    ModuleState.STOPPED, ModuleState.DISABLED):
                continue

            # ── Authoritative health read from the SHM slot ──
            entry = None
            if bank is not None:
                try:
                    entry = bank.read(name)
                except Exception:  # noqa: BLE001 — SHM read must never crash tick
                    entry = None
            if entry is None:
                # No slot yet: worker hasn't begun writing (pre-boot) or this
                # module doesn't use ModuleStateWriter. Nothing to assess.
                continue

            sstate = entry.state or ""
            spid = int(entry.pid or 0)
            shb = float(entry.last_heartbeat or 0.0)

            # STOPPED / DISABLED are intentional — never police them.
            if sstate in ("stopped", "disabled"):
                continue

            _expected_pid = int(info.pid or 0)
            if spid > 0 and _expected_pid > 0 and spid != _expected_pid:
                continue

            _pid_policing_ok = True
            if spid > 0 and _expected_pid == 0:
                _pid_policing_ok = False
                # Emit the evidence rather than assume it: this is the exact
                # precondition the fix rests on, so it stays observable in prod.
                swallow_warn(
                    f"[Supervisor] pid-policing SKIPPED for '{name}' — registry "
                    f"pid unknown (slot pid={spid}); a stale slot pid here would "
                    f"false-fire shm_pid_dead on a live module",
                    _UnknownRegistryPid(f"{name}: slot_pid={spid} expected_pid=0"),
                    key="supervisor.core.pid_police_skipped_unknown_pid",
                    throttle=50)

            # ── Fault detection ──
            fault_reason: Optional[str] = None

            if spid > 0 and _pid_policing_ok:
                import os as _os
                import errno as _errno
                try:
                    _os.kill(spid, 0)  # liveness: signal-0
                except OSError as _ke:
                    if _ke.errno == _errno.ESRCH:
                        fault_reason = "shm_pid_dead"
                    # EPERM → exists under another uid → treat as alive.

            # Explicit terminal/degraded states (only if pid wasn't already dead).
            if fault_reason is None and sstate == "crashed":
                fault_reason = "shm_state_crashed"
            elif fault_reason is None and sstate == "unhealthy":
                fault_reason = "shm_state_unhealthy"

            if sstate in ("starting", "booted", "probing") and fault_reason is None:
                continue

            if fault_reason is None and sstate == "running" and spid > 0 and shb > 0:
                hb_timeout = info.spec.heartbeat_timeout
                if now - shb > hb_timeout:
                    cpu_now = orch._get_cpu_time_seconds(spid)
                    cpu_grew = (info.last_cpu_time > 0.0
                                and cpu_now - info.last_cpu_time
                                >= _MIN_CPU_DELTA_FOR_ALIVE)
                    if (cpu_grew and info.consecutive_starved_cycles
                            < _MAX_STARVED_CYCLES):
                        info.consecutive_starved_cycles += 1
                        info.last_cpu_time = cpu_now
                        info.last_cpu_sample_ts = now
                        logger.warning(
                            "[Supervisor] Module '%s' heartbeat stale "
                            "(%.1fs > %.0fs) but CPU grew +%.2fs — alive-but-"
                            "starved cycle %d/%d, deferring restart",
                            name, now - shb, hb_timeout,
                            cpu_now - info.last_cpu_time,
                            info.consecutive_starved_cycles, _MAX_STARVED_CYCLES)
                    else:
                        fault_reason = (
                            "heartbeat_timeout_starved_grace_exhausted"
                            if info.consecutive_starved_cycles
                            >= _MAX_STARVED_CYCLES else "heartbeat_timeout")
                else:
                    # Fresh heartbeat — refresh CPU baseline + reset starve +
                    # clear any restart-request marker (module recovered).
                    info.last_cpu_time = orch._get_cpu_time_seconds(spid)
                    info.last_cpu_sample_ts = now
                    info.consecutive_starved_cycles = 0
                    self._restart_requested_at.pop(name, None)
                    # Reset restart count after sustained uptime.
                    if (info.ready_time > 0
                            and now - info.ready_time > orch._sustained_uptime_reset
                            and info.restart_count > 0):
                        info.restart_count = 0
                        info.restart_timestamps.clear()

            if fault_reason is None and sstate == "running" and spid > 0:
                rss = orch._get_rss_mb(spid)   # RssAnon (real memory)
                info.rss_mb = rss
                if rss > info.spec.rss_limit_mb:
                    if getattr(orch, "_rss_over_throttles", True):
                        info.consecutive_rss_over_cycles += 1
                        _n = info.consecutive_rss_over_cycles
                        _sustained = _n >= _RSS_SUSTAINED_OVER_CYCLES
                        if _n == 1 or _n % _RSS_SUSTAINED_OVER_CYCLES == 0:
                            logger.warning(
                                "[Supervisor] Module '%s' RssAnon %.0fMB over rss_limit %dMB for %d cycle(s) — THROTTLE, not restart (resource "
                                "conditions never drive lifecycle). %s",
                                name, rss, info.spec.rss_limit_mb, _n,
                                "SUSTAINED — genuine memory pressure, surfacing "
                                "for root-cause (still no respawn)" if _sustained
                                else "rechecking — letting it settle")
                    else:
                        # kill-switch: legacy resource-fault→restart behavior.
                        fault_reason = f"rss_{rss:.0f}mb"
                else:
                    info.consecutive_rss_over_cycles = 0   # under-limit / recovered

            if fault_reason is None:
                continue

            if not info.spec.restart_on_crash:
                continue
            last_req = self._restart_requested_at.get(name, 0.0)
            if now - last_req < _RESTART_REQUEST_COOLDOWN_S:
                continue
            self._restart_requested_at[name] = now
            if fault_reason in ("shm_pid_dead", "shm_state_crashed"):
                self.bus.publish(make_msg(
                    MODULE_CRASHED, "supervisor", "core",
                    {"module": name, "exitcode": None, "source": fault_reason}))
            lvl = (logging.ERROR if info.spec.layer == "L1"
                   else logging.WARNING)
            logger.log(
                lvl,
                "[Supervisor] Module '%s' [%s] fault=%s (shm_state=%s pid=%d "
                "hb_age=%.1fs) — requesting restart",
                name, info.spec.layer, fault_reason, sstate, spid,
                (now - shb) if shb > 0 else -1.0)
            self.publish_module_restart_request(name, reason=fault_reason)

    # ── Status forwarders ────────────────────────────────────────────────────

    def is_running(self, name: str) -> bool:
        return self.orchestrator.is_running(name)

    def is_started(self, name: str) -> bool:
        return self.orchestrator.is_started(name)

    def get_status(self) -> dict:
        return self.orchestrator.get_status()

    def get_layer(self, name: str) -> Optional[str]:
        return self.orchestrator.get_layer(name)

    def layer_stats(self) -> dict:
        return self.orchestrator.layer_stats()
