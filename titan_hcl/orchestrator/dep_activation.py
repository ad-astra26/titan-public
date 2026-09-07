"""titan_hcl.orchestrator.dep_activation — dep-activation + critical-deps gating."""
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
    MODULE_HEARTBEAT,
    MODULE_READY,
    MODULE_RELOAD_ACK,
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
RESTART_WINDOW_SECONDS = 600.0  # 10-minute sliding window for restart tracking
SUSTAINED_UPTIME_RESET = 300.0  # 5 minutes of uptime before restart count resets
REENABLE_COOLDOWN_S = 180.0    # 3min (was 600) auto-re-enable cooldown
MIN_CPU_DELTA_FOR_ALIVE = 1.0   # seconds of CPU time per heartbeat window proves liveness
MAX_STARVED_CYCLES = 5          # how many consecutive starved-but-alive cycles to tolerate



from titan_hcl.orchestrator.module_registry import (
    ModuleInfo,
    ModuleSpec,
    ModuleState,
    ReloadState,
)

class OrchestratorDepActivationMixin:
    """Mixin providing dep-activation + critical-deps gating — see +."""

    def _activate_dependencies(self, name: str) -> None:
        """pre-start dependency activation."""
        info = self._modules.get(name)
        if not info or not info.spec.dependencies:
            return
        for dep in info.spec.dependencies:
            if dep.action != DependencyAction.ENSURE_RUNNING:
                continue
            if dep.severity != DependencySeverity.CRITICAL:
                continue
            if dep.kind != DependencyKind.MODULE:
                continue

            dep_info = self._modules.get(dep.name)
            if dep_info is None:
                logger.error(
                    "[Guardian] ENSURE_RUNNING dep '%s' for module '%s' is not registered — cannot activate",
                    dep.name, name)
                self.bus.publish(make_msg(
                    SUPERVISION_DEPENDENCY_BLOCKED, "guardian", "kernel", {
                        "child_name": name,
                        "supervisor": "guardian_HCL",
                        "blocked_dependency": dep.name,
                        "dependency_kind": dep.kind.value,
                        "severity": dep.severity.value,
                        "reason": "unregistered_dep",
                        "ts": time.time(),
                    }))
                continue

            if dep_info.state == ModuleState.RUNNING:
                continue  # Already up; nothing to do.

            if dep_info.state == ModuleState.DISABLED:
                logger.warning(
                    "[Guardian] ENSURE_RUNNING dep '%s' for module '%s' is DISABLED — skipping activation",
                    dep.name, name)
                continue

            # Dep is registered + STOPPED/CRASHED/UNHEALTHY/STARTING →
            # announce + recursively start.
            logger.info(
                "[Guardian] Activating dep '%s' for module '%s' (current state=%s)",
                dep.name, name, dep_info.state.value)
            self.bus.publish(make_msg(
                SUPERVISION_DEPENDENCY_ACTIVATING, "guardian", "kernel", {
                    "child_name": name,
                    "supervisor": "guardian_HCL",
                    "dependency_name": dep.name,
                    "dependency_kind": dep.kind.value,
                    "severity": dep.severity.value,
                    "ts": time.time(),
                }))

            self.start(dep.name)

            became_ready = self._wait_for_module_running(
                dep.name,
                timeout_s=SUPERVISION_DEPENDENCY_ACTIVATION_TIMEOUT_S)

            if not became_ready:
                logger.warning(
                    "[Guardian] Dep '%s' did not reach READY in %.0fs for module '%s' — proceeding with dependent start anyway",
                    dep.name, SUPERVISION_DEPENDENCY_ACTIVATION_TIMEOUT_S,
                    name)

    def _check_critical_dependencies(
        self, name: str, info: "ModuleInfo",
    ) -> Optional[str]:
        """Run pre-respawn dep check Returns the name of the first blocking critical dependency, or None if all are
        healthy.
        """
        for dep in info.spec.dependencies:
            if dep.check is None:
                continue  # framework declared but no probe wired yet
            try:
                healthy = bool(dep.check())
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[Guardian] dep probe '%s' for module '%s' raised %s — "
                    "treating as down (fail-closed)", dep.name, name, e)
                healthy = False
            if not healthy:
                if dep.severity == DependencySeverity.CRITICAL:
                    return dep.name
                # Soft dep failed — emit degraded event + continue.
                self.bus.publish(make_msg(
                    SUPERVISION_DEPENDENCY_DEGRADED, "guardian", "kernel", {
                        "child_name": name,
                        "supervisor": "guardian_HCL",
                        "dependency_name": dep.name,
                        "kind": dep.kind.value,
                        "severity": dep.severity.value,
                    }))
        return None
