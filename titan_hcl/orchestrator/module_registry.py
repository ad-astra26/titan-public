"""titan_hcl.orchestrator.module_registry — dataclasses + supervision-log helper."""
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




class ModuleState(Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    # worker has finished in-process
    # scaffolding; titan_hcl will detect this state via 1Hz SHM poll and
    # dispatch MODULE_PROBE_REQUEST.
    BOOTED = "booted"
    # worker received MODULE_PROBE_REQUEST and is running probe_fn.
    PROBING = "probing"
    RUNNING = "running"
    UNHEALTHY = "unhealthy"
    CRASHED = "crashed"
    DISABLED = "disabled"


@dataclass
class ModuleSpec:
    """Specification for a supervised module."""
    name: str
    entry_fn: Callable  # function(bus_queue, config) → runs in child process
    config: dict = field(default_factory=dict)
    rss_limit_mb: int = DEFAULT_RSS_LIMIT_MB
    autostart: bool = False      # start immediately on Guardian boot
    lazy: bool = True            # start on first use (via proxy)
    restart_on_crash: bool = True
    heartbeat_timeout: float = HEARTBEAT_TIMEOUT  # per-module override
    reply_only: bool = False     # if True, skip dst="all" broadcasts (only receive targeted msgs)
    kernel_supervised: bool = False
    layer: str = "L3"
    start_method: str = "fork"
    broadcast_topics: list = field(default_factory=list)
    b2_1_swap_critical: bool = True
    critical_data_writer: bool = False
    dependencies: list[Dependency] = field(default_factory=list)
    probe_fn: Optional[Callable] = None
    boot_priority: str = "mandatory"
    reports_lifecycle_slot: bool = True


@dataclass
class ModuleInfo:
    """Runtime state for a supervised module."""
    spec: ModuleSpec
    state: ModuleState = ModuleState.STOPPED
    process: Optional[Process] = None
    pid: Optional[int] = None
    queue: Optional[AnyQueue] = None     # module's receive queue (bus→worker)
    send_queue: Optional[AnyQueue] = None  # module's send queue (worker→bus)
    last_heartbeat: float = 0.0
    start_time: float = 0.0
    restart_count: int = 0
    last_restart: float = 0.0
    rss_mb: float = 0.0
    restart_timestamps: deque = field(default_factory=lambda: deque(maxlen=MAX_RESTARTS_IN_WINDOW + 1))
    ready_time: float = 0.0  # when MODULE_READY was received
    disabled_at: float = 0.0  # when module was disabled (for auto-re-enable cooldown)
    last_cpu_time: float = 0.0           # /proc/<pid>/stat utime+stime sample (seconds)
    last_cpu_sample_ts: float = 0.0      # when last_cpu_time was sampled
    consecutive_starved_cycles: int = 0  # heartbeat misses where CPU grew (alive-but-starved)
    consecutive_rss_over_cycles: int = 0  # cycles RssAnon > rss_limit — THROTTLE not respawn (2, /F)
    cpu_delta_s: float = 0.0             # per-interval CPU seconds self-reported in MODULE_HEARTBEAT
    adopted: bool = False
    adopt_ts: float = 0.0                # when adoption completed (for telemetry)
    reason_buffer: deque = field(default_factory=lambda: deque(maxlen=16))
    # track in-flight escalations + dependency-blocked state.
    last_escalation_id: Optional[str] = None
    blocked_dependency: Optional[str] = None
    blocked_since: float = 0.0
    dep_block_escalated_at: float = 0.0
    reload_in_flight: bool = False


@dataclass
class ReloadState:
    """orchestrator state for one in-flight per-module hot-reload. Owned by Guardian._reloads_in_flight (keyed by
    module_name). Lifetime is from `reload_module()` entry to terminal MODULE_RELOAD_ACK emission; the
    orchestrator deletes the entry under `Guardian._reload_lock` before returning.
    """
    swap_id: str
    module_name: str
    old_pid: int
    new_module_path: Optional[str]
    started_ts: float
    status: str = "spawning"          # spawning → adopted → ready | failed | rolled_back
    new_process: Optional[Process] = None
    new_pid: Optional[int] = None
    new_queue: Optional[AnyQueue] = None
    new_send_queue: Optional[AnyQueue] = None
    new_recv_queue_registered: bool = False
    error: Optional[str] = None
    failed_step: Optional[str] = None
    # Inter-thread routing — _process_guardian_messages fills adoption_q so the
    # orchestrator thread (running on _restart_executor via _reload_module_sync)
    # doesn't block the bus drain loop.
    adoption_q: "_queue_mod.Queue" = field(
        default_factory=lambda: _queue_mod.Queue(maxsize=8)
    )


def _append_meta_cgn_emission_log(msg: dict, payload: dict) -> None:
    """Append one META_CGN_SIGNAL emission event to the persistent JSONL log."""
    import json
    event = {
        "ts": float(msg.get("ts", time.time())),
        "src": str(msg.get("src", "unknown")),
        "consumer": str(payload.get("consumer", "")),
        "event_type": str(payload.get("event_type", "")),
        "intensity": float(payload.get("intensity", 1.0)),
        "domain": (str(payload["domain"])[:40] if payload.get("domain") else None),
        "reason": (str(payload["reason"])[:200] if payload.get("reason") else None),
        "schema_version": 1,
    }
    # Ensure parent dir exists (cheap, idempotent)
    _dir = os.path.dirname(_META_CGN_EMISSION_LOG_PATH)
    if _dir and not os.path.isdir(_dir):
        os.makedirs(_dir, exist_ok=True)
    with open(_META_CGN_EMISSION_LOG_PATH, "a") as f:
        f.write(json.dumps(event, separators=(",", ":")) + "\n")
