"""Microkernel — Shadow Core Swap orchestrator."""
from __future__ import annotations

import dataclasses
import glob
import json
import logging
import os
import queue
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional

from titan_hcl import bus
from titan_hcl.bus import make_msg
from titan_hcl.core import shadow_protocol as sp


logger = logging.getLogger(__name__)

# ── Constants ───────────────────────────────────────────────────────

#: Audit log — append-only one-line-JSON per swap attempt.
AUDIT_LOG_PATH = Path("data/shadow_swap_history.jsonl")

#: Active port file — atomic-rename single-int file. CLI helper reads.
ACTIVE_PORT_PATH = Path("data/active_api_port")

#: Default API port (used when active_port file missing).
DEFAULT_API_PORT = 7777



@dataclasses.dataclass(frozen=True)
class HealthCriteria:
    """Knobs for multi-criterion shadow health gate."""
    #: Minimum module count in state="running" (of ~18 total). Slack of
    #: 4 covers L3 modules that race the boot (api, observatory_writer,
    #: meta_teacher, etc.) — they sometimes report state=starting briefly.
    min_modules_running: int = 14

    #: These workers MUST be in state="running". Missing/stopped/disabled
    #: any of them = unsafe to swap (kernel can't function meaningfully).
    #: Order matches L0→L1→L2→L3 dependency direction.
    critical_modules: tuple[str, ...] = (
        "cognitive_worker", "body", "mind",  # consciousness loop (L1 Trinity + L2 engines)
        "timechain",                    # L2 substrate (audit/identity)
        "memory",                       # L2 (state durability)
        "imw",                          # L1 (single-writer for memory)
        "api",                          # L3 (the /health endpoint itself)
    )

    max_restart_count: int = 0

    max_heartbeat_age_s: float = 30.0

    #: Enable end-to-end smoke step: read a dynamic state field twice
    #: separated by smoke_interval_s; the field MUST advance. Confirms
    #: the kernel is computing, not just serving cached /health responses.
    smoke_test_enabled: bool = True

    #: Seconds between the two smoke-test reads (must be > expected
    #: minimum dynamic-state cadence; spirit.uptime advances every
    #: second so 3s gives 3-second margin).
    smoke_interval_s: float = 3.0

    smoke_field_path: str = "data.guardian.cognitive_worker.uptime"


    min_connected_bus_workers: int = 0

    max_bus_drop_rate_60s_pct: float = 100.0

    min_adopted_workers: int = 0

    shadow_db_integrity_check_enabled: bool = True


def _kill_shadow_process_tree(proc) -> None:
    """Kill the shadow's entire process group on rollback."""
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # Already dead, or wasn't a session leader — fall back to plain
        # SIGKILL on the main pid (plus any direct children we can find).
        try:
            proc.kill()
        except Exception:
            pass
    except Exception:
        # Last-resort: best-effort SIGTERM to avoid raising during rollback.
        try:
            proc.terminate()
        except Exception:
            pass


def _get_dotted(d: Any, path: str) -> Any:
    """Walk a nested dict via dotted path; return None on any miss."""
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def _fetch_state_json(port: int, timeout: float = 5.0) -> Optional[dict]:
    """GET /v4/state on the kernel; return parsed JSON or None on error."""
    import urllib.request
    url = f"http://127.0.0.1:{port}/v4/state"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read())
    except Exception:
        return None


def _check_multi_criterion_health(
    port: int, criteria: HealthCriteria,
) -> tuple[bool, dict]:
    """One-shot health check against the multi-criterion gate."""
    diag: dict[str, Any] = {
        "port": port,
        "checked_at": time.time(),
        "checks": {},
    }

    # 1. /health returns 200 (cheap pre-check; if this fails, the kernel
    # is definitely not ready and there's no point in any further check)
    import urllib.request
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=2
        ) as resp:
            health_ok = resp.status == 200
    except Exception as e:
        diag["checks"]["health_endpoint"] = {"pass": False, "error": str(e)[:200]}
        return False, diag
    diag["checks"]["health_endpoint"] = {"pass": health_ok}
    if not health_ok:
        return False, diag

    # 2-5. State endpoint gives us module roster + per-module guardian state
    state = _fetch_state_json(port)
    if state is None:
        diag["checks"]["state_endpoint"] = {"pass": False, "error": "state_fetch_failed"}
        return False, diag
    diag["checks"]["state_endpoint"] = {"pass": True}

    modules = _get_dotted(state, "data.guardian") or {}
    if not isinstance(modules, dict):
        diag["checks"]["modules_dict"] = {"pass": False, "error": "no guardian.modules"}
        return False, diag

    # 2. Min modules running
    running = [n for n, info in modules.items()
               if isinstance(info, dict) and info.get("state") == "running"]
    diag["checks"]["min_modules_running"] = {
        "pass": len(running) >= criteria.min_modules_running,
        "running_count": len(running),
        "required": criteria.min_modules_running,
        "running_names": sorted(running),
    }
    if len(running) < criteria.min_modules_running:
        return False, diag

    # 3. All critical modules running
    crit_running = [m for m in criteria.critical_modules
                    if isinstance(modules.get(m), dict)
                    and modules[m].get("state") == "running"]
    crit_missing = [m for m in criteria.critical_modules if m not in crit_running]
    diag["checks"]["critical_modules_running"] = {
        "pass": not crit_missing,
        "missing": crit_missing,
        "required": list(criteria.critical_modules),
    }
    if crit_missing:
        return False, diag

    # 4. No crash-loops in flight (restart_count above threshold for ANY module)
    crashing = [
        (n, info.get("restart_count", 0))
        for n, info in modules.items()
        if isinstance(info, dict) and int(info.get("restart_count", 0) or 0) > criteria.max_restart_count
    ]
    diag["checks"]["no_crash_loops"] = {
        "pass": not crashing,
        "modules_above_threshold": [{"name": n, "count": c} for n, c in crashing],
        "threshold": criteria.max_restart_count,
    }
    if crashing:
        return False, diag

    # 5. Heartbeats fresh on all running modules
    stale = [
        (n, float(info.get("last_heartbeat_age", -1) or -1))
        for n, info in modules.items()
        if isinstance(info, dict) and info.get("state") == "running"
        and float(info.get("last_heartbeat_age", 0) or 0) > criteria.max_heartbeat_age_s
    ]
    diag["checks"]["heartbeats_fresh"] = {
        "pass": not stale,
        "stale_modules": [{"name": n, "age_s": age} for n, age in stale],
        "max_age_s": criteria.max_heartbeat_age_s,
    }
    if stale:
        return False, diag

    # 6. bus_socket broker criteria — only checked if the gate
    # is enabled (criteria values different from disabled defaults).
    bus_diag = _check_bus_broker_criteria(state, criteria)
    if bus_diag is not None:
        diag["checks"]["bus_broker"] = bus_diag
        if not bus_diag.get("pass", False):
            return False, diag

    adopted_diag = _check_adopted_workers_criteria(state, criteria)
    if adopted_diag is not None:
        diag["checks"]["adopted_workers"] = adopted_diag
        if not adopted_diag.get("pass", False):
            return False, diag

    db_integrity_diag = _check_shadow_db_integrity(port, criteria)
    if db_integrity_diag is not None:
        diag["checks"]["shadow_db_integrity"] = db_integrity_diag
        if not db_integrity_diag.get("pass", False):
            return False, diag

    diag["all_pre_smoke_passed"] = True
    return True, diag


def _check_shadow_db_integrity(
    shadow_port: int, criteria: HealthCriteria,
) -> Optional[dict]:
    """Layer 2 — verify shadow's SQLite DBs are not malformed."""
    if not getattr(criteria, "shadow_db_integrity_check_enabled", True):
        return None

    import sqlite3
    from pathlib import Path
    from . import shadow_data_dir as sdd

    project_root = Path(__file__).resolve().parents[2]
    shadow_dir = sdd.shadow_data_dir_for_port(shadow_port, root=project_root)
    if not shadow_dir.exists():
        return {
            "pass": False,
            "error": f"shadow_dir_missing: {shadow_dir}",
            "note": "shadow data dir not found; cannot verify DB integrity",
        }

    db_files: list[Path] = []
    for f in sorted(shadow_dir.glob("*.db")):
        if f.is_file():
            db_files.append(f)
    tc_index = shadow_dir / "timechain" / "index.db"
    if tc_index.exists() and tc_index.is_file():
        db_files.append(tc_index)

    if not db_files:
        # No DBs to check — pass silently (e.g., empty shadow dir during tests)
        return {"pass": True, "checked_count": 0, "note": "no SQLite DBs found"}

    failed: list[dict] = []
    checked: list[str] = []
    for db_path in db_files:
        rel = db_path.relative_to(shadow_dir).as_posix()
        try:
            conn = sqlite3.connect(
                f"file:{db_path}?mode=ro", uri=True, timeout=5.0,
            )
            try:
                result = conn.execute("PRAGMA quick_check").fetchall()
            finally:
                conn.close()
            if result == [("ok",)]:
                checked.append(rel)
            else:
                failed.append({
                    "name": rel,
                    "result": [str(r)[:200] for r in result[:3]],
                })
        except Exception as e:
            failed.append({"name": rel, "error": str(e)[:200]})

    return {
        "pass": not failed,
        "checked_count": len(checked),
        "failed_count": len(failed),
        "failed": failed,
        "shadow_dir": str(shadow_dir),
    }


def _check_adopted_workers_criteria(state: dict,
                                    criteria: HealthCriteria) -> Optional[dict]:
    """verify expected count of workers were adopted by shadow."""
    if criteria.min_adopted_workers <= 0:
        return None
    guardian_status = _get_dotted(state, "data.guardian")
    if not isinstance(guardian_status, dict):
        return {
            "pass": False,
            "error": "guardian_status_absent",
            "note": "criteria gate active but /v4/state.guardian missing",
        }
    adopted_modules = sorted(
        name for name, info in guardian_status.items()
        if isinstance(info, dict) and info.get("adopted") is True
    )
    return {
        "pass": len(adopted_modules) >= criteria.min_adopted_workers,
        "adopted_count": len(adopted_modules),
        "min_required": criteria.min_adopted_workers,
        "adopted_modules": adopted_modules,
    }


def _check_bus_broker_criteria(state: dict, criteria: HealthCriteria) -> Optional[dict]:
    """verify the kernel's bus_socket broker (if any) is healthy."""
    gate_active = (criteria.min_connected_bus_workers > 0
                   or criteria.max_bus_drop_rate_60s_pct < 100.0)
    if not gate_active:
        return None
    broker_stats = _get_dotted(state, "data.bus_broker")
    if not isinstance(broker_stats, dict):
        # Gate active but no broker on this kernel — that's a config mismatch
        return {
            "pass": False,
            "error": "bus_broker_stats_absent",
            "note": "criteria gate active but kernel reports no broker — flag mismatch?",
        }
    sub_count = int(broker_stats.get("subscriber_count", 0) or 0)
    subs = broker_stats.get("subscribers") or []
    # Drop-rate computation: max across subscribers (worst case)
    worst_drop_rate = 0.0
    worst_sub = None
    for s in subs:
        if not isinstance(s, dict):
            continue
        recv = max(int(s.get("recv_count_60s", 0) or 0), 1)
        drops = int(s.get("drop_count_60s", 0) or 0)
        rate = (drops / recv) * 100.0
        if rate > worst_drop_rate:
            worst_drop_rate = rate
            worst_sub = s.get("name", "?")
    return {
        "pass": (sub_count >= criteria.min_connected_bus_workers
                 and worst_drop_rate <= criteria.max_bus_drop_rate_60s_pct),
        "subscriber_count": sub_count,
        "min_required": criteria.min_connected_bus_workers,
        "worst_drop_rate_pct": worst_drop_rate,
        "max_allowed_pct": criteria.max_bus_drop_rate_60s_pct,
        "worst_subscriber": worst_sub,
    }


def _check_smoke_advancing(
    port: int, criteria: HealthCriteria,
) -> tuple[bool, dict]:
    """End-to-end smoke: sample a dynamic field twice; require monotonic advance."""
    sample1 = _fetch_state_json(port)
    v1 = _get_dotted(sample1, criteria.smoke_field_path) if sample1 else None
    time.sleep(criteria.smoke_interval_s)
    sample2 = _fetch_state_json(port)
    v2 = _get_dotted(sample2, criteria.smoke_field_path) if sample2 else None

    diag = {
        "field": criteria.smoke_field_path,
        "interval_s": criteria.smoke_interval_s,
        "sample1": v1,
        "sample2": v2,
    }

    if v1 is None or v2 is None:
        diag["pass"] = False
        diag["error"] = "field_unreadable"
        return False, diag

    try:
        advanced = float(v2) > float(v1)
    except (TypeError, ValueError):
        diag["pass"] = False
        diag["error"] = "field_not_numeric"
        return False, diag

    diag["pass"] = advanced
    if not advanced:
        diag["error"] = "field_did_not_advance"
    return advanced, diag


# ── Result envelope ─────────────────────────────────────────────────

class SwapResult:
    """Mutable result accumulator for the orchestrator phases."""

    def __init__(self, event_id: str, reason: str):
        self.event_id = event_id
        self.reason = reason
        self.phase = "preflight"
        self.outcome = "in_progress"  # "ok" | "deferred" | "rollback" | "error"
        self.failure_reason: Optional[str] = None
        self.started_at = time.time()
        self.gap_seconds: float = 0.0
        self.blockers_waited_on: list[dict] = []
        self.hibernate_acks: list[dict] = []
        self.shadow_port: Optional[int] = None
        self.kernel_version_to: Optional[str] = None
        self.audit: list[dict] = []

    def event(self, msg: str, **kw) -> None:
        entry = {"ts": time.time(), "phase": self.phase, "msg": msg, **kw}
        self.audit.append(entry)
        logger.info("[shadow_swap] phase=%s %s %s", self.phase, msg, kw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "reason": self.reason,
            "phase": self.phase,
            "outcome": self.outcome,
            "failure_reason": self.failure_reason,
            "started_at": self.started_at,
            "elapsed_seconds": time.time() - self.started_at,
            "gap_seconds": self.gap_seconds,
            "blockers_waited_on": self.blockers_waited_on,
            "hibernate_acks": self.hibernate_acks,
            "shadow_port": self.shadow_port,
            "kernel_version_to": self.kernel_version_to,
            "audit_events": len(self.audit),
        }



#: Default expected swap window — orchestrator publishes one full window
#: of "expected" rather than rolling. Overrides via SHADOW_SWAP_LOCK_TTL_S.
SHADOW_SWAP_LOCK_DEFAULT_TTL_S = 90.0
#: Heartbeat cadence for the lockfile while swap is in flight.
SHADOW_SWAP_LOCK_HEARTBEAT_S = 10.0


def _restart_lock_path(titan_id: str) -> Path:
    """"""
    n = "".join(ch for ch in titan_id.lower() if ch.isdigit()) or "1"
    return Path(f"/tmp/titan{n}_restart.lock")


def _kernel_titan_id(kernel: Any) -> str:
    """"""
    val = getattr(kernel, "titan_id", None)
    if isinstance(val, str) and val:
        return val
    val = os.environ.get("TITAN_KERNEL_TITAN_ID") or os.environ.get("TITAN_ID")
    return val or "T1"


def write_swap_lock(
    titan_id: str,
    swap_id: str,
    *,
    ttl_s: float = SHADOW_SWAP_LOCK_DEFAULT_TTL_S,
) -> Path:
    """Atomic-rename write of the shadow-swap lockfile. Returns path."""
    path = _restart_lock_path(titan_id)
    now = time.time()
    payload = {
        "pid": os.getpid(),
        "swap_id": swap_id,
        "started_at": now,
        "expected_end_at": now + ttl_s,
        "heartbeat_at": now,
        "writer": "shadow_orchestrator",
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)
    return path


def heartbeat_swap_lock(path: Path) -> None:
    """Refresh `heartbeat_at` (and slide `expected_end_at`) atomically."""
    try:
        text = path.read_text()
        body = json.loads(text)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return
    now = time.time()
    body["heartbeat_at"] = now
    body["expected_end_at"] = now + SHADOW_SWAP_LOCK_DEFAULT_TTL_S
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(body))
        tmp.replace(path)
    except OSError:
        pass


def remove_swap_lock(path: Path) -> None:
    """Delete the lockfile (best-effort; missing file is fine)."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass


class _SwapLockHeartbeat:
    """Background thread that calls `heartbeat_swap_lock` at SHADOW_SWAP_LOCK_HEARTBEAT_S cadence. Call `stop()` from
    the swap finally-block to terminate.
    """

    def __init__(self, path: Path):
        self.path = path
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="shadow-swap-lock-heartbeat", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self, *, remove: bool = True) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if remove:
            remove_swap_lock(self.path)

    def _run(self) -> None:
        while not self._stop.wait(SHADOW_SWAP_LOCK_HEARTBEAT_S):
            heartbeat_swap_lock(self.path)



SHADOW_SWAP_DISK_SAFETY_MARGIN_BYTES = 2 * 1024 * 1024 * 1024


def _compute_real_copy_bytes(data_dir: Path,
                              recency_threshold_s: int = 300) -> int:
    """Sum sizes of files that hardlink-break will real-copy."""
    total = 0
    if not data_dir.is_dir():
        return 0
    cutoff = time.time() - recency_threshold_s
    for f in data_dir.iterdir():
        if not f.is_file():
            continue
        try:
            st = f.stat()
            if st.st_mtime < cutoff:
                continue  # immutable archive — won't be real-copied
            total += st.st_size
        except OSError:
            pass
    return total


def preflight_disk_check(data_dir: Path) -> Optional[dict[str, Any]]:
    """Verify the swap has enough disk to run."""
    try:
        free_bytes = shutil.disk_usage(str(data_dir)).free
    except OSError as e:
        # If we can't even stat the filesystem, refuse — fail safe.
        return {
            "outcome": "refused",
            "phase": "preflight",
            "failure_reason": "preflight_disk_stat_failed",
            "detail": f"disk_usage({data_dir}) failed: {e!r}",
        }
    real_copy_bytes = _compute_real_copy_bytes(data_dir)
    required_bytes = real_copy_bytes + SHADOW_SWAP_DISK_SAFETY_MARGIN_BYTES
    if free_bytes >= required_bytes:
        return None
    gb = lambda b: round(b / (1024 ** 3), 2)
    return {
        "outcome": "refused",
        "phase": "preflight",
        "failure_reason": "insufficient_disk",
        "detail": (
            f"shadow_swap requires {gb(required_bytes)} GB free "
            f"({gb(real_copy_bytes)} GB real-copy + "
            f"{gb(SHADOW_SWAP_DISK_SAFETY_MARGIN_BYTES)} GB safety margin); "
            f"only {gb(free_bytes)} GB available on {data_dir}. "
            f"Free disk and retry. See "
            f"BUG-SHADOW-SWAP-NO-PRE-FLIGHT-DISK-CHECK-20260504."
        ),
        "real_copy_bytes": real_copy_bytes,
        "required_bytes": required_bytes,
        "free_bytes": free_bytes,
        "safety_margin_bytes": SHADOW_SWAP_DISK_SAFETY_MARGIN_BYTES,
    }


# ── Active-port file helpers ────────────────────────────────────────

def read_active_port() -> int:
    """Return the API port currently serving traffic (default 7777)."""
    try:
        return int(ACTIVE_PORT_PATH.read_text().strip())
    except (FileNotFoundError, ValueError):
        return DEFAULT_API_PORT


def write_active_port(port: int) -> None:
    """Atomic-rename write of single-int port number."""
    ACTIVE_PORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = ACTIVE_PORT_PATH.with_suffix(".tmp")
    tmp.write_text(str(int(port)))
    tmp.replace(ACTIVE_PORT_PATH)


def pick_shadow_port(current: int) -> int:
    """Return the OTHER ping-pong port. Validates current ∈ {7777, 7779}."""
    a, b = sp.PING_PONG_PORTS
    if current == a:
        return b
    if current == b:
        return a
    # If config has overridden current to something custom, fall back to b.
    return b


# ── Audit log ───────────────────────────────────────────────────────

def append_audit(result: SwapResult) -> None:
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(result.to_dict())
    with AUDIT_LOG_PATH.open("a") as f:
        f.write(line + "\n")


# ── Bus helpers (subscribe + drain) ─────────────────────────────────

def _subscribe_temp(bus_obj, name: str = "shadow_swap"):
    """Subscribe a temporary 'shadow_swap' module to the bus."""
    return bus_obj.subscribe(name)


def _drain_messages(q, msg_types: set[str], timeout: float,
                    kernel=None) -> list[dict]:
    """Collect messages of specified types within timeout (seconds)."""
    deadline = time.monotonic() + timeout
    out = []
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        # Drive Guardian's drain so worker messages reach the bus → subscriber.
        if kernel is not None and getattr(kernel, "guardian", None) is not None:
            try:
                kernel.guardian.drain_send_queues()
            except Exception:
                pass
        try:
            msg = q.get(timeout=min(0.2, remaining))
        except queue.Empty:
            continue
        if msg.get("type") in msg_types:
            out.append(msg)
    return out



def _phase_readiness_wait(
    bus_obj,
    inbox,
    result: SwapResult,
    *,
    grace: float = sp.READINESS_GRACE_SECONDS,
    kernel=None,
) -> bool:
    """Poll workers for readiness. Return True if all-clear, False if deferred."""
    result.phase = "readiness_wait"
    deadline = time.monotonic() + grace
    last_pending_emit = 0.0

    while time.monotonic() < deadline:
        # Publish a new readiness query
        bus_obj.publish(make_msg(
            bus.UPGRADE_READINESS_QUERY,
            src="shadow_swap", dst="all",
            payload={"event_id": result.event_id},
        ))

        # Wait for reports for one poll interval
        reports = _drain_messages(
            inbox, {bus.UPGRADE_READINESS_REPORT},
            timeout=sp.READINESS_REPORT_TIMEOUT,
            kernel=kernel,
        )

        # Aggregate blockers across all responding workers
        all_hard: list[dict] = []
        all_soft: list[dict] = []
        any_not_ready = False
        responders = set()
        for r in reports:
            payload = r.get("payload", {})
            responders.add(payload.get("src", r.get("src", "?")))
            if not payload.get("ready", False):
                any_not_ready = True
            for b in payload.get("hard", []):
                all_hard.append({**b, "from": payload.get("src", "?")})
            for b in payload.get("soft", []):
                all_soft.append({**b, "from": payload.get("src", "?")})

        if not any_not_ready and responders:
            result.event("readiness_clear",
                         responders=sorted(responders))
            return True

        # Periodic PENDING broadcast (Maker UX + spirit re-thought-cb)
        now = time.monotonic()
        if now - last_pending_emit >= sp.READINESS_PENDING_NOTIFY_INTERVAL:
            last_pending_emit = now
            bus_obj.publish(make_msg(
                bus.SYSTEM_UPGRADE_PENDING,
                src="shadow_swap", dst="all",
                payload={
                    "event_id": result.event_id,
                    "elapsed_seconds": time.time() - result.started_at,
                    "grace_seconds": grace,
                    "blockers": all_hard + all_soft,
                },
            ))
            result.event("pending_emit",
                         hard=len(all_hard), soft=len(all_soft))

        # Brief tick before next query
        time.sleep(sp.READINESS_POLL_INTERVAL)

    # Grace exceeded — defer
    result.outcome = "deferred"
    result.failure_reason = "readiness_grace_exceeded"
    result.blockers_waited_on = all_hard + all_soft
    bus_obj.publish(make_msg(
        bus.SYSTEM_UPGRADE_PENDING_DEFERRED,
        src="shadow_swap", dst="all",
        payload={
            "event_id": result.event_id,
            "blockers": all_hard + all_soft,
            "elapsed_seconds": time.time() - result.started_at,
        },
    ))
    result.event("readiness_deferred",
                 blockers_total=len(all_hard) + len(all_soft))
    return False



def _phase_hibernate(
    bus_obj,
    inbox,
    result: SwapResult,
    *,
    expected_workers: list[str],
    kernel=None,
) -> bool:
    """Broadcast HIBERNATE; collect ACKs per-layer."""
    result.phase = "hibernate"

    # SYSTEM_UPGRADE_STARTING — last call for self-thoughts
    bus_obj.publish(make_msg(
        bus.SYSTEM_UPGRADE_STARTING,
        src="shadow_swap", dst="all",
        payload={"event_id": result.event_id},
    ))

    bus_obj.publish(make_msg(
        bus.BUS_HANDOFF,
        src="kernel", dst="all",
        payload={
            "event_id": result.event_id,
            "reason": "shadow_swap",
            "expected_downtime_ms": 500,
        },
    ))

    for worker_name in expected_workers:
        bus_obj.publish(make_msg(
            bus.HIBERNATE,
            src="shadow_swap", dst=worker_name,
            payload={"event_id": result.event_id},
        ))

    spawn_expected: set[str] = set()
    fork_expected: set[str] = set()
    if kernel is not None and getattr(kernel, "guardian", None) is not None:
        modules = getattr(kernel.guardian, "_modules", {}) or {}
        for name in expected_workers:
            info = modules.get(name)
            if info is None:
                continue
            method = getattr(info.spec, "start_method", "fork")
            if method == "spawn":
                spawn_expected.add(name)
            else:
                fork_expected.add(name)

    # Collect ACKs — wait the longest per-layer timeout (L3=30s).
    # Drain BOTH HIBERNATE_ACK (fork-mode) and BUS_HANDOFF_ACK (spawn-mode).
    max_timeout = max(sp.HIBERNATE_ACK_TIMEOUT_BY_LAYER.values())
    acks = _drain_messages(
        inbox, {bus.HIBERNATE_ACK, bus.BUS_HANDOFF_ACK},
        timeout=max_timeout, kernel=kernel,
    )

    result.hibernate_acks = [a.get("payload", {}) for a in acks]
    hibernate_ackers: set[str] = set()
    handoff_ackers: set[str] = set()
    for a in acks:
        atype = a.get("type")
        src = a.get("src") or a.get("payload", {}).get("src")
        if not src:
            continue
        if atype == bus.HIBERNATE_ACK:
            hibernate_ackers.add(src)
        elif atype == bus.BUS_HANDOFF_ACK:
            handoff_ackers.add(src)
    fork_missing = fork_expected - hibernate_ackers
    spawn_missing = spawn_expected - handoff_ackers
    missing = fork_missing | spawn_missing  # combined for logging
    all_ackers = hibernate_ackers | handoff_ackers

    result.event(
        "hibernate_acks_collected",
        acked=sorted(all_ackers),
        hibernate_acked=sorted(hibernate_ackers),
        handoff_acked=sorted(handoff_ackers),
        missing=sorted(missing),
        fork_missing=sorted(fork_missing),
        spawn_missing=sorted(spawn_missing),
    )

    if kernel is not None and getattr(kernel, "guardian", None) is not None:
        try:
            kernel.guardian.pause()
            result.event("guardian_paused",
                         note="monitor_tick muted; no auto-restart during shadow boot")
        except Exception as e:
            logger.warning("[shadow_swap] guardian.pause failed: %s", e)

        if fork_missing:
            killed = []
            for name in sorted(fork_missing):
                try:
                    if kernel.guardian.fast_kill(name):
                        killed.append(name)
                except Exception as e:
                    logger.warning(
                        "[shadow_swap] fast_kill('%s') failed: %s", name, e)
            if killed:
                result.event("stragglers_killed",
                             modules=killed,
                             mode="fork",
                             note="post-HIBERNATE fork-mode non-ackers SIGTERM'd to release locks")
        if spawn_missing:
            result.event(
                "spawn_handoff_ack_missing",
                modules=sorted(spawn_missing),
                note="spawn-mode workers expected to ack BUS_HANDOFF — adoption may fail "
                     "for these; not killing (they may still be alive)",
            )

    if len(missing) > len(expected_workers) // 2:
        result.outcome = "rollback"
        result.failure_reason = f"too_many_workers_missing_ack:{sorted(missing)}"
        bus_obj.publish(make_msg(
            bus.HIBERNATE_CANCEL,
            src="shadow_swap", dst="all",
            payload={"event_id": result.event_id, "reason": "ack_timeout"},
        ))
        return False
    return True



def _wait_for_health(
    port: int, timeout: float,
    criteria: Optional[HealthCriteria] = None,
) -> tuple[bool, dict]:
    """Poll multi-criterion health gate until pass or timeout."""
    if criteria is None:
        criteria = HealthCriteria()

    deadline = time.monotonic() + timeout
    last_diag: dict = {"never_polled": True}

    while time.monotonic() < deadline:
        passed, last_diag = _check_multi_criterion_health(port, criteria)
        if passed:
            # Optional smoke step — last gate before declaring healthy.
            if criteria.smoke_test_enabled:
                smoke_ok, smoke_diag = _check_smoke_advancing(port, criteria)
                last_diag["checks"]["smoke_advancing"] = smoke_diag
                if smoke_ok:
                    return True, last_diag
                # Smoke failed → don't return success; keep polling within
                # the outer timeout. The kernel may need a few more seconds
                # for dynamic state to start advancing.
            else:
                return True, last_diag
        time.sleep(1.0)

    return False, last_diag


# ── (Microkernel v2) — Adoption wait ────────────────────


def _phase_b2_1_wait_adoption(
    kernel,
    expected_workers: list[str],
    shadow_port: int,
    result: SwapResult,
    *,
    timeout: float = 15.0,
) -> bool:
    """Wait for spawn-mode workers to be adopted by shadow's Guardian."""
    result.phase = "b2_1_wait_adoption"
    spawn_expected: set[str] = set()
    spawn_critical: set[str] = set()
    spawn_optional: set[str] = set()
    spawn_skipped_not_running: list[str] = []
    if kernel is not None and getattr(kernel, "guardian", None) is not None:
        modules = getattr(kernel.guardian, "_modules", {}) or {}
        for name in expected_workers:
            info = modules.get(name)
            if info is None:
                continue
            if getattr(info.spec, "start_method", "fork") != "spawn":
                continue
            if info.pid is None:
                spawn_skipped_not_running.append(name)
                continue
            spawn_expected.add(name)
            if getattr(info.spec, "b2_1_swap_critical", True):
                spawn_critical.add(name)
            else:
                spawn_optional.add(name)
    if spawn_skipped_not_running:
        result.event(
            "b2_1_skipped_not_running_spawn_workers",
            modules=sorted(spawn_skipped_not_running),
            note="spawn-mode workers with pid=None (autostart=False or never started) "
                 "excluded from adoption expectation — nothing to adopt",
        )
    if not spawn_expected:
        result.event(
            "b2_1_no_spawn_mode_workers",
            note="adoption phase no-op (no spawn-mode workers in ModuleSpec set)",
        )
        return True
    result.event(
        "b2_1_adoption_classification",
        critical=sorted(spawn_critical),
        optional=sorted(spawn_optional),
        note="M5: swap declares success when all CRITICAL spawn workers adopt; "
             "OPTIONAL workers nice-to-adopt — orphans self-SIGTERM via "
             "supervision daemon bus-as-supervision check (~30s)",
    )

    deadline = time.time() + timeout
    last_seen: set[str] = set()
    while time.time() < deadline:
        state = _fetch_state_json(shadow_port)
        if state is not None:
            guardian = _get_dotted(state, "data.guardian") or {}
            if isinstance(guardian, dict):
                last_seen = {
                    name for name, info in guardian.items()
                    if isinstance(info, dict) and info.get("adopted") is True
                }
                if spawn_critical.issubset(last_seen):
                    optional_missing = sorted(spawn_optional - last_seen)
                    if optional_missing:
                        result.event(
                            "b2_1_optional_workers_orphan",
                            modules=optional_missing,
                            note="non-critical spawn workers didn't adopt — they will "
                                 "self-SIGTERM via bus-as-supervision; shadow Guardian "
                                 "respawns them fresh post-swap",
                        )
                    result.event(
                        "b2_1_adoption_acks_collected",
                        adopted=sorted(last_seen),
                        expected=sorted(spawn_expected),
                        critical_adopted=sorted(spawn_critical & last_seen),
                        optional_adopted=sorted(spawn_optional & last_seen),
                    )
                    return True
        time.sleep(0.2)

    result.event(
        "b2_1_adoption_timeout",
        timeout_s=timeout,
        adopted=sorted(last_seen),
        expected=sorted(spawn_expected),
        missing=sorted(spawn_expected - last_seen),
        critical_missing=sorted(spawn_critical - last_seen),
        optional_missing=sorted(spawn_optional - last_seen),
        note="M5: failure means at least one CRITICAL worker didn't adopt",
    )
    return False


def _revive_guardian_after_unwind(kernel, result: SwapResult) -> None:
    """"""
    if kernel is None or getattr(kernel, "guardian", None) is None:
        return
    g = kernel.guardian
    try:
        with kernel._shadow_swap_lock:
            kernel._shadow_swap_active = None
        kernel._shadow_swap_done_event.set()
    except AttributeError:
        # Legacy kernel without swap-completion machinery — proceed anyway
        pass
    try:
        g.resume()
        g.start_all()
        result.event("guardian_revived",
                     note="resume + start_all after unwind")
    except Exception as e:  # noqa: BLE001
        result.event("guardian_revive_failed", error=str(e),
                     severity="CRITICAL — Titan may be dark; manual restart needed")
        logger.exception("[shadow_swap] guardian revive failed: %s", e)


def _unwind_b2_1_handoff(
    kernel, bus_obj, result: SwapResult, *, reason: str,
) -> None:
    """Publish BUS_HANDOFF_CANCELED so spawn-mode workers re-arm PDEATHSIG."""
    if not getattr(bus_obj, "has_socket_broker", False):
        return
    bus_obj.publish(make_msg(
        bus.BUS_HANDOFF_CANCELED,
        src="kernel", dst="all",
        payload={"event_id": result.event_id, "reason": reason},
    ))
    result.event("b2_1_handoff_canceled", reason=reason)


def _phase_shadow_boot(
    kernel,
    result: SwapResult,
    *,
    snapshot_path: str,
    b2_1_active: bool = False,
) -> Optional[subprocess.Popen]:
    """Spawn shadow kernel; return the Popen handle on success, None on fail."""
    result.phase = "shadow_boot"

    current_port = read_active_port()
    shadow_port = pick_shadow_port(current_port)
    result.shadow_port = shadow_port

    # Build command. We invoke titan_hcl.py directly via the same Python.
    project_root = Path(__file__).resolve().parents[2]
    cmd = [
        "python", "-u",
        str(project_root / "scripts" / "titan_hcl.py"),
        "--server",
        "--shadow-port", str(shadow_port),
        "--restore-from", snapshot_path,
    ]

    log_path = Path("/tmp") / f"titan_shadow_{shadow_port}.log"
    log_fp = log_path.open("a")
    log_fp.write(f"\n=== Shadow boot at {time.time()} (event_id={result.event_id}) ===\n")
    log_fp.flush()

    from titan_hcl.core import shadow_data_dir as sdd
    shadow_data = sdd.shadow_data_dir_for_port(shadow_port, root=project_root)
    sdd.cleanup_shadow_dir(shadow_data)  # ensure fresh state on retry

    canonical_data = project_root / "data"
    canonical_broken = sdd.break_canonical_db_hardlinks(canonical_data)
    if canonical_broken:
        result.event(
            "canonical_db_hardlinks_broken",
            count=canonical_broken,
            note="pre-cp Layer 3: decoupled canonical DBs from data.OLD inode chain")

    copied, method = sdd.copy_data_dir(project_root / "data", shadow_data)
    if not copied:
        result.outcome = "rollback"
        result.failure_reason = f"shadow_data_dir_copy_failed:{method}"
        result.event("shadow_data_copy_failed", reason=method)
        return None
    result.event("shadow_data_copy_ok",
                 shadow_dir=str(shadow_data), method=method)

    env = os.environ.copy()
    env["OPENROUTER_API_KEY"] = ""
    env["TITAN_API_PORT"] = str(shadow_port)
    env["TITAN_DATA_DIR"] = str(shadow_data)
    if b2_1_active:
        # Tell shadow's Guardian.start_all() to skip spawn-mode workers
        # — they'll be adopted via BUS_WORKER_ADOPT_REQUEST instead.
        env["TITAN_B2_1_ADOPTION_PENDING"] = "1"

    try:
        proc = subprocess.Popen(
            cmd, stdout=log_fp, stderr=subprocess.STDOUT,
            cwd=str(project_root), env=env,
            start_new_session=True,
        )
    except Exception as e:
        result.outcome = "rollback"
        result.failure_reason = f"shadow_spawn_failed:{e}"
        sdd.cleanup_shadow_dir(shadow_data)
        return None

    result.event("shadow_spawned", pid=proc.pid, port=shadow_port,
                 log=str(log_path))

    api_separated = (
        kernel._config.get("microkernel", {})
        .get("api_process_separation_enabled", False)
    )
    b2_1_critical = (("cognitive_worker", "imw", "api") if api_separated
                     else ("cognitive_worker", "imw"))
    health_criteria = (
        HealthCriteria(
            min_modules_running=3,
            critical_modules=b2_1_critical,
        )
        if b2_1_active else
        None  # default = strict pre- gate
    )
    passed, diag = _wait_for_health(
        shadow_port, sp.SHADOW_BOOT_TIMEOUT, criteria=health_criteria,
    )
    if not passed:
        result.outcome = "rollback"
        result.failure_reason = "shadow_health_multi_criterion_failed"
        result.event("shadow_health_failed", diagnosis=diag)
        _kill_shadow_process_tree(proc)
        return None

    result.event("shadow_health_ok", port=shadow_port, diagnosis=diag)
    return proc



def _phase_nginx_swap(
    result: SwapResult,
    *,
    old_port: int,
    new_port: int,
) -> bool:
    """Update nginx upstream + reload. Best-effort: failure surfaces but doesn't auto-revert (orchestrator caller
    decides rollback).
    """
    result.phase = "nginx_swap"

    project_root = Path(__file__).resolve().parents[2]
    helper = project_root / "scripts" / "nginx_swap_upstream.sh"
    if not helper.exists():
        result.event("nginx_helper_missing", helper=str(helper))
        write_active_port(new_port)  # reflect the intended state anyway
        return True

    try:
        completed = subprocess.run(
            ["sudo", "-n", str(helper), str(old_port), str(new_port)],
            capture_output=True, text=True, timeout=30,
        )
    except Exception as e:
        result.outcome = "rollback"
        result.failure_reason = f"nginx_helper_exception:{e}"
        return False

    if completed.returncode != 0:
        result.outcome = "rollback"
        result.failure_reason = f"nginx_helper_rc={completed.returncode}:{completed.stderr[:200]}"
        return False

    write_active_port(new_port)
    result.event("nginx_swapped", old=old_port, new=new_port)
    return True


# ──: Shutdown old kernel ────────────────────────────────────

def _phase_shutdown_old(
    kernel,
    result: SwapResult,
) -> None:
    """SIGTERM old kernel + workers; SIGKILL stragglers after 30s."""
    result.phase = "shutdown_old"
    if kernel is not None and getattr(kernel, "guardian", None) is not None:
        try:
            kernel.guardian.stop_all(reason="shadow_swap_complete")
        except Exception as e:
            result.event("shutdown_workers_partial", error=str(e))

    # Don't actually os._exit ourselves — let the host script
    # (or systemd supervisor) handle final exit. Just signal complete.
    result.event("shutdown_signaled")


# ── Top-level orchestrator ──────────────────────────────────────────

def orchestrate_shadow_swap(
    kernel,
    *,
    reason: str = "manual",
    grace: float = sp.READINESS_GRACE_SECONDS,
    event_id: str = "",
    b2_1_forced: bool = False,
    b2_1_adoption_timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Run the full shadow swap protocol."""
    if not event_id:
        event_id = sp.new_event_id()
    result = SwapResult(event_id=event_id, reason=reason)

    # Live-progress callback — kernel updates the shared dict so
    # /maker/upgrade-status reads can see in-flight state.
    def _publish_progress():
        try:
            with getattr(kernel, "_shadow_swap_lock", threading.Lock()):
                if hasattr(kernel, "_shadow_swap_progress"):
                    kernel._shadow_swap_progress[event_id] = result.to_dict()
        except Exception:
            pass

    # Wrap result.event so each phase-emit also publishes progress.
    _orig_event = result.event
    def _event_with_progress(msg, **kw):
        _orig_event(msg, **kw)
        _publish_progress()
    result.event = _event_with_progress  # type: ignore[method-assign]
    _publish_progress()  # initial preflight state

    bus_obj = kernel.bus
    inbox = _subscribe_temp(bus_obj, name="shadow_swap")

    swap_lock_path = write_swap_lock(_kernel_titan_id(kernel), event_id)
    swap_lock_hb = _SwapLockHeartbeat(swap_lock_path)
    swap_lock_hb.start()

    try:
        result.event("preflight_begin")

        _data_dir = Path(__file__).resolve().parents[2] / "data"
        _disk_reject = preflight_disk_check(_data_dir)
        if _disk_reject is not None:
            result.outcome = _disk_reject["outcome"]
            result.phase = _disk_reject["phase"]
            result.failure_reason = _disk_reject["failure_reason"]
            result.event(
                "preflight_disk_refused",
                detail=_disk_reject["detail"],
                real_copy_bytes=_disk_reject["real_copy_bytes"],
                required_bytes=_disk_reject["required_bytes"],
                free_bytes=_disk_reject["free_bytes"],
            )
            logger.warning(
                "[shadow_swap] preflight REFUSED: %s",
                _disk_reject["detail"],
            )
            return result.to_dict()

        bus_obj.publish(make_msg(
            bus.SYSTEM_UPGRADE_QUEUED,
            src="shadow_swap", dst="all",
            payload={"event_id": event_id, "reason": reason},
        ))

        # Snapshot the kernel runtime (paired with hibernate_runtime call)
        # — we hibernate AFTER readiness wait, so the snapshot is fresh
        # at that point. But we collect expected workers now.
        expected_workers: list[str] = []
        if kernel.guardian is not None:
            expected_workers = sorted(getattr(kernel.guardian, "_modules", {}).keys())
        result.event("preflight_done", expected_workers=len(expected_workers))

        ready = _phase_readiness_wait(bus_obj, inbox, result,
                                      grace=grace, kernel=kernel)
        if not ready:
            return result.to_dict()  # deferred — outcome already set

        snapshot_path = kernel.hibernate_runtime(event_id)
        ok = _phase_hibernate(bus_obj, inbox, result,
                              expected_workers=expected_workers,
                              kernel=kernel)
        if not ok:
            _revive_guardian_after_unwind(kernel, result)
            return result.to_dict()  # rollback — outcome already set

        b2_1_active = getattr(bus_obj, "has_socket_broker", False) or b2_1_forced
        shadow_proc = _phase_shadow_boot(
            kernel, result, snapshot_path=snapshot_path,
            b2_1_active=b2_1_active,
        )
        if shadow_proc is None:
            # Rollback — restore old kernel
            bus_obj.publish(make_msg(
                bus.HIBERNATE_CANCEL,
                src="shadow_swap", dst="all",
                payload={"event_id": event_id, "reason": "shadow_boot_failed"},
            ))
            _unwind_b2_1_handoff(kernel, bus_obj, result, reason="shadow_boot_failed")
            _revive_guardian_after_unwind(kernel, result)
            return result.to_dict()

        if b2_1_active:
            old_broker = getattr(bus_obj, "_broker", None)
            if old_broker is not None and hasattr(old_broker, "disconnect_subscribers"):
                spawn_names = [
                    name for name in expected_workers
                    if (info := getattr(kernel.guardian, "_modules", {}).get(name))
                    and getattr(info.spec, "start_method", "fork") == "spawn"
                ]
                if spawn_names:
                    purged = old_broker.disconnect_subscribers(
                        spawn_names, reason="b2_1_handoff",
                    )
                    result.event(
                        "b2_1_workers_disconnected",
                        purged=sorted(purged),
                        target=sorted(spawn_names),
                    )

            adopted_ok = _phase_b2_1_wait_adoption(
                kernel, expected_workers, result.shadow_port, result,
                timeout=b2_1_adoption_timeout_s,
            )
            if not adopted_ok:
                # Adoption failed — kill shadow + unwind so old kernel resumes
                # (with spawn-mode workers re-arming PDEATHSIG via _unwind helper).
                result.outcome = "rollback"
                result.failure_reason = "b2_1_adoption_timeout"
                _kill_shadow_process_tree(shadow_proc)
                bus_obj.publish(make_msg(
                    bus.HIBERNATE_CANCEL,
                    src="shadow_swap", dst="all",
                    payload={"event_id": event_id,
                             "reason": "b2_1_adoption_timeout"},
                ))
                _unwind_b2_1_handoff(kernel, bus_obj, result,
                                     reason="b2_1_adoption_timeout")
                _revive_guardian_after_unwind(kernel, result)
                return result.to_dict()

        result.phase = "pre_swap_recheck"
        api_separated_recheck = (
            kernel._config.get("microkernel", {})
            .get("api_process_separation_enabled", False)
        )
        recheck_critical = (  # "spirit" → "cognitive_worker"
            ("cognitive_worker", "imw", "api") if api_separated_recheck
            else ("cognitive_worker", "imw")
        )
        recheck_criteria = (
            HealthCriteria(
                min_modules_running=3,
                critical_modules=recheck_critical,
                max_heartbeat_age_s=120.0,
                smoke_test_enabled=False,  # already verified at shadow_boot
            )
            if b2_1_active else
            HealthCriteria()
        )
        recheck_ok, recheck_diag = _check_multi_criterion_health(
            result.shadow_port, recheck_criteria,
        )
        if not recheck_ok:
            result.outcome = "rollback"
            result.failure_reason = "shadow_degraded_before_nginx_swap"
            result.event("pre_swap_recheck_failed", diagnosis=recheck_diag)
            _kill_shadow_process_tree(shadow_proc)
            bus_obj.publish(make_msg(
                bus.HIBERNATE_CANCEL,
                src="shadow_swap", dst="all",
                payload={"event_id": event_id,
                         "reason": "pre_swap_recheck_failed"},
            ))
            _unwind_b2_1_handoff(kernel, bus_obj, result,
                                 reason="pre_swap_recheck_failed")
            _revive_guardian_after_unwind(kernel, result)
            return result.to_dict()
        result.event("pre_swap_recheck_ok", diagnosis=recheck_diag)

        old_port = read_active_port()
        nginx_ok = _phase_nginx_swap(result,
                                     old_port=old_port, new_port=result.shadow_port)
        if not nginx_ok:
            # Kill shadow + rollback
            _kill_shadow_process_tree(shadow_proc)
            bus_obj.publish(make_msg(
                bus.HIBERNATE_CANCEL,
                src="shadow_swap", dst="all",
                payload={"event_id": event_id, "reason": "nginx_swap_failed"},
            ))
            _unwind_b2_1_handoff(kernel, bus_obj, result,
                                 reason="nginx_swap_failed")
            _revive_guardian_after_unwind(kernel, result)
            return result.to_dict()

        _phase_shutdown_old(kernel, result)

        try:
            from titan_hcl.core import shadow_data_dir as sdd
            project_root = Path(__file__).resolve().parents[2]
            shadow_dir = sdd.shadow_data_dir_for_port(
                result.shadow_port, root=project_root,
            )
            ok, msg = sdd.swap_data_dirs(project_root / "data", shadow_dir)
            if ok:
                result.event("data_dirs_promoted", message=msg)
                # Bound disk usage: prune older backups beyond 2 most-recent
                pruned = sdd.cleanup_old_backups(
                    project_root / "data", keep_count=2,
                )
                if pruned:
                    result.event("data_dir_backups_pruned", count=pruned)
            else:
                result.event("data_dirs_promotion_failed", reason=msg,
                             severity="warn — swap succeeded but ops should rotate dirs manually")
        except Exception as e:
            result.event("data_dirs_promotion_exception", error=str(e),
                         severity="warn — swap succeeded but dir promotion errored")

        result.gap_seconds = time.time() - result.started_at
        result.outcome = "ok"
        result.event("swap_complete", gap_seconds=result.gap_seconds)
        return result.to_dict()

    except Exception as e:
        logger.exception("[shadow_swap] orchestrator exception: %s", e)
        result.outcome = "error"
        result.failure_reason = f"orchestrator_exception:{e}"
        result.event("orchestrator_exception", error=str(e))
        # unwind-path bug fix: even on uncaught exceptions, attempt to
        # revive Guardian if hibernate already disabled it. Otherwise Titan
        # may be left dark with no auto-recovery path.
        try:
            _revive_guardian_after_unwind(kernel, result)
        except Exception as revive_err:  # noqa: BLE001
            logger.warning(
                "[shadow_swap] revive after exception failed: %s", revive_err)
        return result.to_dict()

    finally:
        # Cleanup shadow data dir on FAILURE (any non-ok outcome).
        # On success the dir was already promoted via swap_data_dirs above.
        if result.outcome != "ok" and result.shadow_port is not None:
            try:
                from titan_hcl.core import shadow_data_dir as sdd
                project_root = Path(__file__).resolve().parents[2]
                shadow_dir = sdd.shadow_data_dir_for_port(
                    result.shadow_port, root=project_root,
                )
                if sdd.cleanup_shadow_dir(shadow_dir):
                    result.event("shadow_data_cleanup_ok",
                                 shadow_dir=str(shadow_dir))
            except Exception as e:
                logger.warning("[shadow_swap] shadow_data cleanup failed: %s", e)

        try:
            append_audit(result)
        except Exception as e:
            logger.warning("[shadow_swap] audit append failed: %s", e)

        try:
            swap_lock_hb.stop(remove=True)
        except Exception as e:
            logger.warning("[shadow_swap] swap-lock cleanup failed: %s", e)
