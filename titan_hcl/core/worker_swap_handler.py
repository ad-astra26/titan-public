"""worker_swap_handler — worker-side supervision-transfer state machine."""
from __future__ import annotations

import logging
import os
import signal
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from titan_hcl import bus
from titan_hcl.core.worker_lifecycle import (
    WatcherState,
    clear_parent_death_signal,
    install_parent_death_signal,
    pause_parent_watcher,
    resume_parent_watcher,
)

logger = logging.getLogger(__name__)

# Process-global active swap-handler state. Each worker is its own process;
# at most one SwapHandlerState exists per process. Set by _module_wrapper at
# bootstrap; read by worker entry_fn dispatch branches.
_ACTIVE_STATE: Optional["SwapHandlerState"] = None
_ACTIVE_STATE_LOCK = threading.Lock()


@dataclass
class SwapHandlerState:
    """Per-worker supervision-transfer state."""
    name: str                    # module name — must match Guardian's spec_registry key
    start_method: str            # "fork" or "spawn" — from ModuleSpec / env
    watcher_state: WatcherState  # from install_full_protection["watcher_state"]
    bus_client: object           # BusSocketClient or compatible (.is_connected, .publish)
    # Internal flags — set/cleared by handler functions
    _swap_pending: bool = False
    _adopted: bool = False
    _handoff_event_id: Optional[str] = None
    _adopt_rid: Optional[str] = None
    # Bus-as-supervision tracking (mirrored into watcher_state for the watcher's relaxed-mode check)
    _bus_unreachable_since: Optional[float] = None


def _is_spawn_mode(state: SwapHandlerState) -> bool:
    """Hybrid policy: only spawn-mode workers take the fast-path."""
    return state.start_method == "spawn"


def _publish(state: SwapHandlerState, msg: dict) -> bool:
    """Publish via the worker's bus client. Returns False if client is missing or not connected (caller decides
    whether to retry / log).
    """
    client = state.bus_client
    if client is None:
        return False
    pub = getattr(client, "publish", None)
    if not callable(pub):
        return False
    try:
        return bool(pub(msg))
    except Exception:  # noqa: BLE001 — broker disconnects raise opaque types
        return False


def on_bus_handoff(state: SwapHandlerState, msg: dict) -> None:
    """Handle BUS_HANDOFF receipt."""
    if not _is_spawn_mode(state):
        logger.info(
            "[%s] BUS_HANDOFF received; fork-mode worker, ignoring (improved-B.1 path)",
            state.name,
        )
        return

    payload = msg.get("payload", {}) or {}
    state._handoff_event_id = payload.get("event_id")

    if not clear_parent_death_signal():
        logger.warning(
            "[%s] clear_parent_death_signal failed; staying PDEATHSIG-armed "
            "(this worker will fall back to improved-B.1 even though spawn-mode)",
            state.name,
        )
        return

    pause_parent_watcher(state.watcher_state)
    state._swap_pending = True

    ack = bus.make_msg(
        bus.BUS_HANDOFF_ACK,
        state.name,
        "shadow_swap",
        {
            "event_id": state._handoff_event_id,
            "pid": os.getpid(),
            "start_method": state.start_method,
        },
    )
    _publish(state, ack)
    logger.info(
        "[%s] BUS_HANDOFF acked; PDEATHSIG cleared; swap_pending; awaiting adoption",
        state.name,
    )


def request_adoption(state: SwapHandlerState) -> None:
    """Send BUS_WORKER_ADOPT_REQUEST after BusSocketClient reconnects to new broker."""
    if not _is_spawn_mode(state) or not state._swap_pending:
        return
    rid = str(uuid.uuid4())
    state._adopt_rid = rid
    req = bus.make_msg(
        bus.BUS_WORKER_ADOPT_REQUEST,
        state.name,
        # adoption EXECUTES in titan_hcl (real Orchestrator owns the
        # worker process) via the lifecycle subscriber — NOT the retired
        # "guardian" alias (guardian_hcl's metadata-only orch).
        "guardian_hcl_lifecycle",
        {
            "name": state.name,
            "pid": os.getpid(),
            "start_method": state.start_method,
            "boot_ts": time.time(),
        },
        rid=rid,
    )
    if _publish(state, req):
        logger.info("[%s] sent BUS_WORKER_ADOPT_REQUEST rid=%s", state.name, rid[:8])
    else:
        logger.warning(
            "[%s] BUS_WORKER_ADOPT_REQUEST publish failed; will retry on next reconnect",
            state.name,
        )


def on_bus_adopt_ack(state: SwapHandlerState, msg: dict) -> None:
    """Handle BUS_WORKER_ADOPT_ACK."""
    if not _is_spawn_mode(state):
        return  # fork-mode never sent a request; ACK is spurious

    payload = msg.get("payload", {}) or {}
    incoming_rid = msg.get("rid")
    if state._adopt_rid is None:
        logger.debug(
            "[%s] BUS_WORKER_ADOPT_ACK ignored — this worker never requested "
            "adoption (incoming rid=%s); name-aliased fanout from a sibling "
            "worker is expected during a reload",
            state.name, (incoming_rid or "")[:8],
        )
        return
    if incoming_rid != state._adopt_rid:
        logger.debug(
            "[%s] BUS_WORKER_ADOPT_ACK rid mismatch (got %s, expected %s); ignoring",
            state.name,
            (incoming_rid or "")[:8],
            state._adopt_rid[:8],
        )
        return

    status = payload.get("status")
    if status != "adopted":
        reason = payload.get("reason") or "unspecified"
        logger.error(
            "[%s] adoption REJECTED (reason=%s) — self-SIGTERM",
            state.name, reason,
        )
        os.kill(os.getpid(), signal.SIGTERM)
        return

    state._adopted = True
    state._swap_pending = False
    resume_parent_watcher(state.watcher_state, relaxed=True)
    logger.info(
        "[%s] adopted by shadow_pid=%s; bus-as-supervision active",
        state.name, payload.get("shadow_pid"),
    )


def on_bus_handoff_canceled(state: SwapHandlerState, msg: dict) -> None:
    """Handle BUS_HANDOFF_CANCELED (P-2c unwind)."""
    if not _is_spawn_mode(state) or not state._swap_pending:
        return
    install_parent_death_signal(sig=signal.SIGTERM)
    resume_parent_watcher(state.watcher_state, relaxed=False)
    state._swap_pending = False
    state._handoff_event_id = None
    state._adopt_rid = None
    logger.info(
        "[%s] BUS_HANDOFF_CANCELED — PDEATHSIG re-armed; strict watcher restored",
        state.name,
    )


def supervision_check(state: SwapHandlerState, *, now: Optional[float] = None) -> None:
    """Periodic check (every 5–10s)."""
    if not _is_spawn_mode(state):
        return
    if not state._swap_pending:
        # Either pre-HANDOFF or post-adoption — nothing to do here.
        # (Post-adoption supervision lives in WatcherState relaxed-mode.)
        state._bus_unreachable_since = None
        if state.watcher_state is not None:
            state.watcher_state.mark_bus_healthy()
        return

    now = now if now is not None else time.time()
    is_connected = bool(getattr(state.bus_client, "is_connected", False))
    if is_connected:
        state._bus_unreachable_since = None
        if state.watcher_state is not None:
            state.watcher_state.mark_bus_healthy()
        return

    if state._bus_unreachable_since is None:
        state._bus_unreachable_since = now
        if state.watcher_state is not None:
            state.watcher_state.mark_bus_unreachable()
        return

    elapsed = now - state._bus_unreachable_since
    threshold = state.watcher_state._supervision_timeout_s if state.watcher_state else 30.0
    if elapsed >= threshold:
        logger.error(
            "[%s] supervision-via-bus timeout (%.1fs without broker contact, swap-pending) — self-SIGTERM",
            state.name, elapsed,
        )
        os.kill(os.getpid(), signal.SIGTERM)


def maybe_dispatch_swap_msg(msg: dict) -> bool:
    """single-call worker-side dispatch helper."""
    msg_type = msg.get("type", "")
    if msg_type not in (
        bus.BUS_HANDOFF,
        bus.BUS_WORKER_ADOPT_ACK,
        bus.BUS_HANDOFF_CANCELED,
    ):
        return False
    state = get_active_swap_state()
    if state is None:
        return False
    if msg_type == bus.BUS_HANDOFF:
        on_bus_handoff(state, msg)
    elif msg_type == bus.BUS_WORKER_ADOPT_ACK:
        on_bus_adopt_ack(state, msg)
    elif msg_type == bus.BUS_HANDOFF_CANCELED:
        on_bus_handoff_canceled(state, msg)
    return True


def set_active_swap_state(state: Optional["SwapHandlerState"]) -> None:
    """Register the per-process swap-handler state."""
    global _ACTIVE_STATE
    with _ACTIVE_STATE_LOCK:
        _ACTIVE_STATE = state


def get_active_swap_state() -> Optional["SwapHandlerState"]:
    """Worker entry_fns use this in their dispatch branch."""
    with _ACTIVE_STATE_LOCK:
        return _ACTIVE_STATE


def start_supervision_thread(
    state: SwapHandlerState,
    *,
    interval: float = 5.0,
    stop_event: Optional[threading.Event] = None,
) -> threading.Thread:
    """Start the per-worker supervision daemon."""
    if state.start_method != "spawn":
        t = threading.Thread(
            target=lambda: None,
            name=f"swap_handler_noop_{state.name}",
            daemon=True,
        )
        t.start()
        return t

    stop = stop_event if stop_event is not None else threading.Event()

    def _initial_reconnect_count() -> int:
        client = state.bus_client
        if client is None:
            return 0
        try:
            return int(getattr(client, "reconnect_count", 0))
        except (TypeError, ValueError):
            return 0

    fast_interval = min(interval, 1.0)

    def _effective_interval() -> float:
        return fast_interval if state._swap_pending and not state._adopted else interval

    def _loop() -> None:
        last_rc = _initial_reconnect_count()
        while not stop.is_set():
            try:
                supervision_check(state)
                client = state.bus_client
                if state._swap_pending and client is not None:
                    try:
                        cur_rc = int(getattr(client, "reconnect_count", 0))
                        is_conn = bool(getattr(client, "is_connected", False))
                    except (TypeError, ValueError):
                        cur_rc, is_conn = last_rc, False
                    if cur_rc > last_rc and is_conn:
                        request_adoption(state)
                        last_rc = cur_rc
                if state._adopted:
                    return
            except Exception as e:  # noqa: BLE001 — never crash the worker
                logger.warning(
                    "[%s] supervision daemon tick error: %s",
                    state.name, e,
                )
            stop.wait(_effective_interval())

    t = threading.Thread(
        target=_loop,
        name=f"swap_handler_{state.name}",
        daemon=True,
    )
    t.start()
    return t
