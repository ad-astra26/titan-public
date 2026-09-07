"""Worker lifecycle protections — kernel-level orphan prevention."""
from __future__ import annotations

import ctypes
import logging
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Linux prctl constants — kernel API stable since 2.6.
_PR_SET_PDEATHSIG = 1
_PR_SET_NAME = 15  # sets the thread/process `comm` (≤15 bytes + NUL)

# bus-as-supervision timeout — worker self-SIGTERMs if relaxed-mode
# AND ppid==1 AND bus has been unreachable for this many seconds. Tunable
# via microkernel.b2_1_supervision_timeout_seconds in titan_params.toml.
B2_1_DEFAULT_SUPERVISION_TIMEOUT_S = 30.0


@dataclass
class WatcherState:
    """Mutable state for parent_watcher; readable on every poll iteration."""
    stop_event: threading.Event
    interval: float = 30.0
    sig: int = signal.SIGTERM
    thread: Optional[threading.Thread] = None
    _paused: bool = False
    _b2_1_relaxed_mode: bool = False
    _bus_unreachable_since: Optional[float] = None
    _supervision_timeout_s: float = B2_1_DEFAULT_SUPERVISION_TIMEOUT_S

    def is_alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def join(self, timeout: float | None = None) -> None:
        """Backward-compat: pre- callers used start_parent_watcher().join()."""
        if self.thread is not None:
            self.thread.join(timeout=timeout)

    @property
    def name(self) -> str:
        """Backward-compat: pre- callers asserted on.name."""
        return self.thread.name if self.thread is not None else "parent_watcher"

    @property
    def daemon(self) -> bool:
        """Backward-compat: pre- callers asserted on.daemon."""
        return self.thread.daemon if self.thread is not None else True

    def mark_bus_unreachable(self) -> None:
        """Called by worker_swap_handler when bus client reports disconnect."""
        if self._bus_unreachable_since is None:
            self._bus_unreachable_since = time.time()

    def mark_bus_healthy(self) -> None:
        """Called by worker_swap_handler when bus client reports reconnect."""
        self._bus_unreachable_since = None


def set_proc_name(name: str) -> bool:
    """Set this process's `comm` (the ≤15-char name shown by `top`, `htop`, `/proc/<pid>/comm`, `ps -o comm`) via
    `prctl(PR_SET_NAME)`.
    """
    try:
        from titan_hcl.core.gc_leak_probe import start_gc_leak_probe
        start_gc_leak_probe(name)
    except Exception:
        pass

    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        logger.debug("[worker_lifecycle] libc.so.6 unavailable — skipping prctl(PR_SET_NAME)")
        return False

    # comm is capped at 15 bytes + NUL by the kernel; encode then truncate on
    # a byte boundary (not a char boundary) so multibyte names don't corrupt.
    comm = (f"titan:{name}").encode("utf-8", "replace")[:15]
    rc = libc.prctl(_PR_SET_NAME, ctypes.c_char_p(comm), 0, 0, 0)
    if rc != 0:
        errno = ctypes.get_errno()
        logger.debug("[worker_lifecycle] prctl(PR_SET_NAME) rc=%d errno=%d", rc, errno)
        return False
    return True


def install_parent_death_signal(sig: int = signal.SIGTERM) -> bool:
    """Linux-only: ask kernel to deliver `sig` when parent process dies."""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        logger.debug("[worker_lifecycle] libc.so.6 unavailable — skipping prctl")
        return False

    rc = libc.prctl(_PR_SET_PDEATHSIG, sig, 0, 0, 0)
    if rc != 0:
        errno = ctypes.get_errno()
        logger.debug("[worker_lifecycle] prctl(PR_SET_PDEATHSIG) rc=%d errno=%d", rc, errno)
        return False

    # Race check: parent may have died between fork()/spawn() and now.
    # In that case ppid is already 1; PDEATHSIG won't fire (parent already
    # gone). Self-signal explicitly so we still exit cleanly.
    if os.getppid() == 1:
        logger.warning(
            "[worker_lifecycle] parent already dead at startup (race) — self-signal %s",
            sig,
        )
        os.kill(os.getpid(), sig)
    return True


def clear_parent_death_signal() -> bool:
    """clear PDEATHSIG so worker survives parent death."""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        logger.debug("[worker_lifecycle] libc.so.6 unavailable — clear_parent_death_signal noop")
        return False

    rc = libc.prctl(_PR_SET_PDEATHSIG, 0, 0, 0, 0)
    if rc != 0:
        errno = ctypes.get_errno()
        logger.debug(
            "[worker_lifecycle] prctl(PR_SET_PDEATHSIG, 0) rc=%d errno=%d",
            rc, errno,
        )
        return False
    return True


def reset_parent_death_signal(sig: int = signal.SIGTERM) -> bool:
    """re-arm PDEATHSIG against the CURRENT parent PID."""
    return install_parent_death_signal(sig=sig)


def pause_parent_watcher(state: WatcherState) -> None:
    """suspend parent_watcher polling during swap-pending."""
    if state is not None:
        state._paused = True


def resume_parent_watcher(state: WatcherState, *, relaxed: bool = False) -> None:
    """resume parent_watcher polling."""
    if state is None:
        return
    state._paused = False
    state._b2_1_relaxed_mode = relaxed


def start_parent_watcher(interval: float = 30.0,
                         sig: int = signal.SIGTERM,
                         stop_event: threading.Event | None = None,
                         supervision_timeout_s: float = B2_1_DEFAULT_SUPERVISION_TIMEOUT_S,
                         ) -> WatcherState:
    """Start a daemon thread that polls getppid() and self-signals if reparented."""
    state = WatcherState(
        stop_event=stop_event or threading.Event(),
        interval=interval,
        sig=sig,
        _supervision_timeout_s=supervision_timeout_s,
    )

    def _watch() -> None:
        while True:
            if state.stop_event.is_set():
                return
            if state._paused:
                state.stop_event.wait(state.interval)
                continue
            if os.getppid() == 1:
                should_signal = True
                if state._b2_1_relaxed_mode:
                    bus_dead_since = state._bus_unreachable_since
                    if bus_dead_since is None:
                        should_signal = False
                    elif (time.time() - bus_dead_since) < state._supervision_timeout_s:
                        should_signal = False
                if should_signal:
                    logger.warning(
                        "[worker_lifecycle] parent_watcher: ppid=1 (reparented to init) — self-signal %s%s",
                        state.sig,
                        " (relaxed-mode supervision-via-bus timeout)" if state._b2_1_relaxed_mode else "",
                    )
                    try:
                        os.kill(os.getpid(), state.sig)
                    except OSError:
                        # Last-ditch: hard exit. We're an orphan; nothing else matters.
                        os._exit(1)
                    return
            state.stop_event.wait(state.interval)

    state.thread = threading.Thread(
        target=_watch, name="parent_watcher", daemon=True,
    )
    state.thread.start()
    return state


def install_full_protection(sig: int = signal.SIGTERM,
                            watcher_interval: float = 30.0,
                            supervision_timeout_s: float = B2_1_DEFAULT_SUPERVISION_TIMEOUT_S,
                            ) -> dict:
    """Install both PDEATHSIG + parent-watcher in a single call."""
    pdeathsig_ok = install_parent_death_signal(sig=sig)
    watcher_state = start_parent_watcher(
        interval=watcher_interval,
        sig=sig,
        supervision_timeout_s=supervision_timeout_s,
    )
    return {
        "pdeathsig_installed": pdeathsig_ok,
        "watcher_started": watcher_state.is_alive(),
        "watcher_state": watcher_state,
    }
