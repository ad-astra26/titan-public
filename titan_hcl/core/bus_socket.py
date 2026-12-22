"""bus_socket — Unix-domain pub/sub broker for Microkernel."""
from __future__ import annotations

import logging
import os
import random
import secrets
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty as QueueEmpty
from typing import Callable, Optional

import msgpack

from titan_hcl.bus_specs import coalesce_key, get_spec
from titan_hcl.core._frame import (
    AUTH_TAG_SIZE,
    CHALLENGE_SIZE,
    compute_hmac,
    constant_time_eq,
    recv_exact,
    recv_frame,
    send_frame,
)
from titan_hcl import bus

logger = logging.getLogger(__name__)

# ── Tunables (keep modest; broker is a hot path) ───────────────────────────

DEFAULT_RING_CAPACITY = 1024
DEFAULT_P0_RESERVE = 64
PING_INTERVAL_S = 5.0
PING_TIMEOUT_S = 15.0           # 3 missed pings → escalate to PID check (NOT instant purge anymore)
ACCEPT_RATE_LIMIT_PER_S = 50

# MODULE_HEARTBEAT self-metrics — clock ticks/sec for converting
# /proc/self/stat utime+stime jiffies → seconds when computing cpu_delta_s.
_HB_CLK_TCK = float(os.sysconf("SC_CLK_TCK")) if hasattr(os, "sysconf") else 100.0

BOOT_BUFFER_MAX_FRAMES_PER_DST = 32
BOOT_BUFFER_TTL_S = 60.0  # aligns with SUPERVISION_BOOT_TIMEOUT_S
BOOT_BUFFERED_TYPES = frozenset({
    "MODULE_READY",
    "MODULE_HEARTBEAT",
    "MODULE_SHUTDOWN",
    "MODULE_CRASHED",
    "SUPERVISION_CHILD_DOWN",
    "SUPERVISION_CHILD_RESTARTED",
    # Service-ready broadcasts when targeted
    "AGENCY_READY",
    "NS_READY",
    "MEMORY_READY",
    # reload ACK (reserved)
    "MODULE_RELOAD_ACK",
})

ANON_SUBSCRIBE_GRACE_S = 120.0



def _pack_default(obj):
    """msgpack ``default=`` callback — coerces non-native types to native."""
    # numpy scalars + arrays — most common offender on Titan reply payloads
    try:
        import numpy as _np
        if isinstance(obj, _np.generic):
            return obj.item()
        if isinstance(obj, _np.ndarray):
            return obj.tolist()
    except Exception:  # noqa: BLE001 — numpy not installed / weird build
        pass
    # set / frozenset → list (msgpack has no set type)
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    # bytes/bytearray/memoryview already msgpack-native — passthrough
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return bytes(obj)
    # torch tensor — convert via tolist() if torch is available
    try:
        import torch as _torch
        if isinstance(obj, _torch.Tensor):
            return obj.detach().cpu().tolist()
    except Exception:  # noqa: BLE001 — torch not installed / weird build
        pass
    # dataclass — convert to dict (recursively encodable)
    try:
        import dataclasses as _dc
        if _dc.is_dataclass(obj) and not isinstance(obj, type):
            return _dc.asdict(obj)
    except Exception:  # noqa: BLE001
        pass
    # pathlib.Path → str
    try:
        from pathlib import Path as _Path
        if isinstance(obj, _Path):
            return str(obj)
    except Exception:  # noqa: BLE001
        pass
    # datetime → ISO-8601 str
    try:
        import datetime as _dt
        if isinstance(obj, (_dt.date, _dt.datetime, _dt.time)):
            return obj.isoformat()
    except Exception:  # noqa: BLE001
        pass
    return repr(obj)


def _coerce_keys_to_str(obj):
    """Recursively coerce all dict keys to strings."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(k, str):
                out[k] = _coerce_keys_to_str(v)
            elif isinstance(k, tuple):
                if len(k) == 2:
                    out[f"{k[0]}:{k[1]}"] = _coerce_keys_to_str(v)
                else:
                    out[":".join(str(p) for p in k)] = _coerce_keys_to_str(v)
            else:
                out[str(k)] = _coerce_keys_to_str(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_coerce_keys_to_str(x) for x in obj]
    return obj


class BusContractViolation(Exception):
    """Raised when a bus message fails its declared contract at SEND time."""


def _packb_safe(msg) -> bytes:
    """msgpack.packb wrapper — broker-boundary safety pass."""
    # Layer 1 — contract validation (best-effort import to avoid hard
    # dependency cycle in environments where api package may not be loaded
    # — e.g., minimal kernel boot before plugin attaches).
    msg_type = msg.get("type", "") if isinstance(msg, dict) else ""
    if msg_type:
        try:
            from titan_hcl.api.bus_contracts import get_contract
            contract = get_contract(msg_type)
        except Exception:  # noqa: BLE001
            contract = None
        if contract is not None:
            payload = msg.get("payload", {}) if isinstance(msg, dict) else {}
            try:
                contract.schema.model_validate(payload)
            except Exception as schema_err:  # noqa: BLE001 — pydantic ValidationError or anything else
                logger.error(
                    "[BusContract] %s payload schema violation — DROPPING frame "
                    "(producer=%s, error=%s)",
                    msg_type, contract.producer_module, schema_err)
                raise BusContractViolation(
                    f"{msg_type} payload schema violation: {schema_err}"
                ) from schema_err

    # Layer 2+3 — pack with key coercion + value defaults
    packed = msgpack.packb(_coerce_keys_to_str(msg), default=_pack_default)

    # Layer 1 (size check) — runs after pack so we measure actual wire size.
    # Done after pack rather than estimated before so we catch packed-form
    # bloat (e.g., float-list expansion). Cheap because we already have bytes.
    if msg_type:
        try:
            from titan_hcl.api.bus_contracts import get_contract
            contract = get_contract(msg_type)
        except Exception:  # noqa: BLE001
            contract = None
        if contract is not None and len(packed) > contract.max_payload_bytes:
            logger.error(
                "[BusContract] %s payload exceeds max_payload_bytes — "
                "DROPPING frame (size=%d, limit=%d, producer=%s). "
                "Bulk data belongs in SHM or RPC, not the bus.",
                msg_type, len(packed), contract.max_payload_bytes,
                contract.producer_module)
            raise BusContractViolation(
                f"{msg_type} payload {len(packed)}B exceeds limit "
                f"{contract.max_payload_bytes}B"
            )
    return packed
SEND_BATCH_THRESHOLD = 5        # batch this many or more msgs into one frame
SEND_FLUSH_TIMEOUT_S = 0.05     # wait at most this long for batching to fill
SLOW_CONSUMER_WARN_INTERVAL_S = 60.0
SLOW_CONSUMER_DROP_RATE_THRESHOLD = 0.05  # 5%


# ── Broker socket path resolution ──────────────────────────────────────────


def bus_sock_path(titan_id: str) -> Path:
    """Per-titan bus broker socket path. Mirrors kernel_rpc per-titan convention."""
    return Path(f"/tmp/titan_bus_{titan_id}.sock")


# ── BoundedRing — per-subscriber ring with P0 reserve + coalesce ───────────


class BoundedRing:
    """Bounded queue with P0 reserve region."""

    __slots__ = ("_main", "_p0", "_capacity", "_p0_reserve")

    def __init__(self, capacity: int = DEFAULT_RING_CAPACITY,
                 p0_reserve: int = DEFAULT_P0_RESERVE) -> None:
        if p0_reserve >= capacity:
            raise ValueError(f"p0_reserve {p0_reserve} >= capacity {capacity}")
        self._capacity = capacity
        self._p0_reserve = p0_reserve
        self._main: deque = deque(maxlen=capacity - p0_reserve)
        self._p0: deque = deque(maxlen=p0_reserve)

    def append_main(self, msg: dict) -> bool:
        """Append a non-P0 message. Returns True if appended without eviction, False if the deque was full and the oldest
        was evicted (drop event).
        """
        evicted = len(self._main) == self._main.maxlen
        self._main.append(msg)
        return not evicted

    def append_p0(self, msg: dict) -> bool:
        """Append a P0 message into the reserved region. Returns False if even the P0 reserve was already full (extreme
        overflow — should not happen in normal operation; broker logs it as critical).
        """
        evicted = len(self._p0) == self._p0_reserve
        self._p0.append(msg)
        return not evicted

    def main_is_full(self) -> bool:
        return len(self._main) == self._main.maxlen

    def is_empty(self) -> bool:
        return len(self._main) == 0 and len(self._p0) == 0

    def __len__(self) -> int:
        return len(self._main) + len(self._p0)

    def pop_for_send(self, max_msgs: int) -> list[dict]:
        """Pop up to max_msgs messages, P0 first then main. FIFO within each."""
        out: list[dict] = []
        while self._p0 and len(out) < max_msgs:
            out.append(self._p0.popleft())
        while self._main and len(out) < max_msgs:
            out.append(self._main.popleft())
        return out


# ── BrokerSubscriber — per-connection state ────────────────────────────────


@dataclass
class BrokerSubscriber:
    """All state the broker holds about one connected worker."""

    name: str                        # module/worker name (used as bus dst)
    conn: socket.socket
    addr: str                        # description for logging ("anon-1234")
    ring: BoundedRing = field(default_factory=BoundedRing)
    coalesce_index: dict[tuple, dict] = field(default_factory=dict)
    subscribed_topics: set[str] = field(default_factory=set)  # bus.publish dst targets
    reply_only: bool = False
    last_pong_ts: float = field(default_factory=time.time)
    last_recv_ts: float = field(default_factory=time.time)  # any frame, not just PONG
    drop_count_60s: int = 0
    recv_count_60s: int = 0
    last_warning_ts: float = 0.0
    last_window_reset_ts: float = field(default_factory=time.time)
    has_data_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    closed: bool = False
    recv_thread: Optional[threading.Thread] = None
    send_thread: Optional[threading.Thread] = None
    peer_pid: Optional[int] = None
    accept_ts: float = field(default_factory=time.time)  # for anon-grace bound


# ── BusSocketClient + SocketQueue (C5) ──────────────────────────────────────

# Reconnect backoff
RECONNECT_JITTER_INITIAL_MIN_S = 0.05
RECONNECT_JITTER_INITIAL_MAX_S = 0.15
RECONNECT_BACKOFF_BASE_S = 0.1
RECONNECT_BACKOFF_MAX_S = 2.0
RECONNECT_LASTED_S = 1.0  # a connection this old has worked

OUTBOUND_BUFFER_HIGH_WATER = 1000
# Rate-limit window for the high-water WARN — one log line per client per
# minute. Without this, sustained backpressure would flood the log.
OUTBOUND_BUFFER_HIGH_WATER_WARN_INTERVAL_S = 60.0
# Writer thread idle-poll fallback. Writer wakes on _outbound_event OR
# every N seconds. Idle polling lets the writer recover if the event was
# missed (defensive; the event is set on every enqueue + on (re)connect).
OUTBOUND_WRITER_IDLE_POLL_S = 1.0


class BusSocketClient:
    """Worker-side persistent connection to the broker."""

    def __init__(self, titan_id: str, authkey: bytes, name: str,
                 sock_path: Optional[Path] = None,
                 topics: Optional[list[str]] = None,
                 reply_only: bool = False,
                 inbound_capacity: int = DEFAULT_RING_CAPACITY,
                 on_subscribe_ack: Optional[Callable[[], None]] = None) -> None:
        if not titan_id:
            raise ValueError("titan_id required")
        if len(authkey) == 0:
            raise ValueError("authkey required")
        if not name:
            raise ValueError("name required (subscriber identity)")
        self.titan_id = titan_id
        self._authkey = authkey
        self.name = name
        self.sock_path = Path(sock_path) if sock_path else bus_sock_path(titan_id)
        self._initial_topics = list(topics or [])
        self._on_subscribe_ack: Optional[Callable[[], None]] = on_subscribe_ack
        self._reply_only = bool(reply_only)
        self._inbound: deque = deque()
        self._inbound_lock = threading.Lock()
        self._wake_cond = threading.Condition(self._inbound_lock)
        self._inbound_capacity = inbound_capacity
        self._sock: Optional[socket.socket] = None
        self._sock_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._connected_event = threading.Event()
        self._conn_thread: Optional[threading.Thread] = None
        self._hb_last_cpu_s: float = 0.0
        self._hb_last_cpu_ts: float = 0.0
        # Subscription state owned locally — re-published on every reconnect
        self._topics: set[str] = set(self._initial_topics)
        self._topics_lock = threading.Lock()
        self._aliases: set[str] = set()
        self._aliases_lock = threading.Lock()
        self._primary_subscribed = threading.Event()
        self._reconnect_count = 0
        self._outbound_buffer: deque = deque()
        self._outbound_lock = threading.Lock()
        self._outbound_event = threading.Event()
        self._writer_thread: Optional[threading.Thread] = None
        # Rate-limit timestamp for the high-water WARN — one WARN per
        # client per OUTBOUND_BUFFER_HIGH_WATER_WARN_INTERVAL_S (60s).
        # Avoids log flood if backpressure persists for hours.
        self._high_water_last_warn_ts: float = 0.0

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._conn_thread is not None and self._conn_thread.is_alive():
            return
        self._stop_event.clear()
        self._writer_thread = threading.Thread(
            target=self._writer_loop, daemon=True,
            name=f"bus-writer-{self.name}")
        self._writer_thread.start()
        self._conn_thread = threading.Thread(
            target=self._connection_loop, daemon=True,
            name=f"bus-client-{self.name}")
        self._conn_thread.start()

    def flush(self, timeout: float = 5.0) -> bool:
        """block caller until outbound buffer is drained."""
        deadline = time.monotonic() + timeout
        # Initial wake — covers the case where the writer is currently
        # sleeping on the idle poll and our enqueue completed too recently
        # for it to have noticed.
        self._outbound_event.set()
        while time.monotonic() < deadline:
            with self._outbound_lock:
                if not self._outbound_buffer:
                    return True
            # Short sleep — gives the writer thread CPU to drain.
            # 1ms granularity is well under the 5s default budget and
            # well above the writer's wake latency (microseconds).
            time.sleep(0.001)
        # One last check after the timeout fires, in case the writer
        # drained on the very last iteration.
        with self._outbound_lock:
            return not self._outbound_buffer

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        # Wake the writer thread so it observes _stop_event and exits.
        # Idempotent — set() on an already-set event is a no-op.
        self._outbound_event.set()
        with self._sock_lock:
            if self._sock is not None:
                try:
                    self._sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
        # Wake any pending get() callers — they re-check the predicate and
        # observe _stop_event.is_set() = True, raising QueueEmpty.
        with self._inbound_lock:
            self._wake_cond.notify_all()
        if self._conn_thread is not None and self._conn_thread.is_alive():
            self._conn_thread.join(timeout=timeout)
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=timeout)

    def wait_until_connected(self, timeout: float = 5.0) -> bool:
        return self._connected_event.wait(timeout=timeout)

    @property
    def is_connected(self) -> bool:
        return self._connected_event.is_set()

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    # ── Subscription ──────────────────────────────────────────────────────

    def subscribe(self, topics: list[str]) -> None:
        with self._topics_lock:
            self._topics.update(topics)
        self._send_subscribe_frame(list(topics))

    def subscribe_alias(self, alias_name: str) -> None:
        """Register an ADDITIONAL subscriber name on this connection ( multi-name BUS_SUBSCRIBE). The broker treats this
        as adding `alias_name` to BrokerSubscriber.aliases, so fanout for `dst=alias_name` will deliver to this
        connection alongside any delivery targeting the connection's primary `name`.
        """
        if not alias_name or alias_name == self.name:
            return
        with self._aliases_lock:
            self._aliases.add(alias_name)
        if self._primary_subscribed.is_set():
            self._send_alias_subscribe_frame(alias_name)

    def _send_alias_subscribe_frame(self, alias_name: str) -> None:
        """Send a BUS_SUBSCRIBE frame with payload.name=<alias_name>. Empty topics; alias frames are about registering an
        additional dst-route only, not extending the broadcast filter. same reply_only as the primary connection —
        intent is a connection-level property, so every BUS_SUBSCRIBE frame this connection sends MUST carry the same
        value (broker stores last value sent, but consistent values keep the view stable on reconnect).
        """
        msg = {
            "type": "BUS_SUBSCRIBE", "src": self.name, "dst": "broker",
            "payload": {
                "name": alias_name,
                "topics": [],
                "reply_only": self._reply_only,
            },
        }
        self._raw_send(msg)

    def unsubscribe(self, topics: list[str]) -> None:
        with self._topics_lock:
            self._topics.difference_update(topics)
        self._send_unsubscribe_frame(list(topics))

    def _send_subscribe_frame(self, topics: list[str]) -> None:
        msg = {
            "type": "BUS_SUBSCRIBE", "src": self.name, "dst": "broker",
            "payload": {
                "name": self.name,
                "topics": topics,
                "reply_only": self._reply_only,
            },
        }
        self._raw_send(msg)

    def _send_unsubscribe_frame(self, topics: list[str]) -> None:
        msg = {
            "type": "BUS_UNSUBSCRIBE", "src": self.name, "dst": "broker",
            "payload": {"topics": topics},
        }
        self._raw_send(msg)

    # ── Outbound publish ──────────────────────────────────────────────────

    def publish(self, msg: dict) -> bool:
        """Send a message to the broker. Returns True on success, False if the connection is currently broken (worker
        should accept that publish attempts during a kernel swap may briefly fail).
        """
        if isinstance(msg, dict) and msg.get("type") == bus.MODULE_HEARTBEAT:
            self._enrich_heartbeat(msg)
        return self._raw_send(msg)

    def _enrich_heartbeat(self, msg: dict) -> None:
        """"""
        payload = msg.get("payload")
        if not isinstance(payload, dict):
            payload = {}
            msg["payload"] = payload
        # pid — authoritative for this process; always overwrite.
        payload["pid"] = os.getpid()
        # cpu_delta_s — utime+stime seconds consumed since the previous
        # heartbeat (per-interval CPU burn; the supervisor's CPU-aware
        # liveness + the profiler both read it).
        try:
            with open("/proc/self/stat") as f:
                fields = f.read().rsplit(") ", 1)[1].split()
            # post-comm fields (0-indexed): state(0) ppid(1) ... utime(11) stime(12)
            cpu_s = (int(fields[11]) + int(fields[12])) / _HB_CLK_TCK
            now = time.monotonic()
            if self._hb_last_cpu_ts > 0.0:
                payload["cpu_delta_s"] = round(max(0.0, cpu_s - self._hb_last_cpu_s), 3)
            else:
                payload["cpu_delta_s"] = 0.0
            self._hb_last_cpu_s = cpu_s
            self._hb_last_cpu_ts = now
        except Exception:  # noqa: BLE001 — never break the heartbeat
            payload.setdefault("cpu_delta_s", 0.0)
        if "rss_mb" not in payload:
            try:
                _anon_kb = None
                _vmrss_kb = None
                with open("/proc/self/status") as f:
                    for line in f:
                        if line.startswith("RssAnon:"):
                            _anon_kb = int(line.split()[1])
                            if _vmrss_kb is not None:
                                break
                        elif line.startswith("VmRSS:"):
                            _vmrss_kb = int(line.split()[1])
                            if _anon_kb is not None:
                                break
                _kb = _anon_kb if _anon_kb is not None else _vmrss_kb
                if _kb is not None:
                    payload["rss_mb"] = round(_kb / 1024.0, 1)
            except Exception:  # noqa: BLE001
                pass
        try:
            from titan_hcl.logic.worker_telemetry import get_active_telemetry
            _wtel = get_active_telemetry()
            if _wtel is not None:
                _hb_now = time.monotonic()
                _hb_prev = getattr(self, "_hb_last_gap_mono", 0.0)
                if _hb_prev > 0.0:
                    _wtel.record_heartbeat_gap((_hb_now - _hb_prev) * 1000.0)
                self._hb_last_gap_mono = _hb_now
        except Exception:  # noqa: BLE001 — never break the heartbeat
            pass

    def _raw_send(self, msg: dict) -> bool:
        """publish path — non-blocking by construction."""
        try:
            packed = _packb_safe(msg)
        except Exception:  # noqa: BLE001
            logger.exception(
                "[bus_client] msgpack pack failed; dropping frame "
                "(type=%s, msg keys=%s)",
                msg.get("type") if isinstance(msg, dict) else "?",
                list(msg.keys())[:10] if isinstance(msg, dict) else "?")
            return False
        with self._outbound_lock:
            self._outbound_buffer.append(packed)
            depth = len(self._outbound_buffer)
        if depth >= OUTBOUND_BUFFER_HIGH_WATER:
            now = time.monotonic()
            if (now - self._high_water_last_warn_ts
                    > OUTBOUND_BUFFER_HIGH_WATER_WARN_INTERVAL_S):
                self._high_water_last_warn_ts = now
                logger.warning(
                    "[bus_client.%s] outbound buffer high water: %d frames "
                    "queued (threshold=%d). Writer thread may be blocked "
                    "by slow broker drain.",
                    self.name, depth, OUTBOUND_BUFFER_HIGH_WATER)
        self._outbound_event.set()
        return True

    def _flush_outbound_buffer(self) -> None:
        """drain outbound buffer (used by _connection_loop immediately after a (re)connect to flush queued frames ASAP,
        and by the writer thread on every wake).
        """
        with self._sock_lock:
            sock = self._sock
        if sock is None:
            return
        flushed = 0
        while True:
            # Peek the head frame under lock. We don't popleft until the
            # send succeeds so `len(buffer)` accurately reflects un-sent
            # frames at all times (flush() depends on this invariant).
            with self._outbound_lock:
                if not self._outbound_buffer:
                    break
                packed = self._outbound_buffer[0]
            try:
                send_frame(sock, packed)
            except (ConnectionError, OSError) as e:
                # Connection broke mid-flush. Leave the failing frame at
                # the head of the buffer; `_connection_loop` reconnect →
                # writer thread retries from this exact frame in FIFO order.
                logger.debug(
                    "[bus_client] flush interrupted for '%s' "
                    "(buffer depth %d): %s — reconnect will retry from "
                    "the head frame",
                    self.name, len(self._outbound_buffer), e)
                return
            except Exception:  # noqa: BLE001
                logger.exception(
                    "[bus_client] flush dropped frame for '%s' "
                    "(buffer depth %d)",
                    self.name, len(self._outbound_buffer))
            with self._outbound_lock:
                if self._outbound_buffer and self._outbound_buffer[0] is packed:
                    self._outbound_buffer.popleft()
            flushed += 1
        if flushed:
            # INFO at large batches (typical of post-reconnect flush);
            # DEBUG at small batches (typical of writer-thread steady state)
            # to avoid log noise from healthy operation.
            level = logger.info if flushed >= 5 else logger.debug
            level("[bus_client] worker '%s' drained %d frame(s)",
                  self.name, flushed)

    def _writer_loop(self) -> None:
        """writer thread — sole `send_frame()` caller post-fix."""
        logger.info(
            "[bus_client.%s] writer thread started",
            self.name)
        while not self._stop_event.is_set():
            self._outbound_event.wait(timeout=OUTBOUND_WRITER_IDLE_POLL_S)
            self._outbound_event.clear()
            try:
                self._flush_outbound_buffer()
            except Exception:  # noqa: BLE001
                logger.exception(
                    "[bus_client.%s] writer loop iteration raised — "
                    "continuing", self.name)
        logger.info(
            "[bus_client.%s] writer thread stopped", self.name)

    # ── Inbound queue (SocketQueue API) ───────────────────────────────────

    def inbound_queue(self) -> "SocketQueue":
        """Return a SocketQueue wrapper for the worker's main loop."""
        return SocketQueue(self)

    # ── Connection state machine ──────────────────────────────────────────

    def _connection_loop(self) -> None:
        failures = 0  # in a row: a connection that lasted is replaced at once, however many there were
        first = True
        while not self._stop_event.is_set():
            sock: Optional[socket.socket] = None
            since = None
            try:
                # Initial connect: small jitter to avoid thundering herd
                if failures == 0:
                    delay = random.uniform(
                        RECONNECT_JITTER_INITIAL_MIN_S,
                        RECONNECT_JITTER_INITIAL_MAX_S,
                    )
                else:
                    base = RECONNECT_BACKOFF_BASE_S * (2 ** (failures - 1))
                    capped = min(base, RECONNECT_BACKOFF_MAX_S)
                    # Jitter ±25%
                    delay = capped * random.uniform(0.75, 1.25)
                if self._stop_event.wait(delay):
                    return
                sock = self._open_and_handshake()
                since = time.monotonic()
                with self._sock_lock:
                    self._sock = sock
                # Re-publish subscription list on every (re)connect
                with self._topics_lock:
                    topics = list(self._topics)
                self._send_subscribe_frame(topics)
                # Primary subscribe is now on the wire for this connection —
                # alias frames sent from here on (the loop below + any runtime
                # subscribe_alias) correctly land AFTER it on the broker.
                self._primary_subscribed.set()
                with self._aliases_lock:
                    aliases = list(self._aliases)
                for alias_name in aliases:
                    try:
                        self._send_alias_subscribe_frame(alias_name)
                    except Exception:  # noqa: BLE001
                        # Send buffer fallback — _raw_send already buffers
                        # if the socket isn't ready. We don't want one bad
                        # alias to abort the rest of reconnect.
                        pass
                if self._on_subscribe_ack is not None:
                    try:
                        self._on_subscribe_ack()
                    except Exception:  # noqa: BLE001
                        # Hook must NEVER crash the connection loop —
                        # log and continue. Worker functionality must
                        # not depend on this re-emit succeeding.
                        logger.warning(
                            "[%s] on_subscribe_ack hook raised — ignoring "
                            "(connection loop unaffected)",
                            self.name, exc_info=True)
                self._connected_event.set()
                if not first:
                    self._reconnect_count += 1
                # What publish() buffered while there was no connection: the writer thread sends it,
                # and only the writer thread. When this thread emptied the buffer
                # as well, both took the same frame and it was sent twice.
                self._outbound_event.set()
                # Recv loop blocks here until EOF/error
                self._recv_loop(sock)
            except (ConnectionError, OSError, ValueError) as e:
                logger.debug("[bus_client] connection attempt failed: %s", e)
            finally:
                self._connected_event.clear()
                # Next connection must re-send the primary subscribe before any
                # alias frame — re-arm the gate so subscribe_alias defers again.
                self._primary_subscribed.clear()
                with self._sock_lock:
                    if self._sock is sock:
                        self._sock = None
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            first = False
            # A bus that does not accept our key closes right after the handshake: that is a failure.
            lasted = since is not None and time.monotonic() - since >= RECONNECT_LASTED_S
            failures = 0 if lasted else min(failures + 1, 8)

    def _open_and_handshake(self) -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5.0)
        s.connect(str(self.sock_path))
        challenge = recv_exact(s, CHALLENGE_SIZE)
        response = compute_hmac(self._authkey, challenge)
        s.sendall(response)
        s.settimeout(None)  # blocking from here on
        return s

    def _recv_loop(self, sock: socket.socket) -> None:
        while not self._stop_event.is_set():
            try:
                payload = recv_frame(sock)
            except (ConnectionError, OSError, ValueError):
                return
            try:
                msg = msgpack.unpackb(payload, raw=False)
            except (ValueError, msgpack.UnpackException) as _unpack_err:
                # Symmetric diagnostic to broker-side recv loop above.
                _hex_head = payload[:64].hex() if payload else "<empty>"
                _hex_tail = payload[-16:].hex() if len(payload) > 64 else ""
                logger.warning(
                    "[bus_client] malformed frame from broker; closing "
                    "(unpack=%s, payload_len=%d, head_hex=%s%s)",
                    _unpack_err, len(payload), _hex_head,
                    f", tail_hex={_hex_tail}" if _hex_tail else "")
                return
            if not isinstance(msg, dict):
                logger.warning("[bus_client] non-dict msg from broker; closing "
                               "(got type=%s, repr=%.200r)",
                               type(msg).__name__, msg)
                return
            self._handle_inbound(msg)

    def _handle_inbound(self, msg: dict) -> None:
        mtype = msg.get("type")
        if mtype == bus.BUS_PING:
            # Reply with PONG
            self._raw_send({"type": "BUS_PONG", "src": self.name, "dst": "broker",
                            "payload": {}})
            return
        if mtype == "BUS_BATCH":
            # Unwrap and deliver each (recursive — each inner frame
            # goes through _handle_inbound's MODULE_SHUTDOWN pid-target
            # filter below).
            for inner in msg.get("msgs", []):
                self._handle_inbound(inner)
            return
        if mtype == bus.MODULE_SHUTDOWN:
            target_pid = (msg.get("payload") or {}).get("target_pid")
            if target_pid is not None and target_pid != os.getpid():
                return
        self._deliver_to_inbound(msg)

    def _deliver_to_inbound(self, msg: dict) -> None:
        with self._inbound_lock:
            if len(self._inbound) >= self._inbound_capacity:
                # Drop oldest — match broker's eviction semantics so worker
                # doesn't accumulate stale state when it can't keep up
                self._inbound.popleft()
            self._inbound.append(msg)
            self._wake_cond.notify_all()


class SocketQueue:
    """Drop-in stand-in for multiprocessing.Queue / queue.Queue used in worker code. Wraps a BusSocketClient's
    inbound deque + event so .get() blocks just like the previous mp.Queue.
    """

    __slots__ = ("_client",)

    def __init__(self, client: BusSocketClient) -> None:
        self._client = client

    def get(self, timeout: Optional[float] = None) -> dict:
        """Block until a message is available; raise queue.Empty on timeout."""
        client = self._client
        deadline = time.time() + timeout if timeout is not None else None
        predicate = lambda: bool(client._inbound) or client._stop_event.is_set()
        with client._inbound_lock:
            if deadline is None:
                client._wake_cond.wait_for(predicate)
            else:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise QueueEmpty()
                if not client._wake_cond.wait_for(predicate, timeout=remaining):
                    raise QueueEmpty()
            # Predicate matched. Drain data if any; otherwise stop signal won.
            if client._inbound:
                return client._inbound.popleft()
            raise QueueEmpty()

    def get_nowait(self) -> dict:
        with self._client._inbound_lock:
            if not self._client._inbound:
                raise QueueEmpty()
            return self._client._inbound.popleft()

    def put_nowait(self, msg: dict) -> None:
        """Outbound — publish via broker. Worker's bus.publish API."""
        self._client.publish(msg)

    def put(self, msg: dict, timeout: Optional[float] = None) -> None:
        """Outbound. timeout is ignored (broker-side queue is bounded; we do not wait for ack — same fire-and-forget
        semantics as mp.Queue.put_nowait the worker code already uses).
        """
        self._client.publish(msg)

    def qsize(self) -> int:
        with self._client._inbound_lock:
            return len(self._client._inbound)

    def empty(self) -> bool:
        return self.qsize() == 0

