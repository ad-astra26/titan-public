"""Memory worker dispatch infrastructure —."""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import logging
import queue
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Hashable, Optional

logger = logging.getLogger(__name__)

WRITE_OUT_LIMIT_S = 8.0     # at the end of the module, for what still waits to be written


# ── — query LRU+TTL cache ────────────────────────────


class QueryCache:
    """Thread-safe LRU+TTL cache for memory_worker `query` action results."""

    def __init__(self, maxsize: int = 256, ttl_s: float = 60.0) -> None:
        if maxsize <= 0:
            raise ValueError("QueryCache maxsize must be > 0")
        if ttl_s <= 0:
            raise ValueError("QueryCache ttl_s must be > 0")
        self._maxsize = maxsize
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._store: "OrderedDict[Hashable, tuple[float, Any]]" = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key: Hashable) -> Optional[Any]:
        """Return cached value or None on miss / expiry."""
        now = time.time()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            ts, value = entry
            if now - ts > self._ttl_s:
                # Expired — drop and miss.
                self._store.pop(key, None)
                self._misses += 1
                return None
            # LRU touch: move to end (most-recently-used).
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: Hashable, value: Any) -> None:
        now = time.time()
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = (now, value)
                return
            self._store[key] = (now, value)
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)  # evict LRU
                self._evictions += 1

    def invalidate(self) -> int:
        """Drop every entry. Returns count cleared. Used after writes if the worker wants strict consistency ( uses TTL-
        only by default; this is here for tests + future use).
        """
        with self._lock:
            n = len(self._store)
            self._store.clear()
            return n

    def stats(self) -> dict:
        with self._lock:
            return {
                "size": len(self._store),
                "maxsize": self._maxsize,
                "ttl_s": self._ttl_s,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": (
                    self._hits / (self._hits + self._misses)
                    if (self._hits + self._misses) > 0 else 0.0
                ),
            }



READ_ACTIONS = frozenset({
    "query",
    "fetch_mempool",
    "fetch_mempool_observatory",
    "top_memories",
    "top_memories_observatory",
    "topology",
    "knowledge_graph",
    "count",
    "status",
    "find_pending_confirmation_nodes",
    "graph_completion_search",
    "query_user_memories",
})

WRITE_ACTIONS = frozenset({
})

SPECIAL_ACTIONS = frozenset({
    "run_meditation",
})


# ── Per-thread asyncio loop registry ───────────────────────────────────────

_thread_local = threading.local()


def ensure_thread_loop() -> asyncio.AbstractEventLoop:
    """Return the asyncio event loop owned by the calling thread."""
    loop = getattr(_thread_local, "loop", None)
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        _thread_local.loop = loop
    return loop


def close_thread_loop() -> None:
    """Close the calling thread's asyncio loop (called from pool shutdown)."""
    loop = getattr(_thread_local, "loop", None)
    if loop is not None and not loop.is_closed():
        try:
            loop.close()
        except Exception:
            pass
    _thread_local.loop = None


# ── In-flight rid registry ─────────────────────────────────────────────────

class InFlightRegistry:
    """Routes RESPONSE messages to threads waiting on bus.request round-trips."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._futures: dict[str, Future] = {}

    def register(self, rid: str) -> Future:
        if not rid:
            raise ValueError("InFlightRegistry.register requires non-empty rid")
        fut: Future = Future()
        with self._lock:
            if rid in self._futures:
                raise RuntimeError(
                    f"InFlightRegistry: rid already in-flight: {rid}")
            self._futures[rid] = fut
        return fut

    def resolve(self, msg: dict) -> bool:
        """Return True if msg matches an in-flight rid."""
        rid = msg.get("rid")
        if not rid:
            return False
        with self._lock:
            fut = self._futures.pop(rid, None)
        if fut is None:
            return False
        try:
            fut.set_result(msg)
        except concurrent.futures.InvalidStateError:
            # Future was already cancelled/resolved; nothing more to do.
            pass
        return True

    def cancel(self, rid: str) -> None:
        """Drop a registered rid without resolving its Future. Used when the waiting thread times out and no longer cares
        about the response.
        """
        with self._lock:
            self._futures.pop(rid, None)

    def in_flight_count(self) -> int:
        with self._lock:
            return len(self._futures)


# ── Worker context bundle ──────────────────────────────────────────────────

@dataclasses.dataclass
class WorkerContext:
    """State passed to every action handler."""
    memory: object              # TieredMemoryGraph (avoid import cycle)
    send_queue: object          # multiprocessing.Queue
    name: str                   # "memory"
    config: dict
    in_flight: InFlightRegistry
    write_lock: threading.RLock
    query_cache: Optional["QueryCache"] = None


# ── Action router ──────────────────────────────────────────────────────────

# Type alias: an action handler takes (msg, ctx) and returns None.
ActionHandler = Callable[[dict, WorkerContext], None]


class ActionRouter:
    """Dispatches incoming worker messages to the right thread / pool."""

    def __init__(
        self,
        ctx: WorkerContext,
        handle_query: ActionHandler,
        handle_memory_add: ActionHandler,
        handle_mempool_add: ActionHandler,
        handle_memory_ingest_request: Optional[ActionHandler] = None,
        handle_reinforce_node: Optional[ActionHandler] = None,
        handle_tick_confirmation: Optional[ActionHandler] = None,
        max_read_workers: int = 8,
    ) -> None:
        self.ctx = ctx
        self._handle_query = handle_query
        self._handle_memory_add = handle_memory_add
        self._handle_mempool_add = handle_mempool_add
        self._handle_memory_ingest_request = handle_memory_ingest_request
        self._handle_reinforce_node = handle_reinforce_node
        self._handle_tick_confirmation = handle_tick_confirmation

        self._read_pool = ThreadPoolExecutor(
            max_workers=max_read_workers,
            thread_name_prefix="mem-read",
            initializer=ensure_thread_loop,
        )
        self._writer_pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="mem-write",
            initializer=ensure_thread_loop,
        )
        self._to_write: set = set()

        # Meditation: dedicated thread + dedicated queue. Lazy spawn on
        # first run_meditation call (saves resources when meditation isn't
        # requested in this worker lifetime).
        self._meditation_thread: Optional[threading.Thread] = None
        self._meditation_queue: queue.Queue = queue.Queue()
        self._meditation_stop = threading.Event()

    # ── Public API ─────────────────────────────────────────────────────

    def dispatch(self, msg: dict) -> None:
        """Route a single message to the right pool / thread."""
        # Import bus lazily to avoid cycles + per the lazy-imports rule.
        from titan_hcl import bus

        msg_type = msg.get("type", "")

        if msg_type == bus.MEMORY_ADD:
            self._write(self._handle_memory_add, msg)
            return
        if msg_type == bus.MEMORY_INGEST_REQUEST:
            if self._handle_memory_ingest_request is None:
                logger.warning(
                    "[MemoryDispatch] MEMORY_INGEST_REQUEST received but no "
                    "handler registered — dropping (router was constructed "
                    "without handle_memory_ingest_request kwarg)")
                return
            self._write(self._handle_memory_ingest_request, msg)
            return
        if msg_type == bus.MEMORY_MEMPOOL_ADD:
            self._write(self._handle_mempool_add, msg)
            return
        if msg_type == bus.MEMORY_REINFORCE_NODE:
            if self._handle_reinforce_node is not None:
                self._write(self._handle_reinforce_node, msg)
            return
        if msg_type == bus.MEMORY_TICK_CONFIRMATION:
            if self._handle_tick_confirmation is not None:
                self._write(self._handle_tick_confirmation, msg)
            return
        if msg_type == bus.QUERY:
            payload = msg.get("payload", {}) or {}
            action = payload.get("action", "")
            pool = self._select_pool(action)
            if pool == "meditation":
                self._ensure_meditation_thread()
                self._meditation_queue.put(msg)
                return
            if pool == "write":
                self._write(self._handle_query, msg)
                return
            if pool == "read":
                self._read_pool.submit(
                    self._safe_run, self._handle_query, msg)
                return
            # Unknown action — send error response so caller doesn't wait
            # for its timeout. Don't import _send_response (cycle); build the
            # response shape inline.
            self._send_error_response(
                msg, f"unknown action: {action}")
            return

        logger.warning(
            "[MemoryDispatch] router.dispatch called for unhandled msg_type=%s "
            "(main loop should handle this inline)",
            msg_type)

    def _write(self, handler: ActionHandler, msg: dict) -> None:
        """Hand something to the one writing thread, and remember it until it is written."""
        waiting = self._writer_pool.submit(self._safe_run, handler, msg)
        self._to_write.add(waiting)
        waiting.add_done_callback(self._to_write.discard)

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop accepting new work, write what still waits, and join all threads/pools."""
        logger.info("[MemoryDispatch] shutdown starting")
        # Stop meditation thread (queue sentinel) before pools so it
        # doesn't continue to enqueue writes onto a closing pool.
        self._meditation_stop.set()
        try:
            self._meditation_queue.put_nowait(None)
        except Exception:
            pass
        if self._meditation_thread is not None:
            self._meditation_thread.join(timeout=timeout)
            if self._meditation_thread.is_alive():
                logger.warning(
                    "[MemoryDispatch] meditation thread did not stop in %.1fs",
                    timeout)

        # A question nobody will hear the answer to is dropped; a memory is not. What is running ends by itself: to break it off
        # would leave the search index half written.
        self._read_pool.shutdown(wait=False, cancel_futures=True)
        waiting = set(self._to_write)
        if waiting:
            logger.info("[MemoryDispatch] %d writes still wait; they are done first", len(waiting))
            lost = concurrent.futures.wait(waiting, timeout=WRITE_OUT_LIMIT_S).not_done
            if lost:
                logger.error("[MemoryDispatch] %d of %d writes were not done within %.0f s and are lost", len(lost), len(waiting), WRITE_OUT_LIMIT_S)
        self._writer_pool.shutdown(wait=True, cancel_futures=True)
        self._read_pool.shutdown(wait=True)
        logger.info("[MemoryDispatch] shutdown complete")

    # ── Introspection (used by tests + diagnostics) ────────────────────

    @staticmethod
    def classify(action: str) -> str:
        """Pure classification — returns 'read', 'write', 'meditation', or 'unknown'."""
        if action in SPECIAL_ACTIONS:
            return "meditation"
        if action in WRITE_ACTIONS:
            return "write"
        if action in READ_ACTIONS:
            return "read"
        return "unknown"

    def _select_pool(self, action: str) -> str:
        return self.classify(action)

    # ── Internals ──────────────────────────────────────────────────────

    def _safe_run(self, handler: ActionHandler, msg: dict) -> None:
        """Pool-submitted wrapper that swallows handler exceptions so a single bad message can't poison a pool worker.
        Handlers are expected to send their own RESPONSE; on uncaught exception we send an error response so the
        caller doesn't hang on timeout.
        """
        try:
            handler(msg, self.ctx)
        except Exception as e:
            logger.error(
                "[MemoryDispatch] handler raised for msg_type=%s action=%s: %s",
                msg.get("type"),
                (msg.get("payload") or {}).get("action"),
                e, exc_info=True)
            self._send_error_response(msg, f"handler error: {type(e).__name__}: {e}")

    def _send_error_response(self, msg: dict, error: str) -> None:
        """Send a RESPONSE with `{"error": ...}` payload directly via the send_queue. Avoids importing
        memory_worker._send_response (cycle).
        """
        from titan_hcl import bus
        import time as _time
        rid = msg.get("rid")
        src = msg.get("src", "")
        try:
            self.ctx.send_queue.put_nowait({
                "type": bus.RESPONSE,
                "src": self.ctx.name,
                "dst": src,
                "ts": _time.time(),
                "rid": rid,
                "payload": {"error": error},
            })
        except Exception:
            from titan_hcl.bus import record_send_drop
            record_send_drop(self.ctx.name, src, bus.RESPONSE)

    def _ensure_meditation_thread(self) -> None:
        if self._meditation_thread is not None and self._meditation_thread.is_alive():
            return
        self._meditation_stop.clear()
        self._meditation_thread = threading.Thread(
            target=self._meditation_loop,
            name="mem-meditation",
            daemon=True,
        )
        self._meditation_thread.start()
        logger.info("[MemoryDispatch] meditation thread spawned (lazy)")

    def _meditation_loop(self) -> None:
        """Acquires its own asyncio loop on first iteration."""
        ensure_thread_loop()
        while not self._meditation_stop.is_set():
            try:
                msg = self._meditation_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if msg is None:
                # Shutdown sentinel
                break
            self._safe_run(self._handle_query, msg)
