"""SynthesisWriter — the single in-process persistence authority (Option C)."""

from __future__ import annotations

import collections
import contextlib
import logging
import sys
import queue
import threading
import time
from concurrent.futures import Future
from typing import Any, Callable, Optional

from titan_hcl._phase_c_constants import (
    SYNTHESIS_WRITER_BATCH_DEADLINE_S,
    SYNTHESIS_WRITER_BATCH_SLICE,
    SYNTHESIS_WRITER_BULK_STARVATION_S,
    SYNTHESIS_WRITER_BULK_WATERMARK,
    SYNTHESIS_WRITER_QUEUE_MAX,
    SYNTHESIS_WRITER_READ_DEADLINE_S,
    SYNTHESIS_WRITER_WRITE_DEADLINE_S,
)

logger = logging.getLogger(__name__)

READ = "READ"      # mutates no handle → cancellable on deadline, sheddable
WRITE = "WRITE"    # mutates a handle  → NEVER cancelled, skipped or shed
BULK = "BULK"      # periodic, deferrable → admission-controlled, yields to interactive
OP_CLASSES = (READ, WRITE, BULK)

#: Per-class deadline. WRITE is longer than READ because a write that is
#: merely slow must not be reported as failed while the queue drains normally.
_DEADLINE = {
    READ: SYNTHESIS_WRITER_READ_DEADLINE_S,
    WRITE: SYNTHESIS_WRITER_WRITE_DEADLINE_S,
    BULK: SYNTHESIS_WRITER_WRITE_DEADLINE_S,
}


_lane_ctx = threading.local()


@contextlib.contextmanager
def bulk_lane():
    """Mark every WRITE submitted from THIS thread as BULK for the block."""
    prev = getattr(_lane_ctx, "op_class", None)
    _lane_ctx.op_class = BULK
    try:
        yield
    finally:
        _lane_ctx.op_class = prev


def _effective_class(op_class: str) -> str:
    if op_class == WRITE and getattr(_lane_ctx, "op_class", None) == BULK:
        return BULK
    return op_class


def _caller_label(depth: int = 2) -> str:
    """Derive `module.qualname` of the code that submitted this op."""
    try:
        f = sys._getframe(depth)
        code = f.f_code
        mod = str(f.f_globals.get("__name__", "?")).rsplit(".", 1)[-1]
        return f"{mod}.{getattr(code, 'co_qualname', code.co_name)}"
    except Exception:  # noqa: BLE001 — a label is never worth an exception
        return "?"


class BatchResult:
    """Outcome of ONE `submit_batch` unit."""

    __slots__ = ("ok_slices", "failed_slices", "ok_rows", "errors")

    def __init__(self, ok_slices: int, failed_slices: int, ok_rows: int,
                 errors: list) -> None:
        self.ok_slices = ok_slices
        self.failed_slices = failed_slices
        self.ok_rows = ok_rows
        self.errors = errors

    def __repr__(self) -> str:
        return (f"BatchResult(ok_slices={self.ok_slices}, "
                f"failed_slices={self.failed_slices}, ok_rows={self.ok_rows}, "
                f"errors={len(self.errors)})")


class _ActiveBatch:
    """The single in-flight batch. `items` are RAW ROWS; `apply(slice) -> int` is how the caller applies one slice
    and reports rows written.
    """

    __slots__ = ("items", "apply", "pos", "op_class", "label", "fut",
                 "ok_slices", "failed_slices", "ok_rows", "errors", "on_error")

    def __init__(self, items, apply, op_class, label, fut, on_error):
        self.items = items
        self.apply = apply
        self.pos = 0
        self.op_class = op_class
        self.label = label
        self.fut = fut
        self.on_error = on_error
        self.ok_slices = 0
        self.failed_slices = 0
        self.ok_rows = 0
        self.errors: list = []

    def remaining(self) -> int:
        return max(0, len(self.items) - self.pos)


class WriterQueueFull(RuntimeError):
    """Admission refused: the queue is at its bound."""

# Default timeout for submit_sync / flush. Generous: the writer only does fast
# native ops (SQL execute, faiss.add) — never LLM/compute (that stays on the
# caller thread). A blocked submit_sync beyond this is a real bug, not slowness.
DEFAULT_SYNC_TIMEOUT_S = 30.0

BOOT_SYNC_TIMEOUT_S = 90.0

# Sentinel enqueued by close() to stop the drain loop after all prior ops run.
_STOP = object()

#: Marker from `_next_item()` meaning "run the next slice of the active
#: batch" — the batch lives in its own slot, not in either lane.
_BATCH_SLICE = object()


class WriterQueueTimeout(TimeoutError):
    """A ``submit_sync`` gave up waiting for the single writer thread."""


class WriterThreadViolation(RuntimeError):
    """Raised when a guarded native handle is touched off the writer thread."""


class SynthesisWriter:
    """Single-thread serial executor for all synthesis native-handle ops."""

    def __init__(self, name: str = "", maxsize: int = 0) -> None:
        self._name = name
        self._q_interactive: "collections.deque[Any]" = collections.deque()
        self._q_bulk: "collections.deque[Any]" = collections.deque()
        #: Bound. `maxsize=0` (the old unbounded default) now means "use the
        # bound", never "unbounded" — an unbounded queue is the defect.
        self._maxsize = int(maxsize) if maxsize and maxsize > 0 else int(SYNTHESIS_WRITER_QUEUE_MAX)
        self._stopping = False
        self._last_bulk_run = time.monotonic()
        self._batch: Optional["_ActiveBatch"] = None
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._submitted = 0
        self._completed = 0
        self._peak_depth = 0
        self._timeouts = 0
        self._abandoned_ran = 0
        self._abandoned_skipped = 0   # READs the caller gave up on, not executed
        self._rejected = 0            # admission refusals (WriterQueueFull)
        self._bulk_promoted = 0       # anti-starvation promotions
        self._service_s = 0.0         # cumulative time the thread spent RUNNING ops
        self._service_max_s = 0.0     # slowest single op
        self._busy_since = time.monotonic()
        self._op_stats: "dict[str, list]" = {}
        self._thread = threading.Thread(
            target=self._run, name=f"synthesis-writer-{name}", daemon=True)
        self._thread_ident: Optional[int] = None
        self._started = False
        self._closed = threading.Event()
        # Set by the thread once it is live, so start() can hand back a writer
        # whose _thread_ident is populated for the guard proxy.
        self._ready = threading.Event()

    # ── lifecycle ──────────────────────────────────────────────────────
    def start(self) -> "SynthesisWriter":
        if self._started:
            return self
        self._started = True
        self._thread.start()
        # Block until the thread records its ident — guard proxies created
        # before this returns will then have a valid writer-thread ident.
        self._ready.wait(timeout=5.0)
        return self

    # ── observables ────────────────────────────────────────────────────
    def _depth_locked(self) -> int:
        return len(self._q_interactive) + len(self._q_bulk)

    def stats(self) -> dict:
        """Current queue observables. Cheap, lock-guarded, side-effect free."""
        with self._lock:
            return {
                "depth": self._depth_locked(),
                "depth_interactive": len(self._q_interactive),
                "depth_bulk": len(self._q_bulk),
                "peak_depth": self._peak_depth,
                "submitted": self._submitted,
                "completed": self._completed,
                "timeouts": self._timeouts,
                "abandoned_ran": self._abandoned_ran,
                "abandoned_skipped": self._abandoned_skipped,
                "rejected": self._rejected,
                "bulk_promoted": self._bulk_promoted,
                "maxsize": self._maxsize,
                "utilisation": round(
                    self._service_s / max(1e-9, time.monotonic() - self._busy_since), 3),
                "service_total_s": round(self._service_s, 1),
                "service_max_s": round(self._service_max_s, 2),
                "service_mean_ms": round(
                    1000.0 * self._service_s / max(1, self._completed), 1),
                # The instrument that names the culprit: which labelled op
                # actually consumed the thread, by TOTAL time (what starves
                # everyone) and by MAX (the single worst stall).
                "top_by_total": self._top_locked(1),
                "top_by_max": self._top_locked(2),
            }

    def _top_locked(self, idx: int, n: int = 3) -> str:
        """Render the n worst labels by `idx` (1=total_s, 2=max_s). Caller holds the lock."""
        items = sorted(self._op_stats.items(), key=lambda kv: kv[1][idx],
                       reverse=True)[:n]
        return " ".join(
            f"{k}({v[0]}x,{v[idx]:.1f}s)" for k, v in items) or "-"

    def _admit(self, item: tuple, op_class: str) -> int:
        """Enqueue `item` or raise WriterQueueFull. Returns the new depth."""
        with self._cv:
            depth = self._depth_locked()
            if depth >= self._maxsize:
                self._rejected += 1
                raise WriterQueueFull(
                    f"synthesis writer {self._name!r} queue is FULL "
                    f"({depth}/{self._maxsize}); refusing a {op_class} op. "
                    f"rejected={self._rejected} peak={self._peak_depth}")
            if op_class == BULK and depth >= SYNTHESIS_WRITER_BULK_WATERMARK:
                # BULK is periodic and self-correcting: dropping one cycle is
                # safe, letting it queue behind itself starves interactive work.
                self._rejected += 1
                raise WriterQueueFull(
                    f"synthesis writer {self._name!r} above the BULK watermark "
                    f"({depth}/{SYNTHESIS_WRITER_BULK_WATERMARK}); deferring "
                    f"this periodic op to the next cycle. rejected={self._rejected}")
            (self._q_bulk if op_class == BULK else self._q_interactive).append(item)
            self._submitted += 1
            depth = self._depth_locked()
            if depth > self._peak_depth:
                self._peak_depth = depth
            self._cv.notify()
            return depth

    def _next_item(self) -> Optional[tuple]:
        """Block until work exists, then pick a lane. None ⇒ stop."""
        with self._cv:
            # The batch MUST be part of the wake predicate: with only a batch
            # active and both lanes empty, omitting it parks the writer thread
            # forever and the caller's future never resolves.
            while (not self._q_interactive and not self._q_bulk
                   and self._batch is None and not self._stopping):
                self._cv.wait()
            if (self._stopping and not self._q_interactive
                    and not self._q_bulk and self._batch is None):
                return None
            starved = (time.monotonic() - self._last_bulk_run) >= SYNTHESIS_WRITER_BULK_STARVATION_S
            if self._q_bulk and starved:
                if self._q_interactive or self._batch is not None:
                    self._bulk_promoted += 1
                self._last_bulk_run = time.monotonic()
                return self._q_bulk.popleft()
            if self._q_interactive:
                return self._q_interactive.popleft()
            if self._batch is not None and self._batch.remaining():
                return _BATCH_SLICE
            if self._q_bulk:
                self._last_bulk_run = time.monotonic()
                return self._q_bulk.popleft()
            return None

    def _run(self) -> None:
        self._thread_ident = threading.get_ident()
        self._ready.set()
        while True:
            item = self._next_item()
            if item is None:
                return
            if item is _BATCH_SLICE:
                self._run_batch_slice()
                continue
            try:
                fn, fut, op_class, label = item
                if fut is not None and getattr(fut, "_titan_abandoned", False):
                    if op_class == READ:
                        with self._lock:
                            self._abandoned_skipped += 1
                        continue
                    # WRITE / BULK: the caller gave up, the WORK MUST NOT.
                    # Dropping an enqueued write is silent data loss.
                    with self._lock:
                        self._abandoned_ran += 1
                _t_op = time.monotonic()
                try:
                    result = fn()
                    if fut is not None:
                        fut.set_result(result)
                except BaseException as exc:  # noqa: BLE001 — surface ALL failures
                    if fut is not None:
                        fut.set_exception(exc)
                    else:
                        # Fire-and-forget op failed: NEVER swallow (the json
                        # NameError + consolidation SQL bugs hid for weeks
                        # exactly this way). directive_error_visibility.
                        logger.warning(
                            "[synthesis_writer:%s] queued op failed: %s",
                            self._name, exc, exc_info=True)
            finally:
                _dur = time.monotonic() - _t_op
                with self._lock:
                    self._completed += 1
                    self._service_s += _dur
                    if _dur > self._service_max_s:
                        self._service_max_s = _dur
                    _st = self._op_stats.get(label)
                    if _st is None:
                        self._op_stats[label] = [1, _dur, _dur]
                    else:
                        _st[0] += 1
                        _st[1] += _dur
                        if _dur > _st[2]:
                            _st[2] = _dur

    def _run_batch_slice(self) -> None:
        """Apply ONE slice of the active batch, on the writer thread."""
        b = self._batch
        if b is None:
            return
        chunk = b.items[b.pos: b.pos + int(SYNTHESIS_WRITER_BATCH_SLICE)]
        b.pos += len(chunk)
        _t_op = time.monotonic()
        try:
            wrote = b.apply(chunk)
            b.ok_slices += 1
            b.ok_rows += int(wrote) if isinstance(wrote, int) else len(chunk)
        except BaseException as exc:  # noqa: BLE001 — surface ALL failures
            b.failed_slices += 1
            if len(b.errors) < 20:
                b.errors.append(str(exc)[:200])
            logger.warning(
                "[synthesis_writer:%s] batch %s slice at %d failed: %s",
                self._name, b.label, b.pos - len(chunk), exc, exc_info=True)
            if b.on_error == "abort":
                b.pos = len(b.items)
        finally:
            _dur = time.monotonic() - _t_op
            with self._lock:
                self._completed += 1
                self._service_s += _dur
                if _dur > self._service_max_s:
                    self._service_max_s = _dur
                _st = self._op_stats.get(b.label)
                if _st is None:
                    self._op_stats[b.label] = [1, _dur, _dur]
                else:
                    _st[0] += 1
                    _st[1] += _dur
                    if _dur > _st[2]:
                        _st[2] = _dur
        if b.remaining() == 0:
            with self._cv:
                self._batch = None
            b.fut.set_result(BatchResult(b.ok_slices, b.failed_slices,
                                         b.ok_rows, b.errors))

    def close(self, timeout: float = 10.0) -> None:
        """Stop accepting ops, drain everything already queued, join the thread. Submit any final CHECKPOINT/close ops
        BEFORE calling this.
        """
        if not self._started or self._closed.is_set():
            return
        self._closed.set()
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            st = self.stats()
            logger.warning(
                "[synthesis_writer:%s] close(%.1fs) TIMED OUT with %d op(s) "
                "still queued (interactive=%d bulk=%d) — they will NOT run. "
                "Report this rather than raising the timeout.",
                self._name, timeout, st["depth"],
                st["depth_interactive"], st["depth_bulk"])

    # ── submission API ─────────────────────────────────────────────────
    def on_writer_thread(self) -> bool:
        return threading.get_ident() == self._thread_ident

    def _assert_on_thread(self, what: str) -> None:
        if threading.get_ident() != self._thread_ident:
            raise WriterThreadViolation(
                f"{what} called off the synthesis writer thread "
                f"(current={threading.current_thread().name!r}). "
                f"Route it through SynthesisWriter.submit()/submit_sync().")

    def submit(self, fn: Callable[[], Any], op_class: str = WRITE,
               label: str = "?") -> None:
        """Fire-and-forget: enqueue fn() to run on the writer thread. Returns immediately. Op failures are logged at WARN
        (never swallowed).
        """
        if self._closed.is_set():
            raise RuntimeError("SynthesisWriter is closed — submit rejected")
        op_class = _effective_class(op_class)
        if label == "?":
            label = _caller_label(2)
        self._admit((fn, None, op_class, label), op_class)

    def submit_sync(self, fn: Callable[[], Any],
                    timeout: Optional[float] = None,
                    op_class: str = WRITE,
                    label: str = "?") -> Any:
        """Enqueue fn() and BLOCK until the writer runs it; returns its result or re-raises its exception. If already on
        the writer thread, run inline to avoid deadlock.
        """
        if op_class not in OP_CLASSES:
            raise ValueError(f"unknown op_class {op_class!r}; expected one of {OP_CLASSES}")
        op_class = _effective_class(op_class)
        if label == "?":
            label = _caller_label(2)
        if self.on_writer_thread():
            return fn()
        if self._closed.is_set():
            raise RuntimeError("SynthesisWriter is closed — submit_sync rejected")
        deadline = _DEADLINE[op_class] if timeout is None else float(timeout)
        fut: "Future[Any]" = Future()
        depth = self._admit((fn, fut, op_class, label), op_class)
        try:
            return fut.result(timeout=deadline)
        except TimeoutError:
            if fut.done():
                # The OP ITSELF raised TimeoutError and Future.result re-raised
                # it — that is the op's failure, not queue starvation.
                # Misreporting it would invent a backlog that does not exist.
                raise
            fut._titan_abandoned = True          # type: ignore[attr-defined]
            with self._lock:
                self._timeouts += 1
            st = self.stats()
            logger.warning(
                "[synthesis_writer:%s] submit_sync(%s) MISSED ITS DEADLINE after "
                "%.1fs — depth_at_submit=%d depth_now=%d (interactive=%d bulk=%d) "
                "peak=%d timeouts=%d abandoned_ran=%d abandoned_skipped=%d "
                "rejected=%d util=%.2f mean_op=%.0fms max_op=%.1fs | top_total=[%s] top_max=[%s]. %s",
                self._name, op_class, deadline, depth, st["depth"],
                st["depth_interactive"], st["depth_bulk"], st["peak_depth"],
                st["timeouts"], st["abandoned_ran"], st["abandoned_skipped"],
                st["rejected"], st["utilisation"], st["service_mean_ms"],
                st["service_max_s"], st["top_by_total"], st["top_by_max"],
                "The op is ABANDONED and will be skipped (READ mutates nothing)."
                if op_class == READ else
                "The op is NOT cancelled and WILL still run — dropping a queued write is silent data loss.")
            raise WriterQueueTimeout(
                f"synthesis writer {self._name!r} did not run a {op_class} op "
                f"within {deadline:.1f}s (depth_at_submit={depth} "
                f"depth_now={st['depth']} peak={st['peak_depth']} "
                f"timeouts={st['timeouts']}); "
                + ("op abandoned" if op_class == READ else "op remains queued")
            ) from None

    def submit_batch(self, items: list, apply: Callable[[list], int],
                     op_class: str = WRITE,
                     on_error: str = "continue",
                     label: str = "?") -> "Future":
        """Submit bulk work as ONE unit; the WRITER decides how to slice it."""
        if op_class not in OP_CLASSES:
            raise ValueError(
                f"unknown op_class {op_class!r}; expected one of {OP_CLASSES}")
        if self._closed.is_set():
            raise RuntimeError("SynthesisWriter is closed — submit_batch rejected")
        if label == "?":
            label = _caller_label(2)
        fut: "Future" = Future()
        with self._cv:
            if self._batch is not None:
                self._rejected += 1
                raise WriterQueueFull(
                    f"synthesis writer {self._name!r} already has an active "
                    f"batch ({self._batch.label}, {self._batch.remaining()} "
                    f"items left); refusing a second. rejected={self._rejected}")
            self._batch = _ActiveBatch(list(items), apply, op_class, label,
                                       fut, on_error)
            self._submitted += 1
            self._cv.notify()
        return fut

    def flush(self, timeout: Optional[float] = None) -> None:
        """Barrier: block until every op enqueued before this call has run. Used between the judge and miner dream passes
        so the judge's scored_by writes are durably visible before the miner reads.
        """
        self.submit_sync(lambda: None, timeout=timeout, op_class=WRITE)


class InlineWriter:
    """Synchronous, thread-less SynthesisWriter implementation."""

    def start(self) -> "InlineWriter":
        return self

    def on_writer_thread(self) -> bool:
        return True

    def _assert_on_thread(self, what: str) -> None:
        # No-op: an inline writer runs ops on the caller thread, so any thread
        # is "the writer thread". Keeps guard_conn() usable in single-threaded
        # tests without a real writer thread.
        return None

    def submit(self, fn: Callable[[], Any], op_class: str = WRITE,
               label: str = "?") -> None:
        fn()

    def submit_sync(self, fn: Callable[[], Any],
                    timeout: Optional[float] = None,
                    op_class: str = WRITE,
                    label: str = "?") -> Any:
        return fn()

    def submit_batch(self, items: list, apply: Callable[[list], int],
                     op_class: str = WRITE,
                     on_error: str = "continue",
                     label: str = "?") -> "Future":
        """Interface parity with SynthesisWriter — REQUIRED, not optional."""
        fut: "Future" = Future()
        ok_slices = failed_slices = ok_rows = 0
        errors: list = []
        step = int(SYNTHESIS_WRITER_BATCH_SLICE)
        for i in range(0, len(items), step):
            chunk = items[i:i + step]
            try:
                wrote = apply(chunk)
                ok_slices += 1
                ok_rows += int(wrote) if isinstance(wrote, int) else len(chunk)
            except Exception as exc:  # noqa: BLE001
                failed_slices += 1
                if len(errors) < 20:
                    errors.append(str(exc)[:200])
                if on_error == "abort":
                    break
        fut.set_result(BatchResult(ok_slices, failed_slices, ok_rows, errors))
        return fut

    def flush(self, timeout: Optional[float] = None) -> None:
        return None

    def close(self, timeout: float = 10.0) -> None:
        return None

    def stats(self) -> dict:
        """Interface parity with SynthesisWriter. An inline writer runs every op on the calling thread, so it can never
        build a backlog — the depths are structurally zero, not merely untracked.
        """
        return {"depth": 0, "depth_interactive": 0, "depth_bulk": 0,
                "peak_depth": 0, "submitted": 0, "completed": 0,
                "timeouts": 0, "abandoned_ran": 0, "abandoned_skipped": 0,
                "rejected": 0, "bulk_promoted": 0, "maxsize": 0,
                "utilisation": 0.0, "service_total_s": 0.0,
                "service_max_s": 0.0, "service_mean_ms": 0.0,
                "top_by_total": "-", "top_by_max": "-"}


def resolve_writer(writer: Any) -> Any:
    """Return ``writer`` if provided, else a fresh :class:`InlineWriter`. Stores use this so a test that omits the
    writer still gets a working (synchronous) one, while production injects the threaded writer.
    """
    return writer if writer is not None else InlineWriter()


def on_writer(method_or_class: Any = None, **_kw: Any) -> Callable:
    """Decorator: run a store method on its ``self._writer`` thread."""
    import functools

    def _wrap(method: Callable, op_class: str) -> Callable:
        @functools.wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            w = getattr(self, "_db_writer", None) or self._writer
            return w.submit_sync(lambda: method(self, *args, **kwargs),
                                 op_class=op_class,
                                 label=getattr(method, "__qualname__",
                                               method.__name__))
        wrapper._titan_op_class = op_class      # type: ignore[attr-defined]
        return wrapper

    if callable(method_or_class):               # bare @on_writer
        return _wrap(method_or_class, WRITE)

    op_class = method_or_class or WRITE         # @on_writer(READ) / @on_writer()
    if op_class not in OP_CLASSES:
        raise ValueError(
            f"@on_writer got {op_class!r}; expected one of {OP_CLASSES}")
    return lambda m: _wrap(m, op_class)


class _GuardedConn:
    """Thread-guard proxy over a DuckDB/Kuzu Connection."""

    __slots__ = ("_writer", "_conn")

    def __init__(self, writer: SynthesisWriter, conn: Any) -> None:
        object.__setattr__(self, "_writer", writer)
        object.__setattr__(self, "_conn", conn)

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        self._writer._assert_on_thread("Connection.execute")
        return self._conn.execute(*args, **kwargs)

    def executemany(self, *args: Any, **kwargs: Any) -> Any:
        self._writer._assert_on_thread("Connection.executemany")
        return self._conn.executemany(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._conn, name, value)


def guard_conn(writer: SynthesisWriter, conn: Any) -> Any:
    """Wrap a DuckDB/Kuzu connection so any off-writer-thread ``execute`` raises WriterThreadViolation. Hand the
    guarded object to the stores; they may hold the reference freely — it can only be *invoked* inside a writer
    closure.
    """
    return _GuardedConn(writer, conn)
