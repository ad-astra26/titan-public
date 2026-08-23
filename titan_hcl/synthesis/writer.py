"""SynthesisWriter — the single in-process persistence authority (Option C).

Root cause this closes (AUDIT_synthesis_engine_crashloop_concurrency_20260602.md):
the synthesis_worker shared ONE non-thread-safe ``duckdb.Connection`` (plus the
Kuzu spine graph and the FAISS shards) across six daemon threads guarded by
disjoint per-store locks. DuckDB/Kuzu/FAISS handles are NOT thread-safe;
concurrent ``.execute()`` from two threads corrupts native memory → SIGSEGV →
guardian respawn → crash-loop. The sole-writer invariants (INV-Syn-3/7/8/16/19)
were honored at the PROCESS level but violated at the THREAD level.

The fix realizes "sole writer" at the THREAD level: ONE writer thread is the
sole *invoker* of every native handle. All other threads (recv, recompute, the
dream orchestrator) submit closures; the writer drains them serially. Because a
single thread can never call ``.execute()`` concurrently with itself, the race
is impossible BY CONSTRUCTION — and there are no locks, so there is no
lock-ordering deadlock surface (the failure mode a multi-lock fix would carry).

Enforcement, not convention: connections are handed out via :func:`guard_conn`,
a thin proxy that raises ``WriterThreadViolation`` if ``.execute()`` is called
off the writer thread. A forgotten ``submit()`` therefore fails LOUDLY in tests
instead of segfaulting in production.

SPEC: the intra-process single-writer-thread invariant ratified alongside this
module (ARCHITECTURE_synthesis_engine.md §6 / new INV-Syn). G21 "one slot, one
writer" — at the thread level.
"""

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

# ── INV-Syn-32 · op classes ──────────────────────────────────────────
# The class is not an optimisation — it is the PRECONDITION for every safe
# decision the queue makes. Without it the queue cannot cancel (cancelling a
# WRITE is silent data loss), cannot prioritise, and cannot shed. See
# D-SPEC-172; the 2026-08-22 congestion collapse is the evidence.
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


#: Caller-side lane selection. READ/WRITE is a property of the METHOD (does it
#: mutate a handle?), but BULK is a property of the CALLER: the same store
#: method is interactive when chat calls it and deferrable when the periodic
#: export thread does. A decorator cannot know that, so the caller declares it
#: for the duration of a block. Thread-local because the export pass runs on its
#: own daemon thread — see synthesis_worker._export_loop.
_lane_ctx = threading.local()


@contextlib.contextmanager
def bulk_lane():
    """Mark every WRITE submitted from THIS thread as BULK for the block.

    READ is deliberately left alone: a read is still cancellable and cheap, and
    demoting it would only cost us the cancellation we want."""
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
    """Derive `module.qualname` of the code that submitted this op.

    The @on_writer decorator supplies a label for the ~87 decorated methods,
    but DIRECT `submit()` / `submit_sync()` calls had none and all collapsed
    into a single `?` bucket. Measured on T1 2026-08-23 that bucket was the
    single largest consumer of the writer thread — **280 calls, 980 seconds** —
    i.e. the thing we most needed to name was the one thing we could not.

    Walking one frame is ~a microsecond and only happens when no explicit
    label was given, so decorated paths pay nothing.
    """
    try:
        f = sys._getframe(depth)
        code = f.f_code
        mod = str(f.f_globals.get("__name__", "?")).rsplit(".", 1)[-1]
        return f"{mod}.{getattr(code, 'co_qualname', code.co_name)}"
    except Exception:  # noqa: BLE001 — a label is never worth an exception
        return "?"


class BatchResult:
    """Outcome of ONE `submit_batch` unit.

    ⚠️ `ok_slices` and `ok_rows` differ by up to `SYNTHESIS_WRITER_BATCH_SLICE`
    (76 vs 19,413 on the groundedness recompute). Callers that log "N/M rows"
    MUST use `ok_rows`; confusing them re-creates the `18413/19413` mis-report
    this mechanism exists to kill (RFP_writer_batch_unit R2)."""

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
    """The single in-flight batch. `items` are RAW ROWS; `apply(slice) -> int`
    is how the caller applies one slice and reports rows written.

    The WRITER slices, never the caller — that IS the invariant. An earlier
    draft had the caller pre-build per-slice callables, which would have let
    the writer take all of them in ONE slice: a single 366-second op again,
    the exact defect being removed (RFP_writer_batch_unit R1)."""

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
    """Admission refused: the queue is at its INV-Syn-32 bound.

    Loud and countable by design. The pre-2026-08-22 queue was unbounded, so
    overload was absorbed silently as memory (RSS tracked queue depth
    702→1639→802 MB) instead of being reported. A refusal that is visible is
    strictly better than a backlog that is not."""

# Default timeout for submit_sync / flush. Generous: the writer only does fast
# native ops (SQL execute, faiss.add) — never LLM/compute (that stays on the
# caller thread). A blocked submit_sync beyond this is a real bug, not slowness.
DEFAULT_SYNC_TIMEOUT_S = 30.0

# Boot-only timeout for the heavy, boot-CRITICAL native ops (the one
# ``duckdb.connect`` that opens data/synthesis.duckdb + its schema/load).
# Root cause (2026-06-04, T1 mainnet): when synthesis RESPAWNS during a
# boot-grace cascade (dozens of modules restarting at once → box-wide CPU/I/O
# starvation), the writer thread cannot be scheduled to run the connect within
# the steady-state 30s → ``TimeoutError`` → the worker crashes on init and
# synthesis is silently non-functional (process up, init dead). Boot is exactly
# when the box is most contended, so the boot connect must tolerate transient
# congestion. Generous (3×) + the guardian respawn loop is the retry mechanism
# (a fresh process each time → no double-connect). Steady-state submit_sync stays
# 30s so chat-path blockages still surface fast as the real bugs they are.
BOOT_SYNC_TIMEOUT_S = 90.0

# Sentinel enqueued by close() to stop the drain loop after all prior ops run.
_STOP = object()

#: Marker from `_next_item()` meaning "run the next slice of the active
#: batch" — the batch lives in its own slot, not in either lane.
_BATCH_SLICE = object()


class WriterQueueTimeout(TimeoutError):
    """A ``submit_sync`` gave up waiting for the single writer thread.

    Subclasses :class:`TimeoutError` so existing ``except TimeoutError``
    callers are unaffected — but unlike the bare ``TimeoutError`` that
    ``Future.result`` raises, this one CARRIES THE QUEUE STATE in its message.

    That is the whole point. The bare version has an empty ``str()``, so every
    one of these logged as ``TimeoutError (no message)`` and the backlog behind
    it was invisible: 2026-08-22 found a single export pass with four ops at
    exactly 30000ms and no way to see how deep the queue was
    (BUG-SYNTHESIS-WRITER-QUEUE-STARVATION-20260822)."""


class WriterThreadViolation(RuntimeError):
    """Raised when a guarded native handle is touched off the writer thread.

    Converts the silent SIGSEGV (concurrent handle use) into a loud,
    test-catchable error. If you see this, a handle op was not routed through
    SynthesisWriter.submit()/submit_sync()."""


class SynthesisWriter:
    """Single-thread serial executor for all synthesis native-handle ops.

    Not tied to any specific handle — it is the one thread permitted to touch
    the DuckDB connection, the Kuzu spine graph, AND the FAISS shards, so every
    op submitted here is serialized against every other regardless of which
    substrate it touches.

    Usage::

        writer = SynthesisWriter(name="T3")
        conn = guard_conn(writer, duckdb.connect(path))   # boot, single-threaded
        writer.start()
        # ... from any thread:
        writer.submit(lambda: conn.execute("INSERT ...", params))      # fire-and-forget
        fid = writer.submit_sync(lambda: _create_fork_returning_id())  # blocking, returns value
        writer.flush()                                                 # barrier
        # shutdown:
        writer.submit_sync(lambda: conn.execute("CHECKPOINT"))
        writer.close()
    """

    def __init__(self, name: str = "", maxsize: int = 0) -> None:
        self._name = name
        # ── INV-Syn-32 · two lanes, one thread ───────────────────────────
        # INV-Syn-28 is untouched: exactly ONE thread still owns the DuckDB /
        # Kuzu / FAISS handles. The lanes decide only the ORDER in which that
        # one thread takes work, so no handle is ever touched concurrently.
        # A plain queue.Queue cannot express "prefer interactive", so the
        # lanes are deques under one condition variable.
        self._q_interactive: "collections.deque[Any]" = collections.deque()
        self._q_bulk: "collections.deque[Any]" = collections.deque()
        #: Bound. `maxsize=0` (the old unbounded default) now means "use the
        #: SPEC bound", never "unbounded" — an unbounded queue is the defect.
        self._maxsize = int(maxsize) if maxsize and maxsize > 0 else int(SYNTHESIS_WRITER_QUEUE_MAX)
        self._stopping = False
        self._last_bulk_run = time.monotonic()
        #: The ONE in-flight batch (RFP_writer_batch_unit Q3). A second
        #: submit_batch is REFUSED rather than queued — more would make
        #: completion order opaque on a single serialized writer.
        self._batch: Optional["_ActiveBatch"] = None
        # ── depth/starvation observables ───────────────────────────────
        # Depth is derived (submitted - completed) rather than read from
        # Queue.qsize(), which is documented as approximate. `_lock` guards
        # only these ints; it is never held across an op.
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
        # ── service-time accounting ──────────────────────────────────────
        # Depth tells you the queue is DEEP; it cannot tell you WHY. Busy
        # (many fast ops arriving) and starved (few ops, each slow because the
        # thread cannot get a core) produce the SAME depth curve. Only
        # service time separates them — and on a 2.4x-oversubscribed box that
        # is the whole question (D-SPEC-172 / BUG-SPINE-EXPORT-...-20260822).
        self._service_s = 0.0         # cumulative time the thread spent RUNNING ops
        self._service_max_s = 0.0     # slowest single op
        self._busy_since = time.monotonic()
        #: label -> [count, total_s, max_s]. Bounded by the number of decorated
        #: methods (~87), so it cannot grow without bound. Exists because
        #: `max_op` alone told us an op took 366 s and could not say WHICH —
        #: the culprit had to be found by correlating log timestamps by hand
        #: (2026-08-23). A number that cannot name its source costs a session.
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
                # utilisation in [0,1]: fraction of wall-clock the single
                # thread spent actually executing. Near 1.0 ⇒ genuinely
                # saturated (a capacity problem). Well under 1.0 while the
                # queue is deep ⇒ the thread is being STARVED of CPU, not
                # overloaded with work — a very different fix.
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
        """Render the n worst labels by `idx` (1=total_s, 2=max_s). Caller
        holds the lock."""
        items = sorted(self._op_stats.items(), key=lambda kv: kv[1][idx],
                       reverse=True)[:n]
        return " ".join(
            f"{k}({v[0]}x,{v[idx]:.1f}s)" for k, v in items) or "-"

    # ── admission (INV-Syn-32) ─────────────────────────────────────────
    def _admit(self, item: tuple, op_class: str) -> int:
        """Enqueue `item` or raise WriterQueueFull. Returns the new depth.

        Admission is where overload becomes VISIBLE. The unbounded predecessor
        absorbed it as memory instead, which is why a 1.8 GB backlog could form
        with nothing in the system able to report it."""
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
            # ── RANK ORDER (RFP_writer_batch_unit Q1) ────────────────────
            # 1. bulk-if-STARVED — outranks EVERYTHING, batch included. A long
            #    batch would otherwise starve periodic maintenance, the exact
            #    failure the promotion window exists to prevent.
            # 2. interactive     — a batch yields to it between slices.
            # 3. batch slice     — outranks ordinary bulk.
            # 4. bulk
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
                        # The caller gave up and a READ mutates nothing, so
                        # running it now would be pure waste AND would let a
                        # timed-out+retried read cost two units of work — the
                        # retry amplification that drove depth 5→55.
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
        """Apply ONE slice of the active batch, on the writer thread.

        Timed and attributed as a single op under the batch's label, so
        `top_by_total` names the batch rather than hiding it."""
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
        """Stop accepting ops, drain everything already queued, join the
        thread. Submit any final CHECKPOINT/close ops BEFORE calling this.

        Drains rather than dropping: an enqueued WRITE that is discarded at
        shutdown is the same silent data loss the op classes exist to prevent."""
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
        """Fire-and-forget: enqueue fn() to run on the writer thread. Returns
        immediately. Op failures are logged at WARN (never swallowed).

        Raises :class:`WriterQueueFull` if admission is refused — callers that
        can defer (BULK) should treat that as "next cycle", not as an error."""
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
        """Enqueue fn() and BLOCK until the writer runs it; returns its result
        or re-raises its exception. If already on the writer thread, run inline
        to avoid deadlock.

        The deadline comes from `op_class` unless `timeout` overrides it. What
        happens ON expiry is the load-bearing part (INV-Syn-32):
          * READ  — the op is ABANDONED; the writer skips it when dequeued, so
                    the caller's retry does the work exactly once.
          * WRITE — failure is REPORTED, but the op still runs. Cancelling a
                    queued write is silent data loss.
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
                "The op is NOT cancelled and WILL still run — dropping a queued "
                "write is silent data loss (INV-Syn-32).")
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
        """Submit bulk work as ONE unit; the WRITER decides how to slice it.

        `items` are RAW ROWS. `apply(slice) -> int` applies one slice and
        returns the rows it wrote. The caller does NOT pre-chunk — that is the
        whole invariant. Caller-side chunking forced 39 round-trips, inflated
        the recompute 366s→457s and consolidation 83–192s→790s, and silently
        dropped 1,000 rows when two chunks reported a missed deadline
        (measured T1 2026-08-23).

        Returns a Future resolving to :class:`BatchResult`. **Awaiting it is a
        real happens-before edge** — every write in the unit has been applied
        when it returns — which is what INV-Syn-21 requires and what `flush()`
        provides today. Fire-and-forget would break that silently, and only
        under load.

        `on_error="continue"` (default): a failing SLICE is counted and the
        unit proceeds, because rows are independent. `on_error="abort"`
        resolves the future early with whatever completed.
        """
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
        """Barrier: block until every op enqueued before this call has run.
        Used between the judge and miner dream passes so the judge's scored_by
        writes are durably visible before the miner reads (INV-Syn-21).

        WRITE-class deliberately: a barrier that could be abandoned is not a
        barrier, and INV-Syn-21's ordering guarantee depends on it."""
        self.submit_sync(lambda: None, timeout=timeout, op_class=WRITE)


class InlineWriter:
    """Synchronous, thread-less SynthesisWriter implementation.

    Runs every submitted op inline on the calling thread. This is the default
    a store falls back to when no real writer is injected — i.e. in unit tests,
    which construct stores with a raw (unguarded) connection and exercise them
    single-threaded. Production ALWAYS injects the real threaded
    :class:`SynthesisWriter`, so the store code path is uniform
    (``self._writer.submit_sync(...)``) with no production dual-mode branch.

    NOT a shim for an old production path — it is a legitimate synchronous
    writer for single-threaded contexts (per feedback_no_shim: the production
    path fully uses the threaded writer; this is the test/inline path)."""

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
        """Interface parity with SynthesisWriter — REQUIRED, not optional.

        `resolve_writer()` hands back an InlineWriter whenever no threaded
        writer is injected, so a missing `submit_batch` here does not fail
        loudly: the caller's `except` swallows it and the batch writes
        NOTHING. That is exactly how `test_recompute_uses_combiner_when_active`
        started returning 0.5 instead of 0.982 — a silent no-write that looks
        like a wrong value rather than a missing method.

        Runs inline on the calling thread; there is no queue to interleave
        with, so slicing would buy nothing. Failure semantics match the
        threaded writer so callers cannot tell them apart.
        """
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
        """Interface parity with SynthesisWriter. An inline writer runs every
        op on the calling thread, so it can never build a backlog — the depths
        are structurally zero, not merely untracked."""
        return {"depth": 0, "depth_interactive": 0, "depth_bulk": 0,
                "peak_depth": 0, "submitted": 0, "completed": 0,
                "timeouts": 0, "abandoned_ran": 0, "abandoned_skipped": 0,
                "rejected": 0, "bulk_promoted": 0, "maxsize": 0,
                "utilisation": 0.0, "service_total_s": 0.0,
                "service_max_s": 0.0, "service_mean_ms": 0.0,
                "top_by_total": "-", "top_by_max": "-"}


def resolve_writer(writer: Any) -> Any:
    """Return ``writer`` if provided, else a fresh :class:`InlineWriter`.
    Stores use this so a test that omits the writer still gets a working
    (synchronous) one, while production injects the threaded writer."""
    return writer if writer is not None else InlineWriter()


def on_writer(method_or_class: Any = None, **_kw: Any) -> Callable:
    """Decorator: run a store method on its ``self._writer`` thread.

    Two forms, and the difference is load-bearing (INV-Syn-32)::

        @on_writer            # ⇒ WRITE — the SAFE default
        @on_writer(READ)      # ⇒ cancellable on deadline, sheddable
        @on_writer(BULK)      # ⇒ admission-controlled, yields to interactive

    **An undeclared method is WRITE, never READ.** A misclassification must
    fail toward durability: calling a real write a READ would let the queue
    silently discard it, which is strictly worse than the backlog the classes
    exist to prevent. So the migration of existing call sites is safe by
    construction — declaring nothing changes nothing.

    Apply to methods whose body is a PURE native-handle op (DuckDB/Kuzu/FAISS)
    with no heavy compute — it then executes serially on the single writer
    thread, so it can never race another handle user. The store must expose
    ``self._writer`` (a SynthesisWriter or InlineWriter).

    Re-entrancy is safe: ``submit_sync`` runs inline when already on the writer
    thread, so a decorated method calling another decorated method does not
    deadlock. Do NOT use this on methods that embed/compute heavily (split the
    compute off and submit only the handle op) — the fork GC's N+1 was exactly
    that mistake and it stalled the nightly sweep permanently.
    """
    import functools

    def _wrap(method: Callable, op_class: str) -> Callable:
        @functools.wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            # Prefer `self._db_writer` when the store already uses `self._writer`
            # for something else (HypothesisForkStore / EngramStore hold the
            # bus-only OuterMemoryWriter on `self._writer`); else `self._writer`
            # IS the SynthesisWriter (ActivationStore, buffer/skill/vector stores).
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
    """Thread-guard proxy over a DuckDB/Kuzu Connection.

    Delegates every attribute to the wrapped connection, but intercepts the
    mutating/execution entry points (``execute``/``executemany``) to assert the
    call is on the writer thread — raising :class:`WriterThreadViolation`
    otherwise. Result objects (``.fetchall()`` etc.) are returned as-is; they
    are consumed inside the same submitted closure, on the writer thread."""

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
        # Passthrough for non-execution attributes (close, checkpoint, cursor,
        # commit helpers, etc.). DuckDB/Kuzu transactions in this codebase are
        # SQL-driven via .execute("BEGIN"/"COMMIT"/"ROLLBACK"), so the guard on
        # execute() already covers the transaction path.
        return getattr(self._conn, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._conn, name, value)


def guard_conn(writer: SynthesisWriter, conn: Any) -> Any:
    """Wrap a DuckDB/Kuzu connection so any off-writer-thread ``execute`` raises
    WriterThreadViolation. Hand the guarded object to the stores; they may hold
    the reference freely — it can only be *invoked* inside a writer closure."""
    return _GuardedConn(writer, conn)
