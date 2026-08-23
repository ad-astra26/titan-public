"""INV-Syn-32 — writer-queue op-class + admission discipline (D-SPEC-172).

INV-Syn-28 fixed WHICH THREAD may touch the DuckDB/Kuzu/FAISS handles. It said
nothing about what may be QUEUED for that thread, or when a queued op may be
dropped — and that gap produced a congestion collapse on T1 2026-08-22: an
unbounded queue of undifferentiated ops whose deadline abandoned the CALLER but
not the WORK, so overload INCREASED load (depth 5→55 in one dream cycle).

The load-bearing asymmetry these tests exist to pin:
    cancelling a READ  is free.
    cancelling a WRITE is SILENT DATA LOSS.
"""
import threading
import time

import pytest

from titan_hcl._phase_c_constants import SYNTHESIS_WRITER_BATCH_SLICE
from titan_hcl.synthesis.writer import (
    BULK, READ, WRITE, InlineWriter, SynthesisWriter, WriterQueueFull,
    WriterQueueTimeout, on_writer,
)


@pytest.fixture
def writer():
    w = SynthesisWriter(name="opclass").start()
    yield w
    w.close(timeout=5.0)


def _block(w, release, entered):
    """Occupy the single writer thread until `release` is set."""
    w.submit(lambda: (entered.set(), release.wait(timeout=10.0)), WRITE)
    assert entered.wait(timeout=5.0), "writer never picked up the blocking op"


# ── the safe default ──────────────────────────────────────────────────
def test_undeclared_on_writer_is_write_not_read():
    """A misclassification must fail toward DURABILITY. If undeclared meant
    READ, migrating the 87 existing call sites would silently make every one
    of them droppable."""
    class Store:
        _writer = InlineWriter()

        @on_writer
        def undeclared(self):
            return "v"

        @on_writer(READ)
        def declared_read(self):
            return "v"

    assert Store.undeclared._titan_op_class == WRITE
    assert Store.declared_read._titan_op_class == READ


def test_unknown_op_class_is_rejected_at_decoration_and_at_submit(writer):
    with pytest.raises(ValueError):
        on_writer("SOMETIMES")
    with pytest.raises(ValueError):
        writer.submit_sync(lambda: None, op_class="SOMETIMES")


# ── the asymmetry: READ may be dropped, WRITE may NOT ─────────────────
def test_read_is_skipped_after_its_caller_gives_up(writer):
    """Retry amplification is the growth engine: a timed-out op that still
    runs means one unit of work costs two."""
    release, entered = threading.Event(), threading.Event()
    _block(writer, release, entered)
    ran = threading.Event()
    with pytest.raises(WriterQueueTimeout):
        writer.submit_sync(lambda: ran.set(), timeout=0.2, op_class=READ)
    release.set()
    writer.flush(timeout=5.0)
    assert not ran.is_set(), (
        "an abandoned READ must NOT run — that is the retry amplification "
        "that drove queue depth 5→55")
    assert writer.stats()["abandoned_skipped"] >= 1


def test_write_still_runs_after_its_caller_gives_up(writer):
    """THE data-loss guard. The caller is told it failed; the write MUST land.
    Dropping an enqueued write is strictly worse than the backlog it relieves."""
    release, entered = threading.Event(), threading.Event()
    _block(writer, release, entered)
    ran = threading.Event()
    with pytest.raises(WriterQueueTimeout):
        writer.submit_sync(lambda: ran.set(), timeout=0.2, op_class=WRITE)
    release.set()
    assert ran.wait(timeout=5.0), (
        "an abandoned WRITE was DROPPED — this is silent data loss, the exact "
        "failure INV-Syn-32 forbids")
    writer.flush(timeout=5.0)
    assert writer.stats()["abandoned_ran"] >= 1


# ── admission control ─────────────────────────────────────────────────
def test_queue_is_bounded_and_refuses_loudly(writer):
    release, entered = threading.Event(), threading.Event()
    _block(writer, release, entered)
    writer._maxsize = 5                      # bound, not unbounded
    for _ in range(5):
        writer.submit(lambda: None, WRITE)
    with pytest.raises(WriterQueueFull) as ei:
        writer.submit(lambda: None, WRITE)
    assert "FULL" in str(ei.value)
    assert writer.stats()["rejected"] >= 1
    release.set()


def test_bulk_is_refused_above_the_watermark_while_interactive_is_admitted(
        writer, monkeypatch):
    """Bulk is periodic and self-correcting, so shedding one cycle is safe.
    Interactive work must still get in — otherwise the watermark would just be
    a lower queue bound."""
    monkeypatch.setattr("titan_hcl.synthesis.writer.SYNTHESIS_WRITER_BULK_WATERMARK", 3)
    release, entered = threading.Event(), threading.Event()
    _block(writer, release, entered)
    for _ in range(4):
        writer.submit(lambda: None, WRITE)
    with pytest.raises(WriterQueueFull):
        writer.submit(lambda: None, BULK)
    writer.submit(lambda: None, WRITE)        # interactive still admitted
    release.set()


# ── fairness ──────────────────────────────────────────────────────────
def test_bulk_yields_to_interactive(writer):
    release, entered = threading.Event(), threading.Event()
    _block(writer, release, entered)
    order = []
    writer.submit(lambda: order.append("bulk"), BULK)
    writer.submit(lambda: order.append("interactive"), WRITE)
    release.set()
    writer.flush(timeout=5.0)
    assert order == ["interactive", "bulk"], (
        f"bulk did not yield to interactive: {order} — this is what starved "
        f"boot wiring behind the export pass")


def test_bulk_is_promoted_when_starved(writer, monkeypatch):
    """Strict priority alone would let a permanently busy interactive lane
    silently disable export/recompute — the same invisible-stall class as a
    fork GC that never runs."""
    monkeypatch.setattr(
        "titan_hcl.synthesis.writer.SYNTHESIS_WRITER_BULK_STARVATION_S", 0.0)
    release, entered = threading.Event(), threading.Event()
    _block(writer, release, entered)
    order = []
    writer.submit(lambda: order.append("bulk"), BULK)
    writer.submit(lambda: order.append("interactive"), WRITE)
    release.set()
    writer.flush(timeout=5.0)
    assert order[0] == "bulk", f"starved bulk was not promoted: {order}"
    assert writer.stats()["bulk_promoted"] >= 1


# ── shutdown ──────────────────────────────────────────────────────────
def test_close_drains_queued_writes_rather_than_dropping_them():
    w = SynthesisWriter(name="drain").start()
    done = []
    for i in range(20):
        w.submit(lambda i=i: done.append(i), WRITE)
    w.close(timeout=10.0)
    assert len(done) == 20, (
        f"close() dropped {20 - len(done)} queued write(s) — shutdown is not a "
        f"licence to lose data")


# ── wiring: the PRODUCT must actually use the lanes ───────────────────
def test_fork_gc_read_is_declared_read_on_the_real_store():
    """The method whose starvation motivated INV-Syn-32. If this reverts to
    WRITE it becomes uncancellable again and the retry amplification returns."""
    from titan_hcl.synthesis.hypothesis_fork_store import HypothesisForkStore
    assert HypothesisForkStore.pending_gc_targets._titan_op_class == READ


def test_export_pass_enters_the_bulk_lane():
    """A call-site check, and honest about being one: it inspects the COMPILED
    code of `_export_loop`'s inner `_timed`, so deleting the `with bulk_lane():`
    turns it RED — which a docstring or a text grep would not.

    Without this the bulk lane would be shipped unwired: implemented, tested in
    isolation, and never entered by the product. That is the exact failure mode
    RULE 2 exists for."""
    from titan_hcl.modules import synthesis_worker

    def _names(code):
        yield from code.co_names
        for c in code.co_consts:
            if hasattr(c, "co_names"):
                yield from _names(c)

    names = set(_names(synthesis_worker._export_loop.__code__))
    assert "bulk_lane" in names, (
        "the export pass no longer enters the BULK lane — every export step "
        "would compete with interactive work again (D-SPEC-172)")
    assert "WriterQueueFull" in names, (
        "the export pass no longer handles admission refusal, so a deferred "
        "bulk step would surface as a generic failure instead of 'deferred'")


# ── per-op attribution ────────────────────────────────────────────────
def test_slow_ops_are_attributed_to_a_NAMED_method(writer):
    """`max_op` alone told us an op took 366 s and could not say WHICH — the
    culprit had to be found by hand-correlating log timestamps (2026-08-23).
    A number that cannot name its source costs a session, so the decorator
    labels every op with the real method qualname."""
    import time as _t

    class Store:
        def __init__(self, w):
            self._writer = w

        @on_writer
        def deliberately_slow(self):
            _t.sleep(0.2)

        @on_writer(READ)
        def cheap(self):
            return 1

    st = Store(writer)
    st.deliberately_slow()
    for _ in range(3):
        st.cheap()

    s = writer.stats()
    assert "Store.deliberately_slow" in s["top_by_total"], (
        f"the slow op is not attributed to its method: {s['top_by_total']}")
    assert "Store.deliberately_slow" in s["top_by_max"], s["top_by_max"]
    # and it must rank ABOVE the cheap one, or the ranking is decorative
    assert s["top_by_total"].index("Store.deliberately_slow") < \
        (s["top_by_total"].index("Store.cheap")
         if "Store.cheap" in s["top_by_total"] else 10**9), s["top_by_total"]


def test_direct_submits_name_their_caller_not_question_mark(writer):
    """The decorator covers the ~87 decorated methods; DIRECT submit() calls
    had no label and all collapsed into one `?` bucket.

    Measured on T1 2026-08-23, that bucket was the single largest consumer of
    the writer thread — 280 calls, 980 seconds. The thing most needing a name
    was the one thing that had none, which makes the ranking useless exactly
    where it matters."""
    import time as _t

    def a_named_producer():
        writer.submit(lambda: _t.sleep(0.05), WRITE)

    class Producer:
        def enqueue(self):
            writer.submit(lambda: _t.sleep(0.05), WRITE)

    a_named_producer()
    Producer().enqueue()
    writer.flush(timeout=5.0)

    top = writer.stats()["top_by_total"]
    assert "a_named_producer" in top, f"free function not named: {top}"
    assert "Producer.enqueue" in top, f"method not named: {top}"
    assert not top.startswith("?("), (
        f"direct submits still collapse into the anonymous bucket: {top}")


# ── submit_batch: bulk work is ONE unit, sliced by the WRITER ─────────
# RFP_writer_batch_unit (LOCKED 2026-08-23).

def test_batch_is_sliced_by_the_writer_and_resolves_once(writer):
    from titan_hcl._phase_c_constants import SYNTHESIS_WRITER_BATCH_SLICE
    n = int(SYNTHESIS_WRITER_BATCH_SLICE) * 3 + 7
    seen = []
    res = writer.submit_batch(
        list(range(n)), apply=lambda rows: (seen.append(len(rows)), len(rows))[1],
        op_class=WRITE).result(timeout=20)
    assert len(seen) == 4, f"writer did not slice: {seen}"
    assert res.ok_slices == 4 and res.ok_rows == n and res.failed_slices == 0
    # slices != rows — confusing them re-creates the 18413/19413 mis-report
    assert res.ok_slices != res.ok_rows


def test_interactive_op_IS_scheduled_during_a_batch(writer):
    """THE outcome test. A batch must yield to interactive work between
    slices, or we have rebuilt the 366-second block."""
    import time as _t
    writer.submit_batch(list(range(4000)),
                        apply=lambda rows: (_t.sleep(0.03), len(rows))[1],
                        op_class=WRITE)
    got = writer.submit_sync(lambda: "scheduled", timeout=5.0, op_class=READ)
    assert got == "scheduled", (
        "the writer was NOT available during a batch — a batch must yield to "
        "interactive between slices")


def test_a_failing_slice_does_not_abort_the_unit(writer):
    calls = {"n": 0}

    def flaky(rows):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return len(rows)

    res = writer.submit_batch(list(range(1000)), apply=flaky,
                              op_class=WRITE).result(timeout=20)
    assert calls["n"] == 4, "the unit aborted on a failing slice"
    assert res.failed_slices == 1 and res.ok_slices == 3
    assert res.errors and "boom" in res.errors[0]


def test_second_batch_is_refused_not_queued(writer):
    import time as _t
    writer.submit_batch(list(range(4000)),
                        apply=lambda rows: (_t.sleep(0.02), len(rows))[1],
                        op_class=WRITE)
    with pytest.raises(WriterQueueFull):
        writer.submit_batch([1, 2, 3], apply=len, op_class=WRITE)


def test_close_DRAINS_an_in_flight_batch():
    """Shutdown is not a licence to lose writes — the whole point of the unit."""
    w = SynthesisWriter(name="drain-batch").start()
    done = []
    fut = w.submit_batch(list(range(2000)),
                         apply=lambda rows: (done.extend(rows), len(rows))[1],
                         op_class=WRITE)
    w.close(timeout=15.0)
    assert len(done) == 2000, f"close() dropped {2000 - len(done)} rows"
    assert fut.result(timeout=5).ok_rows == 2000


def test_starved_bulk_is_promoted_ABOVE_a_running_batch(writer, monkeypatch):
    """A batch outranks ordinary bulk, but NOT starved bulk. Without this a
    long batch silently disables periodic maintenance — the exact failure the
    promotion window exists to prevent.

    The first version of this test used a batch that finished in ~0.2s, so
    bulk ran *after* it either way and the test could not tell the two
    orderings apart — it passed under sabotage. The batch must outlive the
    observation, and the assertion must be about ORDER, not eventual arrival.
    """
    import time as _t
    monkeypatch.setattr(
        "titan_hcl.synthesis.writer.SYNTHESIS_WRITER_BULK_STARVATION_S", 0.0)
    order = []
    n_slices = 60                      # ~3s of batch at 0.05s/slice
    writer.submit_batch(
        list(range(int(SYNTHESIS_WRITER_BATCH_SLICE) * n_slices)),
        apply=lambda rows: (_t.sleep(0.05), order.append("batch"), len(rows))[2],
        op_class=WRITE)
    _t.sleep(0.15)                     # let the batch get going
    writer.submit(lambda: order.append("bulk"), BULK)

    for _ in range(100):               # ≤2s — far less than the batch's ~3s
        if "bulk" in order:
            break
        _t.sleep(0.02)

    assert "bulk" in order, (
        "starved bulk never ran while the batch was still going — a long "
        "batch is starving periodic maintenance")
    # and it must have been promoted MID-batch, not after it drained
    assert order.count("batch") < n_slices, (
        f"bulk only ran after the whole batch finished ({order.count('batch')} "
        f"of {n_slices} slices done) — that is not promotion, that is waiting")
