"""The synthesis writer queue must be OBSERVABLE.

BUG-SYNTHESIS-WRITER-QUEUE-STARVATION-20260822: the queue is unbounded and
had no depth metric, so a backlog was invisible until it surfaced as ~1.8 GB
of RSS. Worse, `Future.result(timeout=)` raises a bare `TimeoutError` whose
`str()` is EMPTY — so every one of these logged as `TimeoutError (no message)`
and carried none of the state that would have explained it.

These tests pin the observable, not one call site.
"""
import functools
import threading

import pytest

from titan_hcl.synthesis.writer import (
    InlineWriter, SynthesisWriter, WriterQueueTimeout, on_writer,
)


@pytest.fixture
def writer():
    w = SynthesisWriter(name="test").start()
    yield w
    w.close(timeout=5.0)


def _block(writer, release: threading.Event, entered: threading.Event):
    """Occupy the single writer thread until `release` is set."""
    writer.submit(lambda: (entered.set(), release.wait(timeout=10.0)))
    assert entered.wait(timeout=5.0), "writer never picked up the blocking op"


def test_depth_is_observable_while_ops_are_queued(writer):
    release, entered = threading.Event(), threading.Event()
    _block(writer, release, entered)
    for _ in range(5):
        writer.submit(lambda: None)
    depth = writer.stats()["depth"]
    assert depth >= 5, f"backlog of 5+ ops must be visible, got depth={depth}"
    release.set()


def test_timeout_message_carries_queue_state(writer):
    """The anti-'(no message)' guard: this exact blankness is what hid the
    root cause for weeks."""
    release, entered = threading.Event(), threading.Event()
    _block(writer, release, entered)
    with pytest.raises(WriterQueueTimeout) as ei:
        writer.submit_sync(lambda: None, timeout=0.2)
    msg = str(ei.value)
    assert msg.strip(), "a queue timeout must NEVER have an empty str()"
    assert "depth" in msg and "peak" in msg, msg
    assert isinstance(ei.value, TimeoutError), "must stay catchable as TimeoutError"
    release.set()


def test_abandoned_op_still_runs_and_is_counted(writer):
    """Defect #2, made empirical: a timed-out submit_sync does NOT cancel its
    op. The caller believes it failed; the work still lands."""
    release, entered = threading.Event(), threading.Event()
    _block(writer, release, entered)
    ran = threading.Event()
    with pytest.raises(WriterQueueTimeout):
        writer.submit_sync(lambda: ran.set(), timeout=0.2)
    assert not ran.is_set(), "precondition: op must not have run yet"
    release.set()
    assert ran.wait(timeout=5.0), (
        "the abandoned op should still execute — that is the defect this "
        "counter exists to measure")
    writer.flush(timeout=5.0)
    assert writer.stats()["abandoned_ran"] >= 1


def test_op_raising_timeouterror_is_not_reported_as_queue_starvation(writer):
    """An op whose OWN body raises TimeoutError must propagate unchanged —
    reporting it as a backlog would invent a queue depth that never existed."""
    def boom():
        raise TimeoutError("upstream call timed out")
    with pytest.raises(TimeoutError) as ei:
        writer.submit_sync(boom, timeout=5.0)
    assert not isinstance(ei.value, WriterQueueTimeout), (
        "the op's own TimeoutError was misreported as writer starvation")
    assert "upstream call" in str(ei.value)
    assert writer.stats()["timeouts"] == 0


def test_peak_depth_survives_the_drain(writer):
    release, entered = threading.Event(), threading.Event()
    _block(writer, release, entered)
    for _ in range(4):
        writer.submit(lambda: None)
    release.set()
    writer.flush(timeout=5.0)
    st = writer.stats()
    assert st["depth"] <= 1, st
    assert st["peak_depth"] >= 4, (
        f"peak must outlive the drain or a spike leaves no trace: {st}")


def test_on_writer_decorator_surfaces_the_queue_state(writer, monkeypatch):
    """The production path from the 2026-08-22 traceback is the @on_writer
    wrapper (writer.py:256) -> submit_sync -> Future.result, NOT a direct
    submit_sync call. Exercise the decorator itself.

    The decorator takes no timeout argument (it uses DEFAULT_SYNC_TIMEOUT_S =
    30s), so the default is shortened here rather than waiting 30s.
    """
    monkeypatch.setattr(
        SynthesisWriter, "submit_sync",
        functools.partialmethod(SynthesisWriter.submit_sync, timeout=0.2))

    class Store:
        def __init__(self, w):
            self._writer = w

        @on_writer
        def pending_gc_targets(self):      # the real method that died this way
            return ["fork-1"]

    release, entered = threading.Event(), threading.Event()
    _block(writer, release, entered)
    store = Store(writer)
    with pytest.raises(WriterQueueTimeout) as ei:
        store.pending_gc_targets()
    msg = str(ei.value)
    assert msg.strip(), "this is the exact blankness that hid the root cause"
    assert "depth" in msg, msg
    release.set()


def test_inline_writer_has_stats_parity(writer):
    """Parity is measured against the REAL writer, not a hardcoded key list —
    otherwise adding an observable to SynthesisWriter silently breaks the
    contract InlineWriter is supposed to honour."""
    inline, real = InlineWriter().stats(), writer.stats()
    assert set(inline) == set(real), (
        f"InlineWriter.stats() drifted from SynthesisWriter.stats(): "
        f"missing={set(real) - set(inline)} extra={set(inline) - set(real)}")
    # Numeric counters are structurally zero; the label summaries are the
    # empty marker. An inline writer runs every op on the calling thread, so
    # it can never build a backlog OR attribute one.
    for k, v in inline.items():
        if isinstance(v, str):
            assert v == "-", f"{k} should be the empty marker, got {v!r}"
        else:
            assert v == 0, f"{k} should be structurally zero, got {v!r}"


def test_inline_writer_has_submit_batch_parity(writer):
    """`resolve_writer()` hands back an InlineWriter whenever no threaded
    writer is injected, so a missing method here does NOT fail loudly — the
    caller's `except` swallows it and the batch writes nothing.

    That is how test_recompute_uses_combiner_when_active started returning 0.5
    instead of 0.982: a silent no-write presenting as a wrong value rather than
    a missing method. Parity is a correctness property, not tidiness."""
    from titan_hcl.synthesis.writer import WRITE
    inline = InlineWriter()
    seen = []
    res = inline.submit_batch(list(range(1000)),
                              apply=lambda rows: (seen.append(len(rows)),
                                                  len(rows))[1],
                              op_class=WRITE).result(timeout=5)
    assert res.ok_rows == 1000, "InlineWriter silently wrote nothing"
    assert sum(seen) == 1000
    # and the surfaces match the threaded writer's
    assert set(vars(res).keys() if hasattr(res, "__dict__")
               else res.__slots__) == {"ok_slices", "failed_slices",
                                       "ok_rows", "errors"}


def test_InlineWriter_implements_the_WHOLE_SynthesisWriter_interface():
    """Close the CLASS, not the instance.

    InlineWriter drifted from SynthesisWriter TWICE on 2026-08-23:
      1. `stats()` gained four keys and InlineWriter did not — caught, because
         a parity test compared stats KEYS.
      2. `submit_batch` was added and InlineWriter did not get it — NOT caught,
         because nothing compared the METHOD SURFACE.

    (2) is the dangerous shape: `resolve_writer()` hands back an InlineWriter
    whenever no threaded writer is injected, so the missing method did not
    raise loudly — the caller's `except` swallowed it and the batch wrote
    NOTHING, surfacing as a wrong VALUE (0.5 instead of 0.982) rather than a
    missing method.

    This asserts the whole public surface and its parameter names, so the next
    method added to SynthesisWriter cannot silently skip the fallback."""
    import inspect

    public = {n for n, _ in inspect.getmembers(
        SynthesisWriter, predicate=inspect.isfunction)
        if not n.startswith("_")}
    missing = {n for n in public if not hasattr(InlineWriter, n)}
    assert not missing, (
        f"InlineWriter is missing {sorted(missing)} — `resolve_writer()` "
        f"returns it as the production fallback, so a caller would hit "
        f"AttributeError inside its own try/except and write NOTHING, "
        f"silently")

    for name in sorted(public):
        real = inspect.signature(getattr(SynthesisWriter, name))
        fake = inspect.signature(getattr(InlineWriter, name))
        rp = [p for p in real.parameters if p != "self"]
        fp = [p for p in fake.parameters if p != "self"]
        assert rp == fp, (
            f"InlineWriter.{name}{fake} does not match "
            f"SynthesisWriter.{name}{real} — a caller passing a keyword the "
            f"fallback lacks fails with a TypeError that reads like a product "
            f"bug (that is exactly how the stale _InlineWriter test double "
            f"presented on 2026-08-23)")
