"""BUG-WRITER-OPS-AVERAGE-10-SECONDS-20260823.

`recompute_population_groundedness` was ONE `@on_writer` op that issued ~38,750
Kuzu queries for 19,375 rows (an existence SELECT + an UPDATE, per row) and held
the single writer thread for **366 seconds** — traced on T1 2026-08-23, where
`max_op=366.4s` appeared at the exact second the recompute logged completion.

Nothing else could be scheduled for six minutes, which is why the nightly fork
GC's 30 s read never got a slot. No queue policy can fix a 366 s op: lanes
reorder what is WAITING, they cannot preempt what is RUNNING.
"""
import threading

import pytest

from titan_hcl.synthesis.engram_store import (
    _GROUNDEDNESS_WRITE_CHUNK, EngramStore,
)
from titan_hcl.synthesis.writer import READ, SynthesisWriter, WRITE


class _FakeGraph:
    """Counts Kuzu round-trips so the N+1 cannot silently return."""

    def __init__(self, n_rows):
        self.rows = [
            {"concept_id": f"c{i}", "version": 1, "used": 0.5, "verified": 0.4,
             "felt": 0.3, "fluent": 0.2, "groundedness": 0.5}
            for i in range(n_rows)
        ]
        self.single_update_calls = 0
        self.bulk_calls = 0
        self.rows_written = 0

    def spine_read_engram_axes(self):
        return [dict(r) for r in self.rows]

    def spine_update_groundedness(self, cid, ver, g, *, axes=None):
        self.single_update_calls += 1        # the per-row path — must stay unused
        return True

    def spine_update_groundedness_bulk(self, updates):
        self.bulk_calls += 1
        n = len(list(updates))
        self.rows_written += n
        return n


class _Combiner:
    def is_active(self):
        return False


@pytest.fixture
def writer():
    w = SynthesisWriter(name="pop").start()
    yield w
    w.close(timeout=5.0)


def _store(writer, n_rows):
    s = EngramStore.__new__(EngramStore)
    s._graph = _FakeGraph(n_rows)
    s._db_writer = writer
    s._combiner = _Combiner()
    s._blend = None
    s._clock = lambda: 1000.0
    return s


def test_recompute_is_no_longer_a_single_writer_op():
    """The whole method used to be @on_writer. Only the READ may be now."""
    assert not hasattr(EngramStore.recompute_population_groundedness,
                       "_titan_op_class"), (
        "recompute_population_groundedness is back on the writer thread — it "
        "would again hold it for the full 19k-row pass")
    assert EngramStore._read_population_axes._titan_op_class == READ


@pytest.fixture
def scalars(monkeypatch):
    """`reduce_population_to_scalars` needs a real blend; the tests here are
    about the WRITE path, so give every row a moved scalar deterministically."""
    import titan_hcl.synthesis.engram_store as es
    monkeypatch.setattr(es, "reduce_population_to_scalars",
                        lambda rows, blend: {r["key"]: 0.77 for r in rows})


def test_writes_go_through_the_bulk_path_not_the_per_row_one(writer, scalars):
    """(fix 2) The per-row method costs TWO Kuzu queries — an existence SELECT
    then the UPDATE. The bulk path skips the check the caller already answered."""
    store = _store(writer, 40)
    store.recompute_population_groundedness()
    g = store._graph
    assert g.single_update_calls == 0, (
        f"{g.single_update_calls} rows went through the 2-query per-row path — "
        f"that is the doubling that cost 366s")
    assert g.rows_written == 40


def test_writes_are_chunked_so_the_thread_stays_interruptible(writer, scalars):
    """(fix 4) Chunking does not reduce total work — it stops one op from
    monopolising the single writer for minutes."""
    n_rows = _GROUNDEDNESS_WRITE_CHUNK * 3 + 7
    store = _store(writer, n_rows)
    store.recompute_population_groundedness()
    g = store._graph
    assert g.bulk_calls == 4, (
        f"expected 4 chunked writer ops for {n_rows} rows, got {g.bulk_calls} — "
        f"one giant op is exactly the defect")
    assert g.rows_written == n_rows


def test_writer_stays_available_while_the_recompute_computes(writer, monkeypatch):
    """THE outcome test: an unrelated op must get scheduled DURING the compute
    phase. Before the split that was impossible — the compute WAS the writer's
    current op."""
    import titan_hcl.synthesis.engram_store as es

    in_compute = threading.Event()
    release = threading.Event()

    def _slow_reduce(rows, blend):
        in_compute.set()
        release.wait(timeout=10.0)
        return {r["key"]: 0.9 for r in rows}

    monkeypatch.setattr(es, "reduce_population_to_scalars", _slow_reduce)
    store = _store(writer, 20)
    t = threading.Thread(
        target=store.recompute_population_groundedness, daemon=True)
    t.start()
    assert in_compute.wait(timeout=5.0), "never reached the compute phase"
    got = writer.submit_sync(lambda: "scheduled", timeout=3.0, op_class=READ)
    assert got == "scheduled", (
        "the writer was NOT available during the recompute's compute phase")
    release.set()
    t.join(timeout=10.0)


def test_changed_scalar_count_is_measured(writer, monkeypatch, caplog):
    """(measurement 1) Whether skipping unchanged rows is worth anything is an
    empirical question — a percentile blend perturbs nearly every value. The
    count is logged so the NUMBER decides, not an assumption."""
    import logging

    import titan_hcl.synthesis.engram_store as es
    # every scalar identical to the stored groundedness ⇒ nothing moved
    monkeypatch.setattr(es, "reduce_population_to_scalars",
                        lambda rows, blend: {r["key"]: 0.5 for r in rows})
    store = _store(writer, 10)
    with caplog.at_level(logging.INFO):
        store.recompute_population_groundedness()
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "actually MOVED" in msg, msg
    assert "0/10 scalars actually MOVED" in msg, (
        f"nothing changed, so the measured count must be 0: {msg}")
