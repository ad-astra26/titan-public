"""BUG-SPINE-EXPORT-IS-A-90S-OP-ON-THE-WRITER-THREAD-20260822.

`EngramStore.export_snapshot` used to be `@on_writer`, so the single writer
thread was held for the WHOLE export — dict building, sort, gap ranking and a
full-history `json.dump` — measured at 90-180 s on a loaded box against a ~9 s
healthy baseline. Nothing else could be scheduled meanwhile, which is why the
nightly fork GC's 30 s read never once got a slot.

INV-Syn-32's op classes could not fix that: lanes reorder what is WAITING, they
cannot preempt what is RUNNING. Only splitting the compute off the writer can,
and that is exactly what `@on_writer`'s own contract prescribes:
"split the compute off and submit only the handle op".
"""
import json
import os
import threading

import pytest

from titan_hcl.synthesis.engram_store import EngramStore
from titan_hcl.synthesis.writer import READ, SynthesisWriter, WRITE


class _FakeGraph:
    """Minimal Kuzu stand-in: `_conn.execute` returns a drainable result."""

    class _QR:
        def __init__(self, rows):
            self._rows = list(rows)
            self._i = 0

        def has_next(self):
            return self._i < len(self._rows)

        def get_next(self):
            r = self._rows[self._i]
            self._i += 1
            return r

    class _Conn:
        def __init__(self, concepts):
            self._concepts = concepts

        def execute(self, q, *a, **kw):
            if "MATCH (c:Engram)" in q:
                return _FakeGraph._QR(self._concepts)
            return _FakeGraph._QR([])          # edge queries

    def __init__(self, concepts):
        self._conn = _FakeGraph._Conn(concepts)


def _concept_row(i):
    return [f"c{i}", 1, f"name{i}", "declarative", 0.5, None,
            1000.0 + i, 0.4, 0.3, 0.2, 0.1, "general"]


@pytest.fixture
def writer():
    w = SynthesisWriter(name="spine").start()
    yield w
    w.close(timeout=5.0)


def _store(writer, n_rows):
    s = EngramStore.__new__(EngramStore)
    s._graph = _FakeGraph([_concept_row(i) for i in range(n_rows)])
    s._db_writer = writer
    s._clock = lambda: 1000.0
    return s


def test_only_the_fetch_is_on_the_writer(writer):
    """The split, stated structurally: the fetch is a declared READ, and
    export_snapshot itself is NOT a writer op at all."""
    assert EngramStore._fetch_spine_export_rows._titan_op_class == READ
    assert not hasattr(EngramStore.export_snapshot, "_titan_op_class"), (
        "export_snapshot is back on the writer thread — the whole export would "
        "again block every other op for its full duration")


def test_writer_stays_available_while_the_export_computes(writer, tmp_path, monkeypatch):
    """THE outcome test. While the export is doing its caller-side compute, an
    unrelated op must still get scheduled on the writer.

    Before the split that was impossible by construction: the compute WAS the
    writer's current op."""
    import titan_hcl.synthesis.engram_store as es

    in_compute = threading.Event()
    release = threading.Event()

    def _slow_rank(*a, **kw):
        in_compute.set()
        release.wait(timeout=10.0)
        return []

    monkeypatch.setattr(es, "rank_research_gaps", _slow_rank)

    store = _store(writer, 50)
    snap = str(tmp_path / "spine.json")
    t = threading.Thread(target=lambda: store.export_snapshot(snap), daemon=True)
    t.start()

    assert in_compute.wait(timeout=5.0), "export never reached its compute phase"
    # The export is mid-compute. The writer must be idle and take work NOW.
    got = writer.submit_sync(lambda: "scheduled", timeout=3.0, op_class=READ)
    assert got == "scheduled", (
        "the writer was NOT available during the export's compute phase — the "
        "compute is back on the writer thread")

    release.set()
    t.join(timeout=10.0)
    assert os.path.exists(snap)


def test_export_payload_is_unchanged_by_the_split(writer, tmp_path):
    """Refactor, not redesign: the on-disk contract the api process reads must
    be byte-identical in shape."""
    store = _store(writer, 3)
    snap = str(tmp_path / "spine.json")
    n = store.export_snapshot(snap)
    assert n == 3
    payload = json.loads(open(snap).read())
    assert payload["version"] == 1
    assert [c["concept_id"] for c in payload["concepts"]] == ["c0", "c1", "c2"]
    c0 = payload["concepts"][0]
    for k in ("concept_id", "version", "name", "memory_type", "groundedness",
              "anchor_tx", "created_at", "axis_used", "axis_verified",
              "axis_felt", "axis_fluent", "domain_hint"):
        assert k in c0, f"{k} missing — the api read surface changed"
    assert set(payload["composition_edges"]) == {"from", "into"}
    assert "research_gaps" in payload
