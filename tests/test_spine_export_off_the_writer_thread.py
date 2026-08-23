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
    """The api read surface must lose nothing. The CONCEPT fields stay exactly
    as they were; the edges moved to a sibling and must still be reachable."""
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
    assert "research_gaps" in payload
    # `composition_edges` deliberately MOVED to the sibling file (2026-08-23).
    # Nothing is lost — assert it is still REACHABLE, which is what the api
    # read surface actually depends on.
    from titan_hcl.synthesis.engram_store import _EDGES_SNAPSHOT_NAME
    sib = os.path.join(os.path.dirname(snap), _EDGES_SNAPSHOT_NAME)
    assert os.path.exists(sib), "edges vanished rather than moved"
    assert set(json.loads(open(sib).read())["composition_edges"]) == {"from", "into"}


# ── the edges split (2026-08-23) ──────────────────────────────────────
# `composition_edges` was 23.3 MB of a 28.9 MB snapshot — 81 % — with exactly
# ONE consumer (the api per-engram detail endpoint), while metrics, the chat
# reader, soul_diary and agency all parsed them and never looked. The edges
# MOVE to a sibling file; they are not copied, so no fact gains a second home.


def test_edges_move_to_a_sibling_file_and_both_are_stamped(writer, tmp_path):
    from titan_hcl.synthesis.engram_store import _EDGES_SNAPSHOT_NAME

    store = _store(writer, 4)
    snap = str(tmp_path / "spine_snapshot.json")
    store.export_snapshot(snap)

    concepts = json.loads(open(snap).read())
    edges_file = tmp_path / _EDGES_SNAPSHOT_NAME
    assert edges_file.exists(), "the edge file was not written"
    edges = json.loads(edges_file.read_text())

    # the big key is GONE from the hot file...
    assert "composition_edges" not in concepts
    # ...but leaves a signpost, so a stale reader cannot silently get {} and
    # conclude "no edges" — the false green this split could have created.
    assert concepts["composition_edges_moved_to"] == _EDGES_SNAPSHOT_NAME
    assert set(edges["composition_edges"]) == {"from", "into"}

    # both stamped identically, so a reader can DETECT skew
    assert concepts["snapshot_id"] == edges["snapshot_id"]


def test_api_reads_the_sibling_and_flags_skew(writer, tmp_path):
    from titan_hcl.api import synthesis_engram_handlers as h
    from titan_hcl.synthesis.engram_store import _EDGES_SNAPSHOT_NAME

    store = _store(writer, 3)
    snap = str(tmp_path / "spine_snapshot.json")
    store.export_snapshot(snap)
    concepts = json.loads(open(snap).read())

    edges, skew = h._load_edges(concepts, snap)
    assert set(edges) == {"from", "into"}
    assert skew is False

    # a genuinely mismatched pair must be REPORTED, not silently joined
    ef = tmp_path / _EDGES_SNAPSHOT_NAME
    stale = json.loads(ef.read_text())
    stale["snapshot_id"] = 1.0
    ef.write_text(json.dumps(stale))
    h._SNAPSHOT_CACHE.clear()
    _edges, skew2 = h._load_edges(concepts, snap)
    assert skew2 is True, (
        "concepts and edges from different generations were joined without "
        "anyone noticing")


def test_pre_split_snapshot_still_works(writer, tmp_path):
    """A snapshot written before the split carries edges inline. The reader
    must keep honouring it — the file on disk outlives the deploy."""
    from titan_hcl.api import synthesis_engram_handlers as h

    legacy = {"version": 1, "concepts": [],
              "composition_edges": {"from": [["a", 1], ["b", 1]], "into": []}}
    edges, skew = h._load_edges(legacy, str(tmp_path / "spine_snapshot.json"))
    assert edges == legacy["composition_edges"]
    assert skew is False


def test_a_failed_edge_write_does_not_publish_a_torn_pair(writer, tmp_path, monkeypatch):
    """Edges are written FIRST and concepts last, so concepts is the commit
    point. If the edge write fails, no concepts file may claim that
    generation — a reader would join fresh concepts to stale edges forever."""
    import titan_hcl.synthesis.engram_store as es

    store = _store(writer, 3)
    snap = str(tmp_path / "spine_snapshot.json")
    monkeypatch.setattr(es, "_atomic_write_json", lambda p, d: False)
    n = store.export_snapshot(snap)
    assert n == 0
    assert not os.path.exists(snap), (
        "a concepts file was published even though its edge file failed to "
        "write — that is the torn pair the write order exists to prevent")
