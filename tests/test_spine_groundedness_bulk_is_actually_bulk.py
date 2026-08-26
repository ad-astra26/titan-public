"""`spine_update_groundedness_bulk` must issue one statement per axis-SHAPE, not one per row.

🚨 **The defect.** The method was called *"Bulk variant"* by its own docstring and was a Python
`for` loop issuing one `MATCH (c:Engram {pk:$pk}) SET …` per row. The 2026-08-23 fix removed the
per-row EXISTENCE PROBE — 38 750 → 19 375 queries, a real halving — and left the per-row
ROUND-TRIP, which is why `BUG-WRITER-OPS-AVERAGE-10-SECONDS` kept reporting *"it did not reduce the
WORK"*: `[V]` ~10.4 ms per Kuzu call × 19 375 rows ≈ **201 s per pass**.

`UNWIND $rows` was **measured before being designed on** (`UNWIND` appears nowhere else in this
codebase and `kuzu.Connection` has no `execute_many`). Probed on kuzu 0.11.3, 2 000 rows:
**per-row 10.90 s · prepared loop 6.17 s · `UNWIND $rows` 0.19 s — 57×.**

⚠️ **The count is asserted, not the speed.** A timing assertion on a shared, swap-thrashing box is
a flaky test that eventually gets deleted; the statement COUNT is the property that actually
changed and it is deterministic.
"""
from __future__ import annotations

import shutil
import tempfile

import pytest

kuzu = pytest.importorskip("kuzu")

from titan_hcl.core.direct_memory import TitanKnowledgeGraph  # noqa: E402


class _CountingConn:
    """Wraps a real Kuzu connection and counts `execute` calls. The count IS the assertion —
    a test that only checked the resulting values would pass just as happily over 19 375
    statements as over one, which is precisely the bug."""

    def __init__(self, inner):
        self._inner = inner
        self.executes = 0

    def execute(self, *a, **k):
        self.executes += 1
        return self._inner.execute(*a, **k)

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.fixture()
def graph():
    d = tempfile.mkdtemp(prefix="titan_spine_bulk_test_")
    # kuzu 0.11 refuses an EXISTING directory as a database path, so point it at a
    # not-yet-created child of the tmpdir rather than the tmpdir itself.
    db = kuzu.Database(f"{d}/graph")
    raw = kuzu.Connection(db)
    raw.execute(
        "CREATE NODE TABLE Engram(pk STRING, groundedness DOUBLE, axis_used DOUBLE, "
        "axis_verified DOUBLE, axis_felt DOUBLE, axis_fluent DOUBLE, PRIMARY KEY(pk))")
    conn = _CountingConn(raw)
    g = TitanKnowledgeGraph.__new__(TitanKnowledgeGraph)   # no full init — only the conn is needed
    g._conn = conn
    yield g, conn, raw
    shutil.rmtree(d, ignore_errors=True)


def _seed(raw, n):
    raw.execute(
        "UNWIND range(0,%d) AS i CREATE (:Engram {pk: 'c'+cast(i AS STRING)+':v1', "
        "groundedness: 0.0, axis_used: 0.0, axis_verified: 0.0, axis_felt: 0.0, "
        "axis_fluent: 0.0})" % (n - 1))


def test_one_statement_per_shape_not_one_per_row(graph):
    g, conn, raw = graph
    N = 300
    _seed(raw, N)
    conn.executes = 0
    updates = [(f"c{i}", 1, i / N, None) for i in range(N)]
    written = g.spine_update_groundedness_bulk(updates)

    assert written == N, f"reported {written} rows written, expected {N}"
    assert conn.executes <= 2, (
        f"{conn.executes} statements for {N} rows of ONE shape — still a per-row round-trip. "
        f"That is the whole bug: ~10.4 ms per Kuzu call x 19 375 rows is ~201 s per pass.")


def test_the_values_actually_land(graph):
    g, conn, raw = graph
    _seed(raw, 5)
    g.spine_update_groundedness_bulk([(f"c{i}", 1, 0.5 + i / 100.0, None) for i in range(5)])
    got = {}
    qr = raw.execute("MATCH (e:Engram) RETURN e.pk, e.groundedness")
    while qr.has_next():
        pk, val = qr.get_next()
        got[pk] = round(val, 6)
    assert got == {f"c{i}:v1": round(0.5 + i / 100.0, 6) for i in range(5)}, got


def test_mixed_axis_shapes_all_land_correctly(graph):
    """🚨 The reason this is grouped rather than one query. A row carries `axes` only for the keys
    that changed, so one statement cannot serve every row — and a naive single query would either
    drop the axes or clobber unchanged ones back to a default."""
    g, conn, raw = graph
    _seed(raw, 4)
    g.spine_update_groundedness_bulk([
        ("c0", 1, 0.10, None),                              # shape: ()
        ("c1", 1, 0.20, {"used": 0.9}),                     # shape: (used,)
        ("c2", 1, 0.30, {"fluent": 0.8}),                   # shape: (fluent,)
        ("c3", 1, 0.40, {"used": 0.7, "fluent": 0.6}),      # shape: (used, fluent)
    ])
    rows = {}
    qr = raw.execute("MATCH (e:Engram) RETURN e.pk, e.groundedness, e.axis_used, e.axis_fluent")
    while qr.has_next():
        pk, gnd, used, fluent = qr.get_next()
        rows[pk] = (round(gnd, 6), round(used, 6), round(fluent, 6))
    assert rows["c0:v1"] == (0.10, 0.0, 0.0), rows["c0:v1"]
    assert rows["c1:v1"] == (0.20, 0.9, 0.0), rows["c1:v1"]
    assert rows["c2:v1"] == (0.30, 0.0, 0.8), rows["c2:v1"]
    assert rows["c3:v1"] == (0.40, 0.7, 0.6), rows["c3:v1"]
    assert conn.executes <= 4, f"{conn.executes} statements for 4 distinct shapes"


def test_an_unmatched_pk_does_not_lose_the_good_rows(graph):
    """Soft-fail parity with the loop this replaced: a row that matches nothing must not cost the
    others. A batch that aborted wholesale would silently lose thousands of good updates to one
    malformed pk."""
    g, conn, raw = graph
    _seed(raw, 3)
    written = g.spine_update_groundedness_bulk([
        ("c0", 1, 0.11, None),
        ("does_not_exist", 99, 0.99, None),
        ("c2", 1, 0.33, None),
    ])
    got = {}
    qr = raw.execute("MATCH (e:Engram) RETURN e.pk, e.groundedness")
    while qr.has_next():
        pk, val = qr.get_next()
        got[pk] = round(val, 6)
    assert got["c0:v1"] == 0.11 and got["c2:v1"] == 0.33, got
    assert written >= 2


def test_an_empty_update_list_is_a_no_op(graph):
    g, conn, raw = graph
    conn.executes = 0
    assert g.spine_update_groundedness_bulk([]) == 0
    assert conn.executes == 0, "an empty batch still talked to the database"
