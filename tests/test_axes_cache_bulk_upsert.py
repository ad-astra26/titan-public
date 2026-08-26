"""`BUG-AXES-CACHE-REPEATS-THE-SAME-N-PLUS-1-20260823` — the axes cache must be written in BULK.

🚨 **The defect.** `RecallAttribution.update_axes_cache` is handed all ~19.4k rows by the dream
recompute and does, **per row**, a `SELECT 1 FROM engram_recall_stats …` followed by an `INSERT` or
an `UPDATE` — **~38 750 DuckDB queries inside ONE fire-and-forget writer op**.

⚠️ **Why it is less visible than its twin** (`BUG-WRITER-OPS-AVERAGE-10-SECONDS`, fixed): it is
`submit()`, not `submit_sync()`, so **no caller ever times out on it and nothing logs**. It still
occupies the single writer thread for the whole pass.

**Two things this test pins that a naive fix gets wrong:**

1. **The existence probe is not needed at all.** `engram_recall_stats` declares
   `PRIMARY KEY (engram_id, version)`, so DuckDB's native `ON CONFLICT … DO UPDATE` does insert-or-
   update in one statement. The probe asks the database a question its own constraint already
   answers.

2. **The caller must NOT pre-chunk.** `submit_batch`'s own docstring records what that cost:
   *"Caller-side chunking forced 39 round-trips, inflated the recompute 366s→457s and consolidation
   83–192s→790s, and silently dropped 1,000 rows when two chunks reported a missed deadline."*
   The writer slices; the caller hands over raw rows. The bug entry's phrase "chunked submission" is
   therefore a trap if read as "chunk it yourself".
"""
from __future__ import annotations

import pytest

duckdb = pytest.importorskip("duckdb")

from titan_hcl.synthesis.recall_attribution import RecallAttribution  # noqa: E402
from titan_hcl.synthesis.writer import InlineWriter  # noqa: E402


class _CountingConn:
    """Passes through to a real DuckDB connection, counting statements.

    The count IS the assertion. A test that only checked the resulting rows would pass just as
    happily over 38 750 queries as over 2 — which is the entire bug.
    """

    def __init__(self, inner):
        self._inner = inner
        self.execute_calls = 0
        self.executemany_calls = 0

    def execute(self, *a, **k):
        self.execute_calls += 1
        return self._inner.execute(*a, **k)

    def executemany(self, *a, **k):
        self.executemany_calls += 1
        return self._inner.executemany(*a, **k)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _fixture(n_rows: int):
    conn = _CountingConn(duckdb.connect(":memory:"))
    ra = RecallAttribution(conn, InlineWriter())
    assert ra.ensure_schema() is True, "schema did not build — the fixture is wrong"
    rows = [{"concept_id": f"e{i}", "version": 1, "used": float(i), "verified": 0.5,
             "felt": 0.25, "fluent": 0.125} for i in range(n_rows)]
    return conn, ra, rows


def test_it_does_NOT_issue_a_query_per_row():
    """The claim, as a number. 500 rows must not cost ~1000 statements."""
    conn, ra, rows = _fixture(500)
    before = conn.execute_calls + conn.executemany_calls
    ra.update_axes_cache(rows)
    spent = (conn.execute_calls + conn.executemany_calls) - before

    assert spent < 50, (
        f"{spent} statements for 500 rows — that is still the N+1. The PRIMARY KEY "
        f"(engram_id, version) already answers the existence question the probe asks, so one "
        f"executemany with ON CONFLICT DO UPDATE replaces both statements per row.")


def test_absent_rows_are_INSERTED_and_present_rows_are_UPDATED():
    """Upsert semantics, both directions — the probe's whole job, done by the constraint."""
    conn, ra, rows = _fixture(3)
    ra.update_axes_cache(rows)                       # all three absent -> inserted
    got = dict(conn.execute(
        "SELECT engram_id, axis_used FROM engram_recall_stats ORDER BY engram_id").fetchall())
    assert got == {"e0": 0.0, "e1": 1.0, "e2": 2.0}, got

    for r in rows:                                    # now all three present -> updated
        r["used"] = r["used"] + 100.0
    ra.update_axes_cache(rows)
    got = dict(conn.execute(
        "SELECT engram_id, axis_used FROM engram_recall_stats ORDER BY engram_id").fetchall())
    assert got == {"e0": 100.0, "e1": 101.0, "e2": 102.0}, (
        f"a second pass did not UPDATE in place — upsert is broken: {got}")


def test_the_other_counters_on_an_existing_row_are_NOT_clobbered():
    """🚨 The subtle one. `engram_recall_stats` also holds `surfaced_count` / `cited_count`, which
    this method does not own. An UPSERT that lists every column would reset a live counter to its
    default on every dream — silent data loss that no axes assertion would ever catch."""
    conn, ra, rows = _fixture(1)
    conn.execute("INSERT INTO engram_recall_stats (engram_id, version, surfaced_count, "
                 "cited_count) VALUES ('e0', 1, 42, 7)")
    ra.update_axes_cache(rows)
    surfaced, cited, used = conn.execute(
        "SELECT surfaced_count, cited_count, axis_used FROM engram_recall_stats "
        "WHERE engram_id = 'e0'").fetchone()
    assert (surfaced, cited) == (42, 7), (
        f"the upsert clobbered counters it does not own: surfaced={surfaced} cited={cited}")
    assert used == 0.0, "the axes it DOES own were not written"


def test_the_caller_hands_over_RAW_ROWS_and_lets_the_writer_slice():
    """`submit_batch`'s invariant, asserted rather than trusted: the caller passes the whole row
    list. Caller-side chunking is what silently dropped 1 000 rows on 2026-08-23."""
    seen = {}

    class _SpyWriter(InlineWriter):
        def submit_batch(self, items, apply, **kw):
            seen["n_items"] = len(items)
            seen["calls"] = seen.get("calls", 0) + 1
            return super().submit_batch(items, apply, **kw)

    conn = _CountingConn(duckdb.connect(":memory:"))
    ra = RecallAttribution(conn, _SpyWriter())
    ra.ensure_schema()
    rows = [{"concept_id": f"e{i}", "version": 1, "used": 1.0,
             "verified": 0.0, "felt": 0.0, "fluent": 0.0} for i in range(400)]
    ra.update_axes_cache(rows)

    assert seen.get("calls") == 1, (
        f"expected ONE submit_batch handing over every row; got {seen.get('calls')} — "
        f"that is caller-side chunking")
    assert seen.get("n_items") == 400, (
        f"the caller pre-chunked: submit_batch received {seen.get('n_items')} of 400 rows")


def test_rows_without_a_concept_id_are_skipped_not_written():
    """Pre-existing behaviour that must survive the rewrite."""
    conn, ra, rows = _fixture(2)
    rows.append({"concept_id": "", "version": 1, "used": 9.0})
    rows.append({"version": 1, "used": 9.0})
    ra.update_axes_cache(rows)
    n = conn.execute("SELECT count(*) FROM engram_recall_stats").fetchone()[0]
    assert n == 2, f"expected the 2 valid rows only, got {n}"


# ── the assertion whose ABSENCE let a regression ship ───────────────────────

def test_the_write_is_SET_BASED_not_row_at_a_time():
    """🚨 THE TEST THAT WAS MISSING, and its absence is why a slower implementation shipped.

    On 2026-08-26 this method was 'fixed' with `executemany` + `ON CONFLICT`. Every test above
    passed — the values were right, the counters survived, the statement count collapsed. And it was
    **0.5-0.8x, i.e. SLOWER than the per-row loop it replaced**, which only showed up in production
    telemetry as `update_axes_cache` jumping from 10.8 s to 119.3 s and becoming the top consumer.

    **Fewer statements is not the same claim as faster.** DuckDB is columnar: resolving a conflict
    per row is its worst case. The durable property is therefore not a count but a SHAPE — stage the
    rows, then act on them as a set.
    """
    import ast
    import inspect
    import textwrap
    from titan_hcl.synthesis import recall_attribution

    # ⚠️ Check the SQL ACTUALLY EXECUTED, not the prose around it. Two earlier drafts of this very
    # assertion failed on the method's own explanation: first on a `#` comment mentioning
    # `ON CONFLICT`, then on the DOCSTRING mentioning it — both while explaining why it was removed.
    # (Third variant of the prose-vs-code trap today, after "DETACH DELETE handles this" and
    # `kuzu_node_will_drop`.) So: only string arguments passed to execute/executemany count.
    tree = ast.parse(textwrap.dedent(inspect.getsource(
        recall_attribution.RecallAttribution.update_axes_cache)))
    queries = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("execute", "executemany")):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    queries.append(arg.value)
    assert queries, "no SQL found in update_axes_cache — the guard cannot read its own input"
    src = " ".join(queries)
    assert "_axes_in" in src and "FROM _axes_in" in src, (
        "the write is not staged — rows are being resolved individually, which is DuckDB's worst "
        "case and measured SLOWER than the per-row loop this replaced")
    assert "ON CONFLICT" not in src, (
        "ON CONFLICT is back. [V] measured on this schema it is 0.5-0.8x the per-row loop: "
        "1000 rows/all-update per-row 18.8s vs ON CONFLICT ~12.5s vs staged 3.5s")


def test_staged_actually_BEATS_the_per_row_loop_on_this_box(tmp_path):
    """A RATIO, not a threshold — deliberately.

    An absolute timing assertion on a shared, swap-thrashing box is a flaky test that eventually
    gets deleted. Measuring BOTH implementations in the same run under the same load makes the
    comparison sound while the absolute numbers stay meaningless. This is the check that would have
    failed the ON CONFLICT change on the day it was written.
    """
    import time

    conn = _CountingConn(duckdb.connect(":memory:"))
    ra = RecallAttribution(conn, InlineWriter())
    ra.ensure_schema()
    N = 400
    rows = [{"concept_id": f"e{i}", "version": 1, "used": float(i), "verified": 0.5,
             "felt": 0.25, "fluent": 0.125} for i in range(N)]

    t = time.time()
    ra.update_axes_cache(rows)          # staged
    staged = time.time() - t

    # the implementation this replaced, run against the same live table
    t = time.time()
    for r in rows:
        eid, ver = r["concept_id"], r["version"]
        ex = conn.execute("SELECT 1 FROM engram_recall_stats WHERE engram_id = ? AND version = ?",
                          [eid, ver]).fetchone()
        if ex is None:
            conn.execute("INSERT INTO engram_recall_stats (engram_id, version, axis_used) "
                         "VALUES (?, ?, ?)", [eid, ver, r["used"]])
        else:
            conn.execute("UPDATE engram_recall_stats SET axis_used = ? "
                         "WHERE engram_id = ? AND version = ?", [r["used"], eid, ver])
    per_row = time.time() - t

    assert staged * 2 <= per_row, (
        f"the staged write ({staged:.3f}s) is not at least 2x faster than the per-row loop "
        f"({per_row:.3f}s) it replaced. Measured offline this gap is 5-19x; anything near parity "
        f"means the set-based path has been lost.")
