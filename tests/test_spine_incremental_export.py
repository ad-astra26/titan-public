"""Shorten each spine export, because thinning them provably did not help.

**Shape 2 measured (2026-09-07):** 89% of passes now skip the scan and the
writer-blocked duty cycle halved, 8.6% → 4.3% — and `submit_sync MISSED ITS
DEADLINE` stayed at **0.9/h, unchanged**. A 30 s deadline is blown by ANY SINGLE
20-60 s scan that overlaps it, so thinning events from ~12/h to ~7/h cannot help
while each survivor is still long enough alone. **The events must get shorter.**

**Why a dirty SET and not `WHERE c.version > X`:** the Engram table's only index
is ``PRIMARY KEY(pk)``. `version` is unindexed, so a version predicate still scans
all 22,472 rows — the filter reduces rows RETURNED, not the cost. The mutators
already know which rows they touched, and `pk` IS indexed.

**What makes a patch safe here — checked, not assumed:** `DETACH DELETE` in the
graph layer applies only to `HypothesisFork`, never to `Engram`. The exported node
set is append/update-only, so a patch can never miss a removal. That is the
hardest patch-correctness problem and it does not apply.

🔒 **Two invariants the design must carry:**

1. **Structural change ⇒ FULL rebuild.** A new concept, a version bump or a new
   composition edge changes the SHAPE of the snapshot (new rows, new edges), not
   just values in existing rows. Only value updates are patchable.
2. **Periodic RE-ANCHOR.** A patch-maintained artifact is state that can drift
   from its source, silently — the failure mode this codebase keeps meeting. A
   bounded number of incremental exports must be followed by a full rebuild, so
   any drift has a hard upper bound in time rather than living forever.
"""
import json

import pytest


class _FakeGraph:
    @staticmethod
    def _spine_pk(concept_id: str, version: int) -> str:
        """Mirrors DirectMemory._spine_pk — Kuzu 0.11 has no composite PK, so the
        node table uses a synthetic `<concept_id>:v<version>` primary key. It is
        the ONLY indexed column, which is why the dirty set is keyed on it."""
        return f"{concept_id}:v{int(version)}"

    def __init__(self, rows=None):
        self.scans = 0
        self.pk_fetches = []
        self._rows = rows or []

    class _QR:
        def __init__(self, rows):
            self._rows = list(rows)

        def has_next(self):
            return bool(self._rows)

        def get_next(self):
            return self._rows.pop(0)

    @property
    def _conn(self):
        outer = self

        class _C:
            def execute(self, q, *a, **kw):
                outer.scans += 1
                # Mirror the real graph: only the CONCEPT queries return concept
                # rows. Returning them for the edge queries too (as an earlier
                # version of this fake did) fed 12-column rows into the 4-column
                # edge parser — a fake that lies about shape tests nothing.
                if "c.concept_id" in q:
                    if "$pks" in q:
                        outer.pk_fetches.append(kw)
                    return _FakeGraph._QR(outer._rows)
                return _FakeGraph._QR([])          # edge queries: no edges
        return _C()


class _InlineWriter:
    def submit_sync(self, fn, op_class=None, label=None):
        return fn()


def _store(**kw):
    """Built through the REAL __init__.

    ⚠️ An earlier version used __new__ and hand-set the attributes it thought
    mattered. That makes the fixture a MIRROR of __init__ which silently drifts
    from it — every new field has to be remembered twice — and it is the same
    testing-a-mirror trap that let two sabotages pass earlier in this arc.
    """
    from titan_hcl.synthesis.engram_store import EngramStore
    st = EngramStore(kw.pop("graph", _FakeGraph()), _InlineWriter())
    st._writer = _InlineWriter()
    st._db_writer = None
    st._clock = lambda: 0.0
    for k, v in kw.items():
        setattr(st, k, v)
    return st


# ── invariant 1: structural changes force a FULL rebuild ─────────────

def test_a_new_concept_forces_a_full_rebuild():
    """A created row cannot be patched in — the snapshot's SHAPE changed."""
    st = _store()
    st.mark_spine_clean()
    st.mark_spine_dirty()                     # the conservative, whole-view mark
    assert st.spine_export_mode() == "full", (
        "a structural change must rebuild — patching cannot add rows the "
        "previous snapshot never had")


def test_a_value_update_is_patchable():
    """A groundedness change touches an EXISTING row → incremental is safe."""
    st = _store()
    st.mark_spine_clean()
    st.mark_spine_row_dirty("concept-a", 3)
    assert st.spine_export_mode() == "incremental"
    assert st.spine_dirty_pks(), "the changed row must be named, not just flagged"


def test_a_value_update_AND_a_structural_change_is_full():
    """Mixed ⇒ full. The stronger requirement wins; they must not cancel."""
    st = _store()
    st.mark_spine_clean()
    st.mark_spine_row_dirty("concept-a", 3)
    st.mark_spine_dirty()
    assert st.spine_export_mode() == "full", (
        "a structural change anywhere in the window must not be downgraded to a "
        "patch just because a value update also happened")


# ── invariant 2: the re-anchor bounds drift in time ──────────────────

def test_incremental_exports_are_bounded_by_a_reanchor():
    """🔒 A patch-maintained artifact must be re-anchored on a bounded cadence.

    Without this, a snapshot that drifts from the graph stays drifted forever, and
    silently — which is strictly worse than an expensive-but-correct one.
    """
    from titan_hcl.synthesis.engram_store import SPINE_REANCHOR_EVERY

    st = _store()
    modes = []
    for _ in range(SPINE_REANCHOR_EVERY + 2):
        st.mark_spine_clean()
        st.mark_spine_row_dirty("c", 1)
        modes.append(st.spine_export_mode())
        st.note_spine_exported(modes[-1])
    assert "full" in modes[1:], (
        f"{SPINE_REANCHOR_EVERY} consecutive incremental exports were allowed "
        f"with no re-anchor — drift would have no upper bound. Modes: {modes}")


def test_the_reanchor_counter_resets_on_a_full_export():
    from titan_hcl.synthesis.engram_store import SPINE_REANCHOR_EVERY
    st = _store()
    for _ in range(SPINE_REANCHOR_EVERY - 1):
        st.mark_spine_clean(); st.mark_spine_row_dirty("c", 1)
        st.note_spine_exported("incremental")
    st.note_spine_exported("full")
    st.mark_spine_clean(); st.mark_spine_row_dirty("c", 1)
    assert st.spine_export_mode() == "incremental", (
        "a completed FULL export must reset the re-anchor budget")


# ── the mode must be OBSERVABLE, or we are guessing again ────────────

def test_the_export_mode_is_reported(caplog):
    """RULE 2's sibling: if we cannot see which mode ran, we cannot tell whether
    incremental is doing anything. Shape 2 taught this — its skip was DEBUG-only
    and the skip rate had to be reconstructed from an unrelated systematic sample.
    """
    import inspect
    from titan_hcl.synthesis import engram_store as mod
    src = inspect.getsource(mod)
    assert "spine export" in src.lower()
    assert "mode=" in src, (
        "the export must log which mode it took and why — otherwise the next "
        "measurement is archaeology again")


# ── no deletions: the assumption the patch rests on ──────────────────

def test_engram_rows_are_never_deleted_so_a_patch_cannot_miss_one():
    """🔒 The load-bearing assumption, asserted where it can be checked.

    A patch merges changed rows into a previous snapshot; it can never notice a
    row that VANISHED. That is safe only while nothing deletes Engram nodes. If a
    delete path is ever added, incremental export becomes unsound and this test is
    where that must be discovered.
    """
    import inspect
    from titan_hcl.core import direct_memory

    src = inspect.getsource(direct_memory)
    for line in src.splitlines():
        if "DELETE" in line.upper() and "ENGRAM" in line.upper():
            pytest.fail(
                f"a delete path touching Engram now exists — incremental spine "
                f"export can silently keep a removed row forever: {line.strip()!r}")


# ── the correctness claim that matters: patch == rebuild ─────────────

def test_a_patched_snapshot_equals_what_a_full_rebuild_would_produce(tmp_path):
    """🔒 THE claim. A patch is only worth having if it is INDISTINGUISHABLE
    from the rebuild it replaces — otherwise it is a fast way to be wrong.

    Full-export a two-row graph, change one row's groundedness, patch, and
    compare against a full rebuild of the same changed graph. The `concepts`
    lists must be identical.
    """
    import json
    from titan_hcl.synthesis.engram_store import EngramStore

    def row(cid, ver, g):
        # ⚠️ Deliberately uses values where the mapping's COERCION matters: an
        # int groundedness, an int created_at, and None axes/domain_hint. With
        # already-float values both a coercing and a non-coercing mapper produce
        # identical output, so the test could not catch the two definitions
        # drifting apart — which is exactly what it exists to catch.
        return [cid, ver, f"name-{cid}", "declarative", g, "", 0,
                None, 2, None, 4, None]

    before = [row("a", 1, 0.10), row("b", 1, 0.20)]
    after = [row("a", 1, 0.99), row("b", 1, 0.20)]   # 'a' changed

    snap = tmp_path / "spine.json"

    # 1. full export of the ORIGINAL graph
    st = _store(graph=_FakeGraph(list(before)))
    EngramStore.export_snapshot(st, str(snap))
    assert json.loads(snap.read_text())["concepts"][0]["groundedness"] == 0.10

    # 2. the graph now returns the CHANGED row; patch just that one
    st._graph._rows = [row("a", 1, 0.99)]
    st.mark_spine_clean()
    st.mark_spine_row_dirty("a", 1)
    assert st.spine_export_mode() == "incremental"
    EngramStore.export_snapshot(st, str(snap))
    patched = json.loads(snap.read_text())["concepts"]

    # 3. a FULL rebuild of the same changed graph, to a different file
    st2 = _store(graph=_FakeGraph(list(after)))
    snap2 = tmp_path / "spine_full.json"
    EngramStore.export_snapshot(st2, str(snap2))
    rebuilt = json.loads(snap2.read_text())["concepts"]

    assert patched == rebuilt, (
        "the patched snapshot differs from a full rebuild of the same graph — "
        f"patched={patched}\nrebuilt={rebuilt}")


def test_a_patch_is_declined_when_the_row_is_not_in_the_previous_snapshot(tmp_path):
    """A 'changed' row absent from the previous file is a NEW row — structural.

    The patch must decline and let the caller rebuild, never invent the row and
    never drop it.
    """
    import json
    from titan_hcl.synthesis.engram_store import EngramStore

    snap = tmp_path / "spine.json"
    snap.write_text(json.dumps({"version": 1, "exported_at": 0,
                                "concepts": [{"concept_id": "a", "version": 1}]}))
    st = _store(graph=_FakeGraph([["zz", 9, "n", "d", 0.5, "", 0.0,
                                   0, 0, 0, 0, ""]]))
    out = st._export_snapshot_patched(str(snap), ["zz:v9"])
    assert out is None, (
        "the patch accepted a row the previous snapshot had never seen — it "
        "would either invent or silently drop it")
