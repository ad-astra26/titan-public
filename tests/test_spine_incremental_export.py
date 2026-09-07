"""Shorten each spine export, because thinning them provably did not help."""
import json

import pytest


class _FakeGraph:
    @staticmethod
    def _spine_pk(concept_id: str, version: int) -> str:
        """Mirrors DirectMemory._spine_pk — Kuzu 0.11 has no composite PK, so the node table uses a synthetic
        `<concept_id>:v<version>` primary key. It is the ONLY indexed column, which is why the dirty set is keyed on
        it.
        """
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
    """Built through the REAL __init__."""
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
    """🔒 A patch-maintained artifact must be re-anchored on a bounded cadence."""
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
    """RULE 2's sibling: if we cannot see which mode ran, we cannot tell whether incremental is doing anything. Shape
    2 taught this — its skip was DEBUG-only and the skip rate had to be reconstructed from an unrelated systematic
    sample.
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
    """🔒 The load-bearing assumption, asserted where it can be checked."""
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
    """🔒 THE claim. A patch is only worth having if it is INDISTINGUISHABLE from the rebuild it replaces — otherwise
    it is a fast way to be wrong.
    """
    import json
    from titan_hcl.synthesis.engram_store import EngramStore

    def row(cid, ver, g):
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
    """A 'changed' row absent from the previous file is a NEW row — structural."""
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



def test_a_full_export_names_the_reason_that_forced_it():
    """THE CLAIM: `mode=full` must say WHICH mutation forced the rebuild."""
    st = _store()
    st.mark_spine_clean()
    st.mark_spine_dirty("create_concept")
    assert st.spine_export_mode() == "full"
    assert "create_concept" in st.spine_full_reasons(), (
        "a structural mark must record what it was — otherwise the next "
        "question about full exports needs archaeology again")


def test_multiple_reasons_in_one_window_are_all_kept():
    """A window can contain several kinds of change; one must not mask another."""
    st = _store()
    st.mark_spine_clean()
    st.mark_spine_dirty("create_concept")
    st.mark_spine_dirty("add_composition_edge")
    st.mark_spine_dirty("create_concept")
    r = st.spine_full_reasons()
    assert "create_concept" in r and "add_composition_edge" in r
    assert isinstance(r, dict) and r["create_concept"] == 2, (
        f"reasons must be COUNTED — one rare structural change and one that "
        f"fires constantly need different fixes. Got {r!r}")


def test_the_reasons_clear_with_the_flag():
    """Reasons describe the CURRENT window; carrying them over would misattribute the next export."""
    st = _store()
    st.mark_spine_dirty("create_concept")
    st.begin_spine_export()
    assert st.spine_full_reasons() == {}


def test_every_structural_mark_site_passes_a_reason():
    """🔒 Closes the class: an un-named structural mark is invisible again."""
    import ast
    import inspect
    from titan_hcl.synthesis import engram_store as mod

    tree = ast.parse(inspect.getsource(mod))
    bare = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = getattr(node.func, "attr", None)
        if fn == "mark_spine_dirty" and not node.args and not node.keywords:
            bare.append(getattr(node, "lineno", "?"))
    assert not bare, (
        f"mark_spine_dirty() called with no reason at line(s) {bare} — that "
        f"full export will be unattributable in the logs")


def test_a_completed_export_leaves_nothing_to_do(tmp_path):
    """🔒 THE POST-CONDITION whose absence hid a real bug."""
    from titan_hcl.synthesis.engram_store import EngramStore

    def row(cid, ver, g):
        return [cid, ver, f"n{cid}", "declarative", g, "", 0, None, 2, None, 4, None]

    snap = tmp_path / "s.json"
    st = _store(graph=_FakeGraph([row("a", 1, 0.1), row("b", 1, 0.2)]))
    EngramStore.export_snapshot(st, str(snap))              # full
    assert st.spine_export_mode() == "none", (
        "a completed FULL export must leave nothing pending")

    st._graph._rows = [row("a", 1, 0.9)]
    st.mark_spine_row_dirty("a", 1)
    EngramStore.export_snapshot(st, str(snap))              # incremental
    assert st.spine_export_mode() == "none", (
        "a completed INCREMENTAL export left the dirty set populated — every "
        "later pass will re-patch the same rows and rewrite the whole snapshot")
    assert st.spine_dirty_pks() == set()


def test_the_export_LOG_actually_carries_the_reason(tmp_path, caplog):
    """🔒 Drive the export and read the LOG — not the accessor."""
    import logging
    from titan_hcl.synthesis.engram_store import EngramStore

    st = _store(graph=_FakeGraph([]))
    st.mark_spine_clean()
    st.mark_spine_dirty("create_concept")

    with caplog.at_level(logging.INFO):
        EngramStore.export_snapshot(st, str(tmp_path / "s.json"))

    line = [r.getMessage() for r in caplog.records if "spine export mode=" in r.getMessage()]
    assert line, f"no export line logged at all: {caplog.text[-400:]}"
    assert "full_reasons=create_conceptx1" in line[0], (
        f"the export logged its reasons as empty — the whole point of the "
        f"instrumentation. Got: {line[0]!r}")
