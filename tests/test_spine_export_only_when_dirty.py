"""The spine export must not re-scan a 22,472-node graph that has not changed."""
import pytest


class _FakeGraph:
    """Records mutations; serves empty result sets."""

    def __init__(self):
        self.scans = 0

    class _QR:
        def has_next(self):
            return False

    def _conn_execute(self, *a, **kw):
        self.scans += 1
        return self._QR()

    @property
    def _conn(self):
        outer = self

        class _C:
            def execute(self, *a, **kw):
                return outer._conn_execute(*a, **kw)
        return _C()


class _InlineWriterBase:
    def submit_sync(self, fn, op_class=None, label=None):
        return fn()


def _store(tmp_path):
    """An EngramStore built through the REAL __init__."""
    from titan_hcl.synthesis.engram_store import EngramStore

    st = EngramStore(_FakeGraph(), _InlineWriterBase())
    st._db_writer = None
    return st


def test_a_clean_spine_is_not_re_scanned(tmp_path):
    """THE CLAIM: no mutation since the last export → no scan at all."""
    st = _store(tmp_path)
    st.mark_spine_clean()
    before = st._graph.scans
    assert st.spine_needs_export() is False, (
        "an unchanged spine must not be re-exported — this is the 8.6% writer "
        "duty cycle the fix exists to remove")
    assert st._graph.scans == before, "checking dirtiness must not scan"


def test_a_mutation_makes_the_next_export_run(tmp_path):
    st = _store(tmp_path)
    st.mark_spine_clean()
    assert st.spine_needs_export() is False
    st.mark_spine_dirty()
    assert st.spine_needs_export() is True


def test_the_first_export_after_boot_always_runs():
    """A fresh store must export once — the snapshot may not exist on disk yet."""
    from titan_hcl.synthesis.engram_store import EngramStore

    st = EngramStore(_FakeGraph(), object())
    assert st.spine_needs_export() is True, (
        "a newly constructed store must start DIRTY, or a restart with no "
        "mutations would leave the cross-process snapshot missing forever")


def test_a_mutation_DURING_the_export_is_not_lost(tmp_path):
    """🔒 The ordering invariant, driven through the REAL export_snapshot."""
    from titan_hcl.synthesis.engram_store import EngramStore

    class _InlineWriter:
        def submit_sync(self, fn, op_class=None, label=None):
            return fn()

    class _MutatingGraph(_FakeGraph):
        """Marks the spine dirty during the first scan — a write landing mid-export."""

        def __init__(self, store_ref):
            super().__init__()
            self._store_ref = store_ref

        def _conn_execute(self, *a, **kw):
            if self.scans == 0:
                self._store_ref[0].mark_spine_dirty()
            return super()._conn_execute(*a, **kw)

    ref: list = []
    st = EngramStore(_MutatingGraph(ref), _InlineWriter())
    st._db_writer = None
    st._clock = lambda: 0.0
    ref.append(st)

    EngramStore.export_snapshot(st, str(tmp_path / "spine.json"))

    assert st.spine_needs_export() is True, (
        "a mutation that landed DURING the export was swallowed by the clear — "
        "it will not reach the snapshot until some later, unrelated write "
        "dirties the flag again. A silently stale snapshot is worse than an "
        "expensive fresh one. Clear BEFORE the read, never after.")


def test_every_export_relevant_mutator_marks_the_spine_dirty():
    """🔒 Closes the CLASS: a new mutator that forgets the flag fails HERE."""
    import inspect
    from titan_hcl.synthesis import engram_store as mod

    src = inspect.getsource(mod)
    mutators = [
        "spine_create_concept_node",
        "spine_update_groundedness",
        "spine_update_groundedness_bulk",
        "spine_add_composition_edge",
        "spine_set_domain_hint",
    ]
    present = [m for m in mutators if f".{m}(" in src]
    assert present, "no graph mutators found — has EngramStore been restructured?"
    assert "mark_spine_dirty" in src, "the dirty-marking path is gone entirely"

    # Every mutating call must have a mark_spine_dirty within its enclosing def.
    tree = __import__("ast").parse(src)
    ast = __import__("ast")
    missing = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        body = ast.unparse(fn)
        if any(f".{m}(" in body for m in mutators):
            if ("mark_spine_dirty" not in body
                    and "mark_spine_row_dirty" not in body):
                missing.append(fn.name)
    assert not missing, (
        f"these EngramStore methods mutate the spine and never mark it dirty: "
        f"{missing} — the cross-process snapshot would silently stop reflecting "
        f"them")


# ── RULE 2: does the PRODUCT actually skip? ──────────────────────────

def test_export_snapshot_skips_the_scan_when_clean(tmp_path):
    """THE WIRING GATE: the flag is worthless unless `export_snapshot` obeys it."""
    from titan_hcl.synthesis.engram_store import EngramStore

    st = EngramStore(_FakeGraph(), _InlineWriterBase())
    st._db_writer = None
    st.mark_spine_clean()
    st._spine.last_rows = 4242

    out = EngramStore.export_snapshot(st, str(tmp_path / "spine.json"))
    assert st._graph.scans == 0, (
        "export_snapshot scanned the graph despite the spine being unchanged — "
        "the 8.6% writer duty cycle is still being paid")
    assert out == 4242, (
        "a skipped pass must report the rows actually on disk, not 0 — "
        "reporting 0 would make a healthy snapshot look empty")
    assert not (tmp_path / "spine.json").exists(), (
        "a skipped pass must not rewrite the file either")


def test_export_snapshot_runs_and_clears_when_dirty(tmp_path):
    """The positive: a dirty spine still exports, and the flag ends clean."""
    from titan_hcl.synthesis.engram_store import EngramStore

    class _InlineWriter:
        """Runs @on_writer closures inline — the real dispatch is a thread queue, and this test is about the skip
        decision, not the queue.
        """

        def submit_sync(self, fn, op_class=None, label=None):
            return fn()

    st = EngramStore(_FakeGraph(), _InlineWriter())
    st._db_writer = None
    st._clock = lambda: 0.0

    EngramStore.export_snapshot(st, str(tmp_path / "spine.json"))
    assert st._graph.scans >= 1, "a dirty spine must actually be re-read"
    assert st.spine_needs_export() is False, (
        "the flag must be clear after a completed export, or every pass "
        "re-exports and the fix does nothing")
