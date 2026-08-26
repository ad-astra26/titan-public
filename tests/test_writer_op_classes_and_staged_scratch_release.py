"""Three cheap fixes, each of which was costing something real.

🚨 **1 — a pure SELECT submitted as WRITE.** `submit_sync`'s default is WRITE, and an abandoned
WRITE is *deliberately still run* (`writer.py:444-457`) because dropping a queued write is silent
data loss. `presence_rollup` and `autobiography_seal` both submitted **pure SELECTs** that way, so a
timed-out fold read was **guaranteed to execute after its caller had given up**, and the retry made
it two units of work. Two sequential WRITE submits at 30 s each are also *exactly* the unexplained
**60.007 s** constant.

🚨 **2 — `fork_gc._plan_prune` was WRITE, and `sweep()` calls it ONCE PER FORK.** Its own docstring
says it *"Builds a PrunePlan without executing any writes"*. Under the default `dry_run=True` the
per-sweep budget never decrements (`fork_gc.py:216-221`), so the `budget <= 0` skip never fires and
**every ended fork paid a 30 s-deadline round-trip**. The N+1 that bug closed inside
`pending_gc_targets` had simply moved to the loop above it.

🚨 **3 — a consumed-once stage whose scratch dir nothing releases.** `_take_fresh_staged_event`
clears `self._staged_event` *before* returning, so the instant a stage is taken and not shipped,
**nothing references it and its ~900 MB scratch dir is unreachable.** `[V]` ~5.3 GB/day of `/tmp`
while backups were halted for 68 days. The janitor sweeps these at `-mmin +120` — but *a resource is
freed by the code that orphaned it, or it is not freed at all.*
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


# ── 1 + 2 · op classes ──────────────────────────────────────────────────────

def test_the_two_fold_reads_are_submitted_as_READ_not_WRITE():
    """Asserted on the SOURCE because these run inside a live writer thread; the property is which
    op_class reaches `submit_sync`, and that is textual and unambiguous."""
    for rel in ("titan_hcl/synthesis/presence_rollup.py",
                "titan_hcl/synthesis/autobiography_seal.py"):
        body = (ROOT / rel).read_text(encoding="utf-8")
        assert "submit_sync(_read, op_class=READ)" in body, (
            f"{rel} still submits a pure SELECT with the WRITE default. An abandoned WRITE is "
            f"STILL RUN by design, so every timed-out fold read executes after its caller gave up.")
        assert "import READ" in body, f"{rel} uses READ without importing it — NameError at runtime"


def test_plan_prune_is_a_READ_op():
    """It builds a PrunePlan and executes no writes — verified 2026-08-26, its only DB calls are
    `SELECT COUNT(*)` and `SELECT tx_hash`. As WRITE it cost one 30 s submit_sync PER FORK."""
    from titan_hcl.synthesis import fork_gc
    cls = getattr(fork_gc.ForkGC._plan_prune, "_titan_op_class", None)
    assert cls == "READ", (
        f"_plan_prune op_class is {cls!r}, expected 'READ'. sweep() calls it once per fork, and "
        f"under dry_run the budget never decrements — so every ended fork pays a writer round-trip.")


def test_plan_prune_really_does_not_write():
    """🚨 The claim the reclassification RESTS on. If this ever fails, the op class must go back to
    WRITE before anything else — an abandoned READ is SKIPPED, so a READ that mutates would drop a
    real write silently.

    ⚠️ Checked with `ast` over the STRING LITERALS ONLY, deliberately. A keyword scan over the
    source text produced two false positives on the first attempt: `DELETE` inside the comment
    *"DETACH DELETE handles this automatically"*, and `DROP` inside the field name
    `kuzu_node_will_drop`. A crude scan that cries wolf on comments is how a real guard gets
    disabled."""
    import ast
    import inspect
    import textwrap
    from titan_hcl.synthesis import fork_gc

    tree = ast.parse(textwrap.dedent(inspect.getsource(fork_gc.ForkGC._plan_prune)))
    literals = [n.value for n in ast.walk(tree)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert literals, "no string literals parsed — the guard cannot read its own input"
    for lit in literals:
        up = " " + lit.upper() + " "
        for verb in (" DELETE ", " MERGE ", " INSERT ", " UPDATE ", " CREATE ", " DROP ", " SET "):
            assert verb not in up, (
                f"_plan_prune contains a query with {verb.strip()!r}: {lit[:80]!r}. It is classed "
                f"READ, and an abandoned READ is SKIPPED — re-verify before trusting the class.")


# ── 3 · the staged scratch release ──────────────────────────────────────────

class _FakeStaged:
    def __init__(self, d): self.scratch_dir = d


def _orch():
    """The real class, constructed without touching a box."""
    from titan_hcl.logic.backup import RebirthBackup
    return RebirthBackup


def test_release_helper_removes_the_dir_and_is_idempotent():
    d = tempfile.mkdtemp(prefix="titan_backup_stage_TEST_")
    (Path(d) / "payload.bin").write_bytes(b"x" * 4096)
    st = _FakeStaged(d)
    _orch()._release_staged_scratch(st, "unit test")
    assert not os.path.isdir(d), "the scratch dir survived the release"
    _orch()._release_staged_scratch(st, "unit test again")   # must not raise


def test_release_helper_never_raises_on_a_bad_input():
    """It runs on failure paths. An exception here would convert a leak into a crash."""
    _orch()._release_staged_scratch(None, "none")
    _orch()._release_staged_scratch(_FakeStaged(None), "no dir")
    _orch()._release_staged_scratch(_FakeStaged("/nonexistent/path/xyz"), "missing")


def test_every_early_return_in_the_ship_path_releases_the_scratch():
    """🚨 The heart of it. `_take_fresh_staged_event` is CONSUME-ONCE, so any `return False` that
    does not release has permanently orphaned ~900 MB. The halted branch is the one that ran for 68
    days."""
    src = (ROOT / "titan_hcl/logic/backup.py").read_text(encoding="utf-8")
    start = src.index("async def _ship_staged_event_v2")
    end = src.index("async def _auto_fund_irys_before_upload")
    body = src[start:end]
    # every `return False` before the try/finally must be preceded by a release
    pre_try = body[:body.index("        try:\n            result = await worker.ship_event")]
    n_returns = pre_try.count("return False")
    n_releases = pre_try.count("_release_staged_scratch")
    assert n_returns > 0, "fixture wrong — no early returns found to check"
    assert n_releases >= n_returns, (
        f"{n_returns} early `return False` path(s) but only {n_releases} release call(s) in the "
        f"ship path. Each unreleased one orphans the staged scratch dir permanently.")


def test_a_dropped_stale_stage_releases_its_scratch():
    """The second leak: `_take_fresh_staged_event` drops a prior-day stage. Dropping the REFERENCE
    without releasing the DIRECTORY leaked a ~900 MB stage every day."""
    src = (ROOT / "titan_hcl/logic/backup.py").read_text(encoding="utf-8")
    start = src.index("def _take_fresh_staged_event")
    body = src[start:start + 1400]
    assert "_release_staged_scratch" in body, (
        "the stale-stage branch drops the reference without releasing the directory")
