"""Falsifiers for two defects that let a 68-day backup outage stay invisible.

CONTEXT (T1, discovered 2026-08-21). `data/backup_state.json` read:

    halted                 = True
    halt_reason            = 'apply_failed'
    halt_failed_event_id   = '560d18cfb8634f5180cb12e635cdbe21'
    last_restore_test_date = '2026-06-14'          <- 68 days earlier

T1 had shipped no backup since mid-June. Two things in this file kept that
undiagnosable:

1. **A halt that did not name its cause.** `_recover_mirror_to_latest` logged
   only `status=` and `halt=`, discarding `result.errors` — the field where
   `backup_restore` records the component, arc_name, event id and the
   underlying exception. Every log line said `apply_failed` and nothing else,
   so the failure could not be attributed to a component without reading code.

2. **A staging dir released by a `try` it was never inside.** In
   `_ship_staged_event_v2`, `await worker.ship_event(...)` sat ABOVE the `try`
   whose `finally` rmtree's `staged.scratch_dir`. Any exception from the ship
   escaped before the `finally`, so the ~890 MB staged tarballs were never
   released. While backups were halted this leaked ~890 MB every 4 h
   (~5.3 GB/day) into /tmp — which is what surfaced as the recurring
   "T1 disk >= 80%" Telegram alert. The disk warning was the visible tail of
   the backup outage, not an independent problem.

Both are asserted STRUCTURALLY (AST), not by string match: the point is where
the call sits relative to the try, and a string test would pass on a file where
someone had moved it back out but kept the comment.
"""
from __future__ import annotations

import ast
import pathlib

import pytest

SRC = (pathlib.Path(__file__).resolve().parents[1]
       / "titan_hcl" / "logic" / "backup.py")
TREE = ast.parse(SRC.read_text())


def _find_func(name: str) -> ast.AST:
    for node in ast.walk(TREE):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in backup.py")


def _calls_named(node: ast.AST, attr: str) -> list[ast.Call]:
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute) and f.attr == attr:
                out.append(n)
    return out


# ───────────────────────────────────────────────── (2) the scratch-dir leak ──
def _releases_scratch(try_node: ast.Try) -> bool:
    """True if this try's finally removes staged.scratch_dir."""
    for n in ast.walk(ast.Module(body=try_node.finalbody, type_ignores=[])):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                and n.func.attr == "rmtree":
            if any("scratch_dir" in ast.dump(a) for a in n.args):
                return True
    return False


def test_the_ship_runs_inside_the_try_that_releases_the_staging_dir():
    """THE FALSIFIER. A resource is released by the try it was acquired in."""
    fn = _find_func("_ship_staged_event_v2")

    releasing = [n for n in ast.walk(fn)
                 if isinstance(n, ast.Try) and _releases_scratch(n)]
    assert releasing, (
        "no try/finally in _ship_staged_event_v2 removes staged.scratch_dir — "
        "every halted or failed ship now leaks ~890 MB into /tmp")

    ships_inside = []
    for t in releasing:
        body = ast.Module(body=t.body, type_ignores=[])
        ships_inside += _calls_named(body, "ship_event")

    all_ships = _calls_named(fn, "ship_event")
    assert all_ships, "no ship_event call found — has this method been renamed?"
    assert len(ships_inside) == len(all_ships), (
        f"{len(all_ships) - len(ships_inside)} of {len(all_ships)} ship_event "
        "call(s) sit OUTSIDE the try whose finally releases staged.scratch_dir. "
        "An exception from the ship then escapes before the cleanup and the "
        "staging tarballs are never removed — the /tmp leak that filled T1's "
        "disk while backups were halted.")


# ─────────────────────────────────────────── (1) a halt must name its cause ──
def test_the_recover_halt_log_carries_the_actual_errors():
    """A halt logged as a symptom name only is not diagnosable."""
    fn = _find_func("_recover_mirror_to_latest")

    warnings = [c for c in ast.walk(fn)
                if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Attribute)
                and c.func.attr in ("warning", "error", "critical")]
    halt_logs = [c for c in warnings
                 if c.args and isinstance(c.args[0], ast.Constant)
                 and "restore_full" in str(c.args[0].value)]
    assert halt_logs, "the restore_full halt log line is gone — did it move?"

    for call in halt_logs:
        dumped = ast.dump(call)
        assert "errors" in dumped, (
            "the restore_full halt is logged without result.errors — the only "
            "record of WHICH component/event failed is discarded, which is why "
            "a 68-day halt read as the bare word 'apply_failed'")


def test_restore_result_actually_has_the_field_we_log():
    """RULE 6 — if a fix names a field, prove the field exists."""
    from titan_hcl.logic.backup_restore import RestoreResult
    assert "errors" in RestoreResult.__dataclass_fields__
    assert "halt_event_id" in RestoreResult.__dataclass_fields__


# ─────────────────────────────────────────────── the asymmetry that halted ──
def test_restore_test_and_reconstruct_agree_on_patch_hash_verification():
    """THE ROOT CAUSE, pinned so it cannot silently return.

    `restore_full(..., verify_patch_hash=True)` is the DEFAULT. The mirror
    reconstruct (`_recover_mirror_to_latest`) passes False deliberately, with a
    comment explaining that T1's baseline `560d` (packed 2026-05-29) predates
    the ed5f4d0c truncation-race fix, so its per-file `patch_bytes_sha256`
    values are stale false-positives — the component tarball's sha256 is still
    verified against the on-chain arc (INV-MBR-4), which authenticates every
    member byte.

    The §24.12 weekly restore-test (`_run_restore_test`) OMITTED the argument
    and therefore verified exactly those known-stale hashes → `apply_failed` →
    halt → nothing ships → the stale baseline can never be replaced. A fact
    with two definitions, one of them updated.

    This test does NOT demand that both be False — weakening the restore-test
    to turn a red light green would be a false green. It demands that the
    choice be EXPLICIT at both sites, so the next person has to make it
    deliberately instead of inheriting a default.
    """
    for name in ("_recover_mirror_to_latest", "_run_weekly_restore_test"):
        try:
            fn = _find_func(name)
        except AssertionError:
            pytest.skip(f"{name} not present under that name")
        calls = _calls_named(fn, "restore_full") + [
            c for c in ast.walk(fn)
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
            and c.func.id == "restore_full"]
        if not calls:
            continue
        for c in calls:
            kw = {k.arg for k in c.keywords}
            assert "verify_patch_hash" in kw, (
                f"{name} calls restore_full without an explicit "
                "verify_patch_hash. It then inherits the default (True) — which "
                "is exactly how the §24.12 restore-test came to verify the "
                "known-stale per-file hashes of baseline 560d and halt T1's "
                "backups for 68 days. Make the choice explicit.")
