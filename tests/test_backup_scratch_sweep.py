"""Backup scratch dirs must be reclaimed even when nothing got to run a `finally`.

Every clean exit path already releases its scratch (BUG-BACKUP-RSS-FLAP-AND-TMP-STAGING-LEAK,
closed 2026-08-21/26). **A SIGKILL runs no cleanup at all** — a guardian kill, an OOM or a
`kill -9` leaves ~560 MB–900 MB behind with nothing in the product that will look at it again.
Until this, the only sweeper was `scripts/titan_hygiene.sh`, an external cron: compensation
rather than ownership, and a janitor outside the component fails precisely when that component
does.
"""
import ast
import os
import pathlib
import time

import pytest

from titan_hcl.logic.backup_scratch import (
    DEFAULT_ORPHAN_AGE_S, SCRATCH_KINDS, new_scratch_dir, scratch_prefix, sweep_orphans,
)

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _plant(root, kind, titan_id, age_s):
    d = os.path.join(root, scratch_prefix(kind, titan_id) + "abcd")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "payload.bin"), "wb") as f:
        f.write(b"x" * 4096)
    old = time.time() - age_s
    os.utime(d, (old, old))
    return d


def test_an_orphaned_scratch_is_reclaimed(tmp_path):
    """THE CLAIM: what a kill left behind is taken back."""
    d = _plant(tmp_path, "titan_backup_stage", "T1", DEFAULT_ORPHAN_AGE_S + 600)
    reclaimed = sweep_orphans("T1", root=str(tmp_path))
    assert not os.path.exists(d), "an orphaned scratch dir survived the sweep"
    assert reclaimed >= 4096


def test_a_LIVE_build_is_never_touched(tmp_path):
    """The input that must make the sweep do nothing — without this it is a data-loss bug.

    A scratch dir younger than the orphan age may be a backup mid-flight. Deleting it would
    corrupt a running build, which is far worse than the leak.
    """
    fresh = _plant(tmp_path, "titan_backup_stage", "T1", 60)
    sweep_orphans("T1", root=str(tmp_path))
    assert os.path.exists(fresh), "the sweep deleted a scratch dir young enough to be LIVE"


def test_a_peer_titans_scratch_is_never_touched(tmp_path):
    """T2 and T3 share one box. An unscoped sweep would delete a peer's live build."""
    mine = _plant(tmp_path, "titan_backup_stage", "T2", DEFAULT_ORPHAN_AGE_S + 600)
    theirs = _plant(tmp_path, "titan_backup_stage", "T3", DEFAULT_ORPHAN_AGE_S + 600)
    sweep_orphans("T2", root=str(tmp_path))
    assert not os.path.exists(mine)
    assert os.path.exists(theirs), "swept a peer Titan's scratch — T2/T3 share a box"


def test_every_scratch_kind_is_swept(tmp_path):
    """Creation and sweeping read ONE tuple, so a creatable kind is always a swept kind."""
    planted = [_plant(tmp_path, k, "T1", DEFAULT_ORPHAN_AGE_S + 600) for k in SCRATCH_KINDS]
    sweep_orphans("T1", root=str(tmp_path))
    survivors = [p for p in planted if os.path.exists(p)]
    assert not survivors, f"these kinds can be created but are never swept: {survivors}"


def test_an_unknown_kind_cannot_be_created(tmp_path):
    """A kind that can be created but not swept IS the disk leak. Fail at the constructor."""
    with pytest.raises(ValueError):
        new_scratch_dir("titan_backup_something_new", "T1")


def test_no_scratch_is_created_outside_the_one_constructor():
    """🔑 THE CLASS GUARD — what stops this defect being reintroduced.

    `BUG-ORPHANED-TMP-DUCKDB-FILLS-THE-DISK-20260822` was 8 GB leaking past a janitor that ran
    daily and reclaimed 0 MB, because it held an allowlist of names and the leak had a name it
    did not know. *An allowlist-shaped janitor only ever catches yesterday's leak.* So a new
    `mkdtemp` call site with a Titan scratch prefix — which the sweeper would not know about —
    must fail here rather than leak silently in production.
    """
    offenders = []
    for path in (_ROOT / "titan_hcl").rglob("*.py"):
        if path.name == "backup_scratch.py":
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call)
                    and getattr(node.func, "attr", None) == "mkdtemp"):
                continue
            for kw in node.keywords:
                if kw.arg != "prefix":
                    continue
                src = ast.unparse(kw.value)
                if any(k in src for k in SCRATCH_KINDS):
                    offenders.append(f"{path.relative_to(_ROOT)}:{node.lineno} -> {src}")
    assert not offenders, (
        "these create a backup scratch dir without going through new_scratch_dir(), so the "
        f"boot sweep will never reclaim them:\n  " + "\n  ".join(offenders))


def test_the_backup_module_sweeps_at_boot():
    """Wiring (RULE 2): the PRODUCT must call the sweep, not just define it."""
    src = (_ROOT / "titan_hcl" / "logic" / "backup.py").read_text()
    tree = ast.parse(src)
    init = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    if "sweep_orphans" in ast.unparse(item):
                        init = item
    assert init is not None, (
        "no backup class calls sweep_orphans() in __init__ — orphaned scratch dirs are again "
        "owned by nothing inside the product")
