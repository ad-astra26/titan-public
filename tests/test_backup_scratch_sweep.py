"""Backup scratch dirs must be reclaimed even when nothing got to run a `finally`."""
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
    """The input that must make the sweep do nothing — without this it is a data-loss bug."""
    fresh = _plant(tmp_path, "titan_backup_stage", "T1", 60)
    sweep_orphans("T1", root=str(tmp_path))
    assert os.path.exists(fresh), "the sweep deleted a scratch dir young enough to be LIVE"


def test_a_peer_titans_scratch_is_never_touched(tmp_path):
    """An unscoped sweep would delete a peer's live build."""
    mine = _plant(tmp_path, "titan_backup_stage", "T2", DEFAULT_ORPHAN_AGE_S + 600)
    theirs = _plant(tmp_path, "titan_backup_stage", "T3", DEFAULT_ORPHAN_AGE_S + 600)
    sweep_orphans("T2", root=str(tmp_path))
    assert not os.path.exists(mine)
    assert os.path.exists(theirs), "swept a peer Titan's scratch"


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
    """🔑 THE CLASS GUARD — what stops this defect being reintroduced."""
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
