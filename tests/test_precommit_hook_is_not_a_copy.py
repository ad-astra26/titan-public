"""The pre-commit hook that RUNS must be the one that was REVIEWED."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts" / "precommit_all_checks.sh"


def _hooks_dir() -> Path | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--git-path", "hooks"],
                             cwd=ROOT, capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            return None
        p = Path(out.stdout.strip())
        return p if p.is_absolute() else (ROOT / p)
    except Exception:
        return None


def test_an_installed_precommit_hook_is_the_versioned_script_not_a_copy():
    hooks = _hooks_dir()
    if hooks is None or not hooks.is_dir():
        pytest.skip("no git hooks directory resolvable")
    hook = hooks / "pre-commit"
    if not hook.exists():
        pytest.skip("no pre-commit hook installed in this worktree — nothing to drift")

    assert SOURCE.is_file(), f"{SOURCE} is missing — the symlink would dangle"

    resolved = hook.resolve()
    assert hook.is_symlink(), (
        f"the installed pre-commit hook is a REGULAR FILE ({hook}) — a COPY.\n\n"
        f"That is how two drift gates went unrun for ~3 months while the repo believed they were "
        f"enforced, and how an escape hatch came to exist only outside git. Reinstall it as the "
        f"symlink the script's own header prescribes:\n"
        f"    ln -sfn ../../scripts/precommit_all_checks.sh .git/hooks/pre-commit")
    assert resolved.parts[-2:] == ("scripts", "precommit_all_checks.sh"), (
        f"the pre-commit hook is a symlink, but not to the versioned script: it resolves to "
        f"{resolved}, expected a path ending scripts/precommit_all_checks.sh")
    assert resolved.is_file(), f"the pre-commit symlink DANGLES: {hook} -> {resolved}"


def test_the_versioned_script_still_carries_the_pieces_that_were_only_in_the_copy():
    """The hatch and the clippy confinement were added to the COPY at different times. Both are now in the versioned
    script; this pins them there, so the next person who reinstalls does not silently lose either one — which is
    exactly what a copy-based install risked.
    """
    src = SOURCE.read_text(encoding="utf-8")
    assert "TITAN_SKIP_CLIPPY" in src, (
        "the escape hatch is missing from the versioned script — reinstalling would remove the only "
        "way to skip the expensive lint WITHOUT also disabling the secret scan")
    assert "CARGO_BUILD_JOBS" in src, (
        "the clippy memory cap is missing from the versioned script — reinstalling would restore an unconfined cargo "
        "clippy next to mainnet T1 (15/15 GiB swap, load 25)")
