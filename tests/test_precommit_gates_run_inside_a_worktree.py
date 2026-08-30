"""The pre-commit gate chain must RUN in a session worktree — and must never silently skip.

🚨 **Measured 2026-08-29.** `scripts/precommit_all_checks.sh` runs 13 checks, and every one resolves
the interpreter as `$REPO_ROOT/test_env/bin/python`, where `REPO_ROOT` is
`git rev-parse --show-toplevel`. In a session worktree that is the WORKTREE path — and `test_env/`
lives only in the main checkout. So each check printed

    [precommit] test_env/bin/python not found — skipping async-blocks check

and returned 0.

**The project MANDATES working in a worktree** (global CLAUDE.md: "one session, one worktree"). So
the entire gate chain was inert in precisely the sanctioned workflow, and had been for as long as
worktrees have been used. That session's own transcript is the proof: every commit made from the
worktree printed "skipping"; the single commit made from the shared repo printed
`✓ async-blocks: CRITICAL=0 (Scanned 705 files)`.

*A gate that is always bypassed is worse than none, because it looks like protection* — and this one
announced its own bypass on every commit, in a line nobody read as an alarm.

**Two things must be true**, and the second matters more than the first: the interpreter must be
FOUND (it exists, one directory away), and a check that genuinely cannot run must FAIL rather than
return 0. A skip is a decision to ship unverified, and only a human should make it.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESOLVER = ROOT / "scripts" / "precommit_resolve_python.sh"
ASYNC_CHECK = ROOT / "scripts" / "precommit_async_check.sh"


def test_the_resolver_exists():
    assert RESOLVER.exists(), f"{RESOLVER} missing — nothing fixes the worktree bypass."


def test_it_finds_the_interpreter_from_INSIDE_a_worktree():
    """The live case. This test file runs from a worktree that has no `test_env/`; the resolver must
    still return a working interpreter from the main checkout."""
    r = subprocess.run(["bash", str(RESOLVER)], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"resolver failed inside a worktree: {r.stderr!r}"
    py = r.stdout.strip()
    assert py and os.access(py, os.X_OK), f"resolver returned a non-executable path: {py!r}"
    v = subprocess.run([py, "-c", "import sys; print(sys.version_info[0])"],
                       capture_output=True, text=True, timeout=60)
    assert v.stdout.strip() == "3", f"resolved interpreter is not usable: {v.stderr!r}"


def test_the_resolved_interpreter_can_import_the_project():
    """Finding *an* interpreter is not enough — the checks import titan_hcl. A bare /usr/bin/python3
    would satisfy a naive resolver and then fail every check for a different reason."""
    py = subprocess.run(["bash", str(RESOLVER)], cwd=str(ROOT),
                        capture_output=True, text=True, timeout=60).stdout.strip()
    r = subprocess.run([py, "-c", "import httpx, pytest; print('ok')"],
                       capture_output=True, text=True, timeout=120)
    assert "ok" in r.stdout, (
        f"the resolved interpreter lacks the project's dependencies: {r.stderr[:300]!r}")


def _staged_index_env(extra=None):
    """Stage a titan_hcl/*.py into a THROWAWAY index.

    `precommit_async_check.sh` correctly returns 0 when no titan_hcl Python is staged — an earlier
    version of these tests ran it with an empty index, got that legitimate early exit, and read it as
    the bug. GIT_INDEX_FILE lets us satisfy the precondition without touching the real index.
    """
    import tempfile
    idx = tempfile.NamedTemporaryFile(suffix=".index", delete=False).name
    os.unlink(idx)
    env = {**os.environ, "GIT_INDEX_FILE": idx}
    target = "titan_hcl/logic/output_verifier.py"
    subprocess.run(["git", "read-tree", "HEAD"], cwd=str(ROOT), env=env,
                   capture_output=True, timeout=120)
    # A staged MODIFICATION is required — `git add` on an unchanged file leaves `diff --cached`
    # empty, and the check then takes its (correct) "nothing to scan" early exit. Hash a modified
    # blob straight into the throwaway index so the working tree is never touched.
    body = (ROOT / target).read_bytes() + b"\n# precommit-gate test marker\n"
    h = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=str(ROOT),
                       input=body, capture_output=True, timeout=120).stdout.decode().strip()
    subprocess.run(["git", "update-index", "--add", "--cacheinfo", f"100644,{h},{target}"],
                   cwd=str(ROOT), env=env, capture_output=True, timeout=120)
    if extra:
        env.update(extra)
    return env


def test_a_check_that_CANNOT_run_fails_instead_of_returning_zero():
    """🚨 The half that matters. With the interpreter forced to a nonexistent path, and a titan_hcl
    file genuinely staged, the check must EXIT NON-ZERO. Returning 0 is a silent decision to ship
    unverified code — the behaviour that let a syntax error reach origin and take mainnet down."""
    env = _staged_index_env({"TITAN_PRECOMMIT_PYTHON": "/nonexistent/python"})
    r = subprocess.run(["bash", str(ASYNC_CHECK)], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=180, env=env)
    assert r.returncode != 0, (
        "the check returned 0 when it could not run. That is the silent skip this closes — and it "
        "announced itself on every commit without anyone reading it as an alarm.")
    out = (r.stdout + r.stderr).lower()
    assert "refus" in out or "cannot resolve" in out, (
        f"it does not say it is refusing: {out[:200]!r}")


def test_the_async_check_actually_runs_here_and_reports_a_scan():
    """End-to-end: from this worktree, which has no local test_env, the check must do real work."""
    env = _staged_index_env()
    r = subprocess.run(["bash", str(ASYNC_CHECK)], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=300, env=env)
    out = r.stdout + r.stderr
    assert "not found — skipping" not in out, f"still skipping inside a worktree: {out!r}"
    assert "CRITICAL=" in out or "Scanned" in out, (
        f"the check produced no evidence of having scanned anything: {out[:300]!r}")
