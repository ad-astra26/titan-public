"""A conflict marker must never reach a commit — and the gate must not need an interpreter.

🚨 **This took mainnet T1 down on 2026-08-29.** Commit `2579ea79a` was meant to touch one file;
`git add -u` staged two others carrying live `<<<<<<< Updated upstream` markers
(`memory_worker.py`, `agno_tools.py`). Both were committed AND pushed. Nothing noticed, because
nothing loads those files until a restart. Four hours later, on the next restart:

    [guardian_hcl] fatal boot error: expected an indented block after 'elif'
                   statement on line 1218 (memory_worker.py, line 1221)

guardian could not boot -> kernel exited -> `titan-t1.service` FAILED. Mainnet was down ~10 minutes,
for a defect that `grep` finds in milliseconds.

**Why no existing gate caught it.** `pre-push` runs gitleaks — it looks for CREDENTIALS. The
composite `pre-commit` has 13 checks, and **every one of them resolves
`$REPO_ROOT/test_env/bin/python`**, which does not exist in a session worktree. So they all printed
"not found — skipping" and exited 0. The proof is in that session's own transcript: every commit
made from the worktree skipped, and the single commit made from the shared repo ran the check for
real. The global CLAUDE.md *mandates* working in a worktree, so the gate chain was dead in precisely
the sanctioned workflow — *a gate that is always bypassed is worse than none, because it looks like
protection.*

**So this check is deliberately PURE BASH.** The most important gate must not be the one most easily
disabled: it needs no venv, no imports, and no network, and it therefore cannot silently skip. It
also greps the STAGED CONTENT rather than the working tree — a marker resolved on disk but still
staged is exactly the state that ships.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts" / "precommit_conflict_markers.sh"

# ⚠️ Deliberately NOT skipif(not GATE.exists()). A skip proves nothing, and for a gate that does
# not exist yet "11 skipped" reads green in CI while production is unprotected — the same
# looks-like-protection failure this whole gate is about.
def test_the_gate_script_exists():
    assert GATE.exists(), f"{GATE} is missing — the gate cannot protect anything."


def _run(*paths: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(GATE), *paths],
                          capture_output=True, text=True, timeout=120)


def _write(tmp_path, name: str, body: str) -> str:
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    return str(p)


_CONFLICTED = (
    "def f():\n"
    "    x = 1\n"
    "<<<<<<< Updated upstream\n"
    "    return x + 1\n"
    "=======\n"
    "    return x\n"
    ">>>>>>> Stashed changes\n"
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. It must catch the thing that broke production.
# ─────────────────────────────────────────────────────────────────────────────

def test_it_blocks_a_file_with_conflict_markers(tmp_path):
    r = _run(_write(tmp_path, "broken.py", _CONFLICTED))
    assert r.returncode != 0, (
        "the gate passed a file containing conflict markers — this is the exact content that took "
        "mainnet T1 down.")


def test_it_names_the_file_and_the_line(tmp_path):
    """A gate that says only "failed" makes the next person re-do the search. The whole cost of the
    outage was not knowing WHICH file."""
    f = _write(tmp_path, "broken.py", _CONFLICTED)
    r = _run(f)
    out = r.stdout + r.stderr
    assert "broken.py" in out, f"the offending file was not named: {out!r}"
    assert "3" in out, f"the line number was not reported: {out!r}"


@pytest.mark.parametrize("marker", ["<<<<<<< ", "=======", ">>>>>>> "])
def test_each_of_the_three_marker_forms_is_caught(tmp_path, marker):
    """`=======` alone is the one a partial hand-resolution leaves behind — the half-fixed state,
    which is more likely than the untouched one."""
    body = f"a = 1\n{marker}\nb = 2\n"
    assert _run(_write(tmp_path, "x.py", body)).returncode != 0, f"{marker!r} not caught"


# ─────────────────────────────────────────────────────────────────────────────
# 2. It must not cry wolf. A noisy gate gets bypassed, and then it is not a gate.
# ─────────────────────────────────────────────────────────────────────────────

def test_clean_files_pass(tmp_path):
    assert _run(_write(tmp_path, "ok.py", "def f():\n    return 1\n")).returncode == 0


def test_a_line_of_equals_used_as_a_RULE_is_not_a_conflict(tmp_path):
    """🚨 The false positive that would kill this gate's credibility. This very repo's Python is full
    of `# ═══` and `# ----` banners, and `=======` inside a longer rule is not a conflict marker.
    A conflict marker is EXACTLY seven characters at the start of a line."""
    body = "# =========================================================\n# section\n"
    r = _run(_write(tmp_path, "banner.py", body))
    assert r.returncode == 0, (
        f"a decorative banner was flagged as a conflict marker. Every false positive here is a "
        f"reason to start using --no-verify, and then the gate protects nothing. Output: "
        f"{r.stdout + r.stderr!r}")


def test_a_marker_inside_a_string_or_doc_is_still_flagged(tmp_path):
    """Deliberately NOT clever. Distinguishing a real marker from one quoted in documentation needs
    parsing, and a gate that guesses wrong in the permissive direction is the one that fails. False
    positives here are cheap to override; a false negative cost a production outage."""
    body = 'DOC = """\n<<<<<<< Updated upstream\n"""\n'
    assert _run(_write(tmp_path, "doc.py", body)).returncode != 0


# ─────────────────────────────────────────────────────────────────────────────
# 3. 🚨 It must not be disable-able by a missing interpreter.
# ─────────────────────────────────────────────────────────────────────────────

def test_the_gate_needs_no_python_at_all():
    """The 13 existing pre-commit checks all resolve `$REPO_ROOT/test_env/bin/python`, which does
    not exist in a session worktree — so every one of them exits 0 there, in the workflow the
    project mandates. The most important gate must not share that dependency."""
    import re
    body = GATE.read_text(encoding="utf-8")
    # Assert the PROPERTY (does it invoke an interpreter?) rather than a word. A first pass asserted
    # `"python" not in body` and failed on the prose "this repo's Python is full of banners" — a
    # test that greps for a word tests the word, not the dependency.
    code = "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("#"))
    invocations = re.findall(r"\b(?:python[0-9.]*|test_env/bin/\S+|pytest|pip)\b", code)
    assert not invocations, (
        f"the gate invokes an interpreter {invocations} — the exact dependency that silently "
        f"disabled every other pre-commit check inside a worktree.")


def test_it_is_wired_into_the_composite_precommit_hook():
    """RULE 2. A gate nothing calls is decoration."""
    composite = (ROOT / "scripts" / "precommit_all_checks.sh").read_text(encoding="utf-8")
    assert "precommit_conflict_markers.sh" in composite, (
        "the composite pre-commit hook never invokes the conflict gate.")


def test_the_gate_runs_FIRST_before_anything_that_can_skip():
    """It costs milliseconds and needs nothing. Ordering it after a check that can hang or skip
    would let the cheapest, highest-value gate inherit another check's failure modes."""
    composite = (ROOT / "scripts" / "precommit_all_checks.sh").read_text(encoding="utf-8")
    # Compare INVOCATIONS, not mentions: the header comment names every check, so `.index()` on the
    # bare filename finds documentation rather than execution order. (A first pass did exactly that
    # and failed on a comment at line 5.)
    def _invoked_at(name: str) -> int:
        for i, ln in enumerate(composite.splitlines()):
            st = ln.lstrip()
            if st.startswith("#"):
                continue
            if name in ln and "bash " in ln:
                return i
        raise AssertionError(f"{name} is never invoked in the composite hook")

    conflict_at = _invoked_at("precommit_conflict_markers.sh")
    async_at = _invoked_at("precommit_async_check.sh")
    assert conflict_at < async_at, (
        "the conflict gate runs after the async check. It must come first: it is the cheapest gate, "
        "it has no dependencies, and it is the one that caught a production outage.")


# ─────────────────────────────────────────────────────────────────────────────
# 4. 🚨 RULE 2 — exercise HOOK MODE, the path the product actually runs.
# ─────────────────────────────────────────────────────────────────────────────

def test_hook_mode_on_real_STAGED_content_actually_blocks(tmp_path):
    """🚨 The tests above pass explicit FILE PATHS. Hook mode reads staged blobs through a PIPELINE,
    and bash runs pipeline components in SUBSHELLS — so a `FAILED=1` set inside the scanner is lost
    in the parent and the script exits 0.

    That is not hypothetical: the first version of this gate PRINTED all three violations with
    file:line and then let the commit through, and the 12 tests above were all green while it did.
    They exercised the argument interface; the product runs the pipeline. *A green suite over an
    unexercised path is not evidence* — and the unexercised path here was the only one that matters.
    """
    repo = tmp_path / "r"
    repo.mkdir()
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(tmp_path)}
    import os
    env = {**os.environ, **env}

    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, env=env)

    git("init", "-q")
    (repo / "ok.py").write_text("x = 1\n")
    git("add", "ok.py")
    (repo / "bad.py").write_text(_CONFLICTED)
    git("add", "bad.py")

    r = subprocess.run(["bash", str(GATE)], cwd=repo, capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    assert r.returncode != 0, (
        f"hook mode returned 0 with a conflicted file STAGED — the commit would proceed. "
        f"Output was:\n{out}")
    assert "bad.py" in out, f"the staged offender was not named: {out!r}"


def test_hook_mode_passes_when_staged_content_is_clean(tmp_path):
    """The other direction — hook mode must not block every commit."""
    import os
    repo = tmp_path / "r2"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(tmp_path)}
    subprocess.run(["git", "init", "-q"], cwd=repo, env=env)
    (repo / "ok.py").write_text("def f():\n    return 1\n")
    subprocess.run(["git", "add", "ok.py"], cwd=repo, env=env)
    r = subprocess.run(["bash", str(GATE)], cwd=repo, capture_output=True, text=True, env=env)
    assert r.returncode == 0, f"clean staged content was blocked: {r.stdout + r.stderr!r}"


def test_it_catches_a_marker_STAGED_but_already_FIXED_on_disk(tmp_path):
    """The subtle one the staged-blob read exists for. Resolving the file after `git add` leaves the
    BAD version staged and the good version on disk — so a working-tree scan sees nothing while the
    commit still ships the conflict."""
    import os
    repo = tmp_path / "r3"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(tmp_path)}
    subprocess.run(["git", "init", "-q"], cwd=repo, env=env)
    f = repo / "x.py"
    f.write_text(_CONFLICTED)
    subprocess.run(["git", "add", "x.py"], cwd=repo, env=env)
    f.write_text("def f():\n    return 1\n")          # fixed on disk, NOT re-staged
    r = subprocess.run(["bash", str(GATE)], cwd=repo, capture_output=True, text=True, env=env)
    assert r.returncode != 0, (
        "the gate read the working tree instead of the staged blob — the conflicted version would "
        "still be committed.")
