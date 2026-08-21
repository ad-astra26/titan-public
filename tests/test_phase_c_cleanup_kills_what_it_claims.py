"""Falsifier: the emergency cleanup must actually match live Titan processes.

THE DEFECT (found 2026-08-21). The three `*_phase_c_cleanup.sh` scripts —
wired as `ExecStartPre` **and** `ExecStopPost` on every Titan service, i.e. run
on every single start and stop — kill Python orphans with:

    pkill -9 -f "/projects/titan/.*python.*titan_hcl"
    pkill -9 -f "/projects/titan/test_env/bin/python"

Both match the process's **argv**. Since D-SPEC-143 every Titan process calls
`setproctitle()` as its first I/O, which REPLACES argv: the live command lines
are now `titan_hcl`, `titan_hcl_api`, `titan:<module>`. Verified live — the
patterns return zero matches while the processes are plainly running. The
scripts complete successfully having killed nothing, and `exit 0`.

That is worse than failing: it is the emergency path, so it READS as success
and an operator moves on believing the box is clean.

WHY NOT JUST MATCH ON `comm`. T2 and T3 **share a host**. A bare
`pkill -x titan_hcl` there would kill the other Titan — the scripts' own header
depends on per-instance scoping. The discriminator that both survives
`setproctitle` and preserves scoping is the one the script's own log line
already claimed to use: **cwd**.

    log "killing T1 Python orphans (cwd=/projects/titan/)"

cwd was always the intent; argv was a proxy for it that stopped being true.
"""
from __future__ import annotations

import os
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIB = ROOT / "scripts" / "lib" / "titan_identity.sh"
CLEANUP_SCRIPTS = [
    "scripts/t1_phase_c_cleanup.sh",
    "scripts/t3_phase_c_cleanup.sh",
    "scripts/titan_phase_c_cleanup.sh",
]


def _sh(snippet: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", f"source {LIB}; {snippet}"],
                          capture_output=True, text=True, timeout=60)


# ──────────────────────────────────────────────────────── the lister itself ──
def test_lister_finds_the_live_titan_processes():
    """WIRING TEST — drives the real function against the real box.

    Skips when T1 is not running, so it is safe in CI; when T1 IS up this is
    the assertion that would have caught the original defect, because the old
    argv patterns match nothing while these processes exist.
    """
    if not _sh("titan_hcl_running").returncode == 0:
        pytest.skip("T1 not running locally — nothing to enumerate")

    r = _sh(f"titan_pids_under_root {ROOT}")
    assert r.returncode == 0, r.stderr
    pids = [p for p in r.stdout.split() if p.isdigit()]
    assert pids, (
        "titan_pids_under_root found NOTHING while T1 is running — this is the "
        "2026-08-21 defect: the cleanup 'succeeds' having killed nothing")

    comms = {pathlib.Path(f"/proc/{p}/comm").read_text().strip()
             for p in pids if pathlib.Path(f"/proc/{p}/comm").exists()}
    assert any(c.startswith(("titan_hcl", "titan:", "titan-")) for c in comms), comms


def test_lister_never_returns_its_own_shell():
    """The `pgrep -f` self-match trap, in a KILL context.

    The caller's own command line contains the project root, so an argv-based
    matcher finds itself — and this script's next act is `kill -9`.
    """
    r = _sh(f"echo MARKER-{ROOT}; titan_pids_under_root {ROOT}")
    pids = [p for p in r.stdout.split() if p.isdigit()]
    for p in pids:
        comm_path = pathlib.Path(f"/proc/{p}/comm")
        if not comm_path.exists():
            continue
        assert comm_path.read_text().strip() != "bash", (
            f"pid {p} is a bash process — the lister would have the cleanup "
            "script kill -9 its own shell")


def test_lister_is_scoped_to_the_root_it_is_given():
    """T2 and T3 share a host. Scoping is not optional."""
    r = _sh("titan_pids_under_root /nonexistent/project/root")
    assert not [p for p in r.stdout.split() if p.isdigit()], (
        "the lister returned pids for a root nothing runs under — on the shared "
        "T2/T3 box that is how one Titan's cleanup kills the other")


def test_root_is_required():
    """A missing arg must not silently mean 'every process on the box'."""
    r = _sh("titan_pids_under_root")
    assert r.returncode != 0 or not [p for p in r.stdout.split() if p.isdigit()], (
        "titan_pids_under_root with no root produced pids — an unscoped kill list")


# ────────────────────────────────────────────────────────── the wiring ──
@pytest.mark.parametrize("script", CLEANUP_SCRIPTS)
def test_cleanup_scripts_do_not_kill_by_pre_setproctitle_argv(script):
    """THE FALSIFIER for the scripts themselves."""
    path = ROOT / script
    if not path.is_file():
        pytest.skip(f"{script} not present")
    src = path.read_text()
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    for dead in ("python.*titan_hcl", "test_env/bin/python"):
        assert dead not in code, (
            f"{script} still kills by the pre-setproctitle argv ({dead!r}). "
            "Live processes present as `titan_hcl` / `titan:<module>`, so this "
            "pattern matches nothing and the script exits 0 having killed "
            "nothing — on the emergency path.")


@pytest.mark.parametrize("script", CLEANUP_SCRIPTS)
def test_cleanup_scripts_use_the_canonical_lister(script):
    path = ROOT / script
    if not path.is_file():
        pytest.skip(f"{script} not present")
    src = path.read_text()
    assert "lib/titan_identity.sh" in src, f"{script} does not source the identity lib"
    assert "titan_pids_under_root" in src, f"{script} does not use the canonical lister"


def test_retired_scripts_are_left_alone():
    """`scripts/retired/` is deliberately frozen — do not 'fix' dead code."""
    retired = ROOT / "scripts" / "retired" / "services_watchdog.sh"
    if retired.is_file():
        assert "titan_identity.sh" not in retired.read_text(), (
            "a retired script was modified — retired means frozen, and touching "
            "it invites someone to run it again")


# ────────────────────────────────────── the kill path, end to end, on a decoy ──
_DECOY = r'''
import ctypes, os, sys, time
os.chdir(sys.argv[1])
ctypes.CDLL("libc.so.6").prctl(15, b"titan_hcl", 0, 0, 0)   # PR_SET_NAME
open(os.path.join(sys.argv[1], "ready"), "w").close()
time.sleep(60)
'''


def test_the_cleanup_kill_path_actually_kills(tmp_path):
    """THE END-TO-END PROOF — everything above tests the LISTER.

    A lister that returns the right pids proves nothing about whether the
    cleanup's shell plumbing passes them to `kill`. This spawns a decoy that
    looks exactly like a Titan process to the new predicate — `comm=titan_hcl`,
    cwd under a throwaway root — runs the same two lines the cleanup scripts
    now run, and asserts the decoy DIES.

    Deliberately scoped to `tmp_path`: the real Titan is never a candidate, so
    this can run on a live box.
    """
    import signal
    import sys
    import time

    proc = subprocess.Popen([sys.executable, "-c", _DECOY, str(tmp_path)],
                            cwd=str(tmp_path))
    try:
        for _ in range(100):                       # wait for PR_SET_NAME
            if (tmp_path / "ready").exists():
                break
            time.sleep(0.1)
        assert (tmp_path / "ready").exists(), "decoy never started"
        assert pathlib.Path(f"/proc/{proc.pid}/comm").read_text().strip() == "titan_hcl"

        listed = _sh(f"titan_pids_under_root {tmp_path}").stdout.split()
        assert str(proc.pid) in listed, (
            f"the decoy (pid {proc.pid}, comm=titan_hcl, cwd={tmp_path}) was NOT "
            "enumerated — the cleanup would miss a real orphan of this shape")

        # The exact two lines the cleanup scripts now run.
        _sh(f'_orphans="$(titan_pids_under_root {tmp_path})"; '
            f'[ -n "${{_orphans}}" ] && kill -9 ${{_orphans}} 2>/dev/null || true')

        proc.wait(timeout=10)
        assert proc.returncode == -signal.SIGKILL, (
            f"decoy exited {proc.returncode}, expected SIGKILL — the cleanup "
            "enumerates correctly but does not actually kill")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_the_decoy_is_safe_from_a_different_root(tmp_path):
    """Counterweight: the same decoy must SURVIVE a cleanup scoped elsewhere.

    Without this, a kill test passes just as well for an unscoped matcher —
    which is precisely the T2/T3-shared-host hazard.
    """
    import sys
    import time

    other = tmp_path / "other"
    other.mkdir()
    proc = subprocess.Popen([sys.executable, "-c", _DECOY, str(tmp_path)],
                            cwd=str(tmp_path))
    try:
        for _ in range(100):
            if (tmp_path / "ready").exists():
                break
            time.sleep(0.1)
        _sh(f'_orphans="$(titan_pids_under_root {other})"; '
            f'[ -n "${{_orphans}}" ] && kill -9 ${{_orphans}} 2>/dev/null || true')
        time.sleep(0.5)
        assert proc.poll() is None, (
            "a cleanup scoped to a DIFFERENT root killed this process — on the "
            "shared T2/T3 box that is one Titan killing the other")
    finally:
        proc.kill()
        proc.wait(timeout=5)
