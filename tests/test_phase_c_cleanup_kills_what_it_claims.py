"""Falsifier: the emergency cleanup must actually match live Titan processes."""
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
    """WIRING TEST — drives the real function against the real box."""
    if not _sh("titan_hcl_running").returncode == 0:
        pytest.skip("T1 not running locally — nothing to enumerate")

    pid = _sh("pgrep -x titan_hcl | head -1").stdout.strip()
    t1_root = os.readlink(f"/proc/{pid}/cwd")
    r = _sh(f"titan_pids_under_root {t1_root}")
    assert r.returncode == 0, r.stderr
    pids = [p for p in r.stdout.split() if p.isdigit()]
    assert pid in pids, (
        "titan_pids_under_root found NOTHING while T1 is running")

    comms = {pathlib.Path(f"/proc/{p}/comm").read_text().strip()
             for p in pids if pathlib.Path(f"/proc/{p}/comm").exists()}
    assert any(c.startswith(("titan_hcl", "titan:", "titan-")) for c in comms), comms


def test_lister_never_returns_its_own_shell():
    """The `pgrep -f` self-match trap, in a KILL context."""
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
    """Scoping is not optional."""
    r = _sh("titan_pids_under_root /nonexistent/project/root")
    assert not [p for p in r.stdout.split() if p.isdigit()], (
        "the lister returned pids for a root nothing runs under")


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
    """THE END-TO-END PROOF — everything above tests the LISTER."""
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
    """Counterweight: the same decoy must SURVIVE a cleanup scoped elsewhere."""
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
            "a cleanup scoped to a DIFFERENT root killed this process")
    finally:
        proc.kill()
        proc.wait(timeout=5)
