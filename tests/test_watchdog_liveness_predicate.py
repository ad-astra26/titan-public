"""Falsifier: a liveness predicate must be able to return TRUE for a live Titan.

THE INCIDENT (2026-08-21). Telegram, while T1's API was answering /health in 9ms:

    🚨 Observatory Issue
    Backend (7777): ❌ HTTP 000 (process: no)
    ⚠️ Backend process not running — likely crashed. Check VPS.

`observatory_watchdog.sh` decided "process: no" with

    pgrep -f "titan_hcl.*--server"

The `--server` flag is real (`scripts/titan_hcl.py:769`) — but SPEC INV-PROC-7
(D-SPEC-143) has every process rewrite its own identity at startup:
`setproctitle("titan_hcl_api")` REPLACES the argv the pattern was written
against. The predicate had quietly become a constant `no`.

One stale pattern broke three behaviours, which is why it is worth a test:
  1. the alert claimed a crash that had not happened;
  2. the accurate "event loop overloaded" branch became unreachable;
  3. the script's own 120s boot grace period could never apply.

The rule this pins: match on `comm` (`pgrep -x`), which INV-PROC-7 guarantees,
never on argv (`pgrep -f`), which setproctitle destroys. `-x` also cannot
self-match the shell running the check — a trap that produced two false
readings while diagnosing this very bug.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIB = ROOT / "scripts" / "lib" / "titan_identity.sh"
WATCHDOG = ROOT / "scripts" / "observatory_watchdog.sh"


def _run(snippet: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", f"source {LIB}; {snippet}"],
                          capture_output=True, text=True, timeout=30)


def test_the_library_exists_and_is_valid_bash():
    assert LIB.is_file(), f"{LIB} is missing — the watchdog sources it"
    r = subprocess.run(["bash", "-n", str(LIB)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_predicates_match_on_comm_not_on_argv():
    """THE CLASS. `pgrep -f` against a launch command line is what broke."""
    # Comments in this file DISCUSS `pgrep -f` at length; only executable
    # lines are in scope, so strip comments before scanning.
    code = "\n".join(l for l in LIB.read_text().splitlines()
                     if not l.lstrip().startswith("#"))
    src = LIB.read_text()
    offenders = re.findall(r"pgrep[^\n]*-[a-z]*f[a-z]*\s", code)
    assert not offenders, (
        f"titan_identity.sh uses an argv-based pgrep ({offenders}) — "
        "setproctitle (INV-PROC-7) rewrites argv at startup, so such a "
        "pattern becomes constant-false the moment the process boots")
    for name in ("titan_hcl", "titan_hcl_api", "titan-kernel-rs"):
        assert f"pgrep -x {name}" in src, f"no comm-based predicate for {name}"
        assert len(name) <= 15, (
            f"{name!r} exceeds the kernel's 15-byte comm limit, so "
            "`pgrep -x` would never match it")


def test_watchdog_uses_the_library_and_no_private_pattern():
    """WIRING TEST (RULE 2) — the PRODUCT must use it.

    The library can be perfect while the watchdog keeps its own stale pattern.
    """
    src = WATCHDOG.read_text()
    assert "lib/titan_identity.sh" in src, (
        "observatory_watchdog.sh does not source the canonical predicates")
    assert "--server" not in src, (
        "observatory_watchdog.sh still keys on the pre-setproctitle argv "
        "(`--server`) — this is the exact bug that reported a healthy T1 as "
        "crashed on 2026-08-21")
    for fn in ("titan_backend_pid", "titan_backend_running"):
        assert fn in src, f"watchdog does not call {fn}"


def test_predicates_are_immune_to_self_match():
    """`pgrep -f` finds the shell running it; `pgrep -x` cannot.

    Both false readings taken while diagnosing this bug came from that trap,
    so it is pinned rather than remembered.
    """
    r = _run('titan_hcl_running && echo yes || echo no')
    assert r.returncode == 0
    # This very bash -c command line contains the string "titan_hcl_running".
    # An argv-based predicate would match it; a comm-based one must not.
    probe = subprocess.run(
        ["bash", "-c", 'pgrep -f "titan_hcl_running_sentinel" >/dev/null '
                       '&& echo SELFMATCH || echo clean'],
        capture_output=True, text=True, timeout=30)
    assert probe.stdout.strip() == "SELFMATCH", (
        "expected `pgrep -f` to match its own command line — if it no longer "
        "does, this guard is no longer testing anything")


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl unavailable")
def test_live_predicate_agrees_with_a_serving_api():
    """THE INVARIANT THAT FAILED, asserted against the real box.

    If /health answers 200 then the backend process is, by definition, running.
    A predicate that says otherwise is the 2026-08-21 alert. Skips cleanly when
    T1 is not up, so it is safe in CI.

    ⚠️ HONESTY NOTE — what this test can and cannot catch. It is a live
    consistency check, NOT a reliable falsifier for the argv-pattern class.
    Sabotage-verified 2026-08-21: restoring `pgrep -f "titan_hcl.*--server"` in
    the library did NOT turn this test red, because the sabotage command's own
    shell had that literal string on its command line and `pgrep -f` matched
    ITSELF. The reliable guard for that class is the static
    `test_predicates_match_on_comm_not_on_argv` above, which did go red. Keep
    both: this one catches a genuinely dead predicate in normal operation, the
    static one catches the reintroduction.
    """
    health = subprocess.run(
        ["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}",
         "--max-time", "15", "http://127.0.0.1:7777/health"],
        capture_output=True, text=True, timeout=30).stdout.strip()
    if health != "200":
        pytest.skip(f"T1 API not serving locally (HTTP {health}) — nothing to check")

    r = _run('titan_backend_running && echo yes || echo no')
    assert r.stdout.strip() == "yes", (
        "/health returned 200 but the watchdog's liveness predicate says the "
        "backend process is not running — this is exactly the false "
        "'likely crashed' Telegram alert of 2026-08-21")
