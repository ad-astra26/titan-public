"""The fleet gate must not report "diverged" when it merely could not look.

`scripts/fleet_consistency_check.sh` is RULE 1: the mandatory first step of every
session start AND close, and a red result is a hard STOP.

**The defect, observed twice.** `probe_remote()` captures ssh's STDOUT only. When
ssh fails, the triple is empty, and the comparison ``[ "$B1" = "$B2" ]`` puts a
real hash against ``""`` — unequal — so the script prints ``✗ BINARY DRIFT`` and
``STOP`` about two boxes it never contacted.

  · 2026-08-26 — ``ping 203.0.113.10`` 100% loss (box down)
  · 2026-09-06 — ping SUCCEEDS at 0% loss; ssh fails on a CHANGED HOST KEY

Two different triggers, same false verdict: it is a gate defect, not an outage.

**Why this is worth a HIGH.** A gate that returns the same red for *"the fleet
diverged"* and *"I could not reach two of three boxes"* forces one of two
outcomes, both bad: a session stops forever on an unreachable box, or it learns to
read past a red gate. **A gate that is routinely overridden is worse than none,
because it still looks like protection.** That is the false-green shape wearing red.

**Three outcomes, not two:** CONSISTENT / DIVERGENT / UNKNOWN(which boxes, why).
UNKNOWN must still block a DEPLOY — you cannot deploy to a box you cannot see —
but must never assert an equality or an inequality it did not measure.
"""
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "fleet_consistency_check.sh"


_STUB_SEQ = [0]


def _run_with_fake_ssh(tmp_path, ssh_body: str):
    """Run the real gate with `ssh` stubbed on PATH.

    Each call gets its OWN stub dir — two invocations in one test share tmp_path,
    and reusing it made the second call die on mkdir rather than exercise the gate.
    """
    _STUB_SEQ[0] += 1
    binhome = tmp_path / f"fakebin{_STUB_SEQ[0]}"
    binhome.mkdir()
    ssh = binhome / "ssh"
    ssh.write_text("#!/usr/bin/env bash\n" + ssh_body)
    ssh.chmod(ssh.stat().st_mode | stat.S_IEXEC)

    env = dict(os.environ)
    env["PATH"] = f"{binhome}:{env['PATH']}"
    return subprocess.run(
        ["bash", str(SCRIPT)], cwd=str(REPO), env=env,
        capture_output=True, text=True, timeout=180)


@pytest.mark.skipif(not SCRIPT.exists(), reason="gate script not present")
def test_unreachable_boxes_are_UNKNOWN_not_DRIFT(tmp_path):
    """THE CLAIM: ssh failing must not be reported as divergence.

    The stub mimics the real 2026-09-06 failure: a changed host key — nothing on
    stdout, a message on stderr, non-zero exit.
    """
    res = _run_with_fake_ssh(tmp_path, (
        'echo "@@@@@@@@ WARNING: HOST IDENTIFICATION HAS CHANGED @@@@@@@@" >&2\n'
        'echo "Host key verification failed." >&2\n'
        'exit 255\n'))
    out = res.stdout + res.stderr

    assert "UNREACHABLE" in out.upper() or "UNKNOWN" in out.upper(), (
        f"the gate must say it could not LOOK. Got:\n{out[-900:]}")

    # Assert on the VERDICT line, not on the presence of a word: the correct
    # output legitimately contains "it is NOT evidence of drift", and an earlier
    # version of this test failed on that prose while the gate was already right.
    verdict = [ln for ln in out.splitlines() if ln.strip().startswith("RESULT:")]
    assert verdict, f"no RESULT line at all. Got:\n{out[-900:]}"
    assert "DRIFT" not in verdict[-1].upper(), (
        f"the gate's VERDICT claims drift about boxes it never contacted: "
        f"{verdict[-1]!r}")
    assert "UNKNOWN" in verdict[-1].upper(), (
        f"the verdict must name the state as UNKNOWN, not merely avoid the word "
        f"DRIFT: {verdict[-1]!r}")


@pytest.mark.skipif(not SCRIPT.exists(), reason="gate script not present")
def test_unreachable_still_blocks_a_deploy(tmp_path):
    """UNKNOWN is not a pass: you cannot deploy to a box you cannot see."""
    res = _run_with_fake_ssh(tmp_path, 'exit 255\n')
    assert res.returncode != 0, (
        "an unreachable fleet must NOT exit 0 — that would let a deploy proceed "
        "against boxes whose state is unknown")


@pytest.mark.skipif(not SCRIPT.exists(), reason="gate script not present")
def test_unknown_and_divergent_are_distinguishable_by_exit_code(tmp_path):
    """A caller must be able to tell 'could not look' from 'genuinely differs'.

    Same red to a human is tolerable; the same EXIT CODE means no script can ever
    react differently to the two.
    """
    unreachable = _run_with_fake_ssh(tmp_path, 'exit 255\n')
    divergent = _run_with_fake_ssh(
        tmp_path, 'echo "deadbeefcafe|deadbeefcafe|deadbeefcafe"\nexit 0\n')
    assert unreachable.returncode != divergent.returncode, (
        f"UNKNOWN and DIVERGENT both exit {unreachable.returncode} — "
        f"indistinguishable to any automation")


@pytest.mark.skipif(not SCRIPT.exists(), reason="gate script not present")
def test_a_genuinely_divergent_fleet_is_still_caught(tmp_path):
    """The negative: the fix must not turn real drift into a shrug."""
    res = _run_with_fake_ssh(
        tmp_path, 'echo "deadbeefcafe|deadbeefcafe|deadbeefcafe"\nexit 0\n')
    out = (res.stdout + res.stderr).upper()
    assert "DRIFT" in out, (
        f"a fleet on genuinely different binaries must still report DRIFT. "
        f"Got:\n{out[-700:]}")
    assert res.returncode != 0
