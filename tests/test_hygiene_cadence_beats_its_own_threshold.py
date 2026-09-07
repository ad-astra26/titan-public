"""The janitor's CADENCE must beat the tightest threshold the janitor itself declares."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "titan_hygiene.sh"
TIMER = ROOT / "scripts" / "systemd" / "titan-hygiene.timer"

pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="titan_hygiene.sh not present")

#: `OnCalendar=` shorthands, in minutes. Anything else is refused rather than guessed at.
_CADENCE_MIN = {"minutely": 1, "hourly": 60, "daily": 1440, "weekly": 10080, "monthly": 43200}


def _tightest_threshold_minutes() -> tuple[int, str]:
    """The shortest age the script is willing to call 'orphaned', in minutes."""
    body = SCRIPT.read_text(encoding="utf-8")
    found: list[tuple[int, str]] = []
    for m in re.finditer(r"-mmin\s+\+(\d+)", body):
        found.append((int(m.group(1)), m.group(0)))
    for m in re.finditer(r"-mtime\s+\+(\d+)", body):
        found.append((int(m.group(1)) * 1440, m.group(0)))
    assert found, (
        "no -mmin/-mtime threshold found in titan_hygiene.sh — the guard cannot read its own input, "
        "which is RED rather than a pass")
    return min(found)


def _cadence_minutes() -> tuple[int, str]:
    assert TIMER.exists(), (
        f"{TIMER} is missing. The timer MUST be versioned beside the script: it was unversioned for "
        f"months, which is precisely why a 2-hour rule ran on a 24-hour cadence unnoticed.")
    body = TIMER.read_text(encoding="utf-8")
    lines = [l.split("=", 1)[1].strip()
             for l in body.splitlines() if l.strip().startswith("OnCalendar=")]
    assert lines, "the timer declares no OnCalendar= — refusing to assume a cadence"
    assert len(lines) == 1, f"multiple OnCalendar= entries ({lines}); this guard reads one"
    spec = lines[0]
    if spec in _CADENCE_MIN:
        return _CADENCE_MIN[spec], spec
    # `*-*-* HH:MM:SS` — a fixed wall-clock time is once a day.
    if re.fullmatch(r"\*-\*-\* \d{2}:\d{2}(:\d{2})?", spec):
        return 1440, spec
    # `*:0/15` — every 15 minutes.
    m = re.fullmatch(r"\*:0?/(\d+)", spec)
    if m:
        return int(m.group(1)), spec
    pytest.fail(
        f"cannot parse OnCalendar={spec!r}. FAILING CLOSED rather than assuming it is frequent "
        f"enough — an unparsed cadence is exactly how the 24h/2h mismatch survived.")


def test_the_sweep_runs_at_least_as_often_as_it_declares_things_stale():
    threshold, thr_txt = _tightest_threshold_minutes()
    cadence, cad_txt = _cadence_minutes()
    assert cadence <= threshold, (
        f"the janitor calls things orphaned after {threshold} min ({thr_txt}) but only RUNS every "
        f"{cadence} min (OnCalendar={cad_txt}) — a {cadence / threshold:.0f}x mismatch.\n\n"
        f"Everything that goes stale between sweeps simply accumulates: [V] 2026-08-26 that was "
        f"1.8 GB of backup staging sitting 195 and 438 minutes past its own rule while the janitor's "
        f"log reported success. Tighten OnCalendar, or widen the threshold — but they are one policy "
        f"and must agree.")


def test_the_timer_is_versioned_next_to_the_script_it_schedules():
    """Half of this defect was that the cadence lived only on the box. A reviewer reading the sweep rule in git had
    no way to see how often it ran.
    """
    assert TIMER.exists() and (TIMER.parent / "titan-hygiene.service").exists(), (
        "the hygiene units must be versioned in scripts/systemd/ — an unversioned schedule is a "
        "policy nobody can review")


def test_the_cadence_leaves_real_headroom_not_just_a_tie():
    """A cadence exactly equal to the threshold sweeps an item on average half a period late, and any jitter
    (`RandomizedDelaySec`) pushes it later still. Require 2x.
    """
    threshold, _ = _tightest_threshold_minutes()
    cadence, cad_txt = _cadence_minutes()
    assert cadence * 2 <= threshold, (
        f"OnCalendar={cad_txt} ({cadence} min) has no headroom under a {threshold} min threshold. "
        f"With RandomizedDelaySec jitter an orphan can outlive several sweeps.")
