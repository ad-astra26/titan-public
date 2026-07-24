"""Falsifier for D2 fix (1) — F4_BACKUP_LAG must compare LIKE-FOR-LIKE.

Root (traced): meditation `count` increments on EVERY completed cycle incl.
success=False (publisher.record_completion), while backup `meditation_count`
counts only successful meditations (backup.py skips success=False). Comparing
them in F4 is apples-to-oranges → constant false 5411-lag noise.

Fix: publisher tracks `successful_count` (increment only on success); F4 compares
THAT vs backup (fallback to `count` when the field is absent → old states + old
tests unchanged).
"""
from __future__ import annotations

import time

from titan_hcl.logic.meditation_watchdog import MeditationWatchdog
from titan_hcl.logic.meditation_state_publisher import MeditationStatePublisher


# ── Publisher: successful_count increments only on success ────────────

def _pub():
    return MeditationStatePublisher(titan_id="TEST_F4")


def test_record_completion_success_increments_successful_count():
    p = _pub()
    assert p.get_successful_count() == 0
    p.record_completion(epoch_id=1, completion={"success": True})
    assert p.get_successful_count() == 1
    assert p.get_count() == 1


def test_record_completion_failure_does_not_increment_successful_count():
    p = _pub()
    p.record_completion(epoch_id=1, completion={"success": False})
    # A non-productive cycle still counts toward all-cycles `count`, but NOT
    # toward successful_count (mirrors backup.py skipping success=False).
    assert p.get_count() == 1
    assert p.get_successful_count() == 0


# ── Watchdog F4: compares successful_count, not all-cycles count ──────

def _tracker(*, count, successful_count=None, last_ts=None):
    t = {"last_ts": last_ts if last_ts is not None else time.time() - 60,
         "count": count, "count_since_nft": 0, "in_meditation": False,
         "last_epoch": 0}
    if successful_count is not None:
        t["successful_count"] = successful_count
    return t


def test_f4_no_false_lag_when_successful_count_matches_backup():
    """The 2026-07-24 incident condition: count=6163 (all cycles) but
    successful_count=752 == backup=752 → NO F4 (old code fired lag=5411)."""
    wd = MeditationWatchdog("T1")
    now = time.time()
    tracker = _tracker(count=6163, successful_count=752, last_ts=now - 60)
    f4 = [a for a in wd.check(tracker, now, backup_state_count=752)
          if a.failure_mode == "F4_BACKUP_LAG"]
    assert f4 == []


def test_f4_still_fires_on_real_backup_lag():
    """Backup genuinely behind successful meditations → F4 fires."""
    wd = MeditationWatchdog("T1")
    now = time.time()
    tracker = _tracker(count=6170, successful_count=760, last_ts=now - 60)
    f4 = [a for a in wd.check(tracker, now, backup_state_count=752)
          if a.failure_mode == "F4_BACKUP_LAG"]
    assert len(f4) == 1
    assert f4[0].diagnostic["lag"] == 8


def test_f4_falls_back_to_count_when_successful_count_absent():
    """Backward-compat: a tracker without successful_count uses `count`
    (old states + existing F4 tests keep working)."""
    wd = MeditationWatchdog("T1")
    now = time.time()
    tracker = _tracker(count=10, last_ts=now - 60)  # no successful_count
    f4 = [a for a in wd.check(tracker, now, backup_state_count=7)
          if a.failure_mode == "F4_BACKUP_LAG"]
    assert len(f4) == 1
    assert f4[0].diagnostic["lag"] == 3
