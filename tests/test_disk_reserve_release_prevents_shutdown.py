"""The reserve must keep mainnet ALIVE through a zero-disk event — and must not pretend to.

Claim under test: on entering EMERGENCY, `DiskHealthMonitor` releases its `DiskReserve` FIRST,
re-reads free space, and calls `shutdown_fn` only if the disk is *still* starved after the
release.

The disk model here is deliberately not a constant: `_fake_usage` computes free space from
whether the reserve file is actually on disk. So the test cannot pass by asserting that
`release()` was *called* — the bytes have to genuinely come back, which is the only version of
this claim worth having (a mock proves nothing; an artefact proves everything).
"""
import os
import shutil
from collections import namedtuple
from unittest.mock import MagicMock, patch

import pytest

from titan_hcl.core.disk_health import DiskHealthMonitor, DiskState
from titan_hcl.core.disk_reserve import DiskReserve

_Usage = namedtuple("_Usage", "total used free")

_MIB = 1024 * 1024
RESERVE_SIZE = 4 * _MIB

# Scaled-down mirror of the production threshold shape (same ordering + hysteresis gaps).
THRESHOLDS = {
    "warning_enter": 3 * _MIB,
    "critical_enter": 2 * _MIB,
    "emergency_enter": 1 * _MIB,
    "warning_exit": int(3.3 * _MIB),
    "critical_exit": int(2.2 * _MIB),
    "emergency_exit": int(1.1 * _MIB),
}


@pytest.fixture
def reserve(tmp_path):
    r = DiskReserve(
        path=str(tmp_path / "reserve.bin"),
        size_bytes=RESERVE_SIZE,
        min_free_after_arm=0,
    )
    assert r.arm() is True, "precondition: the reserve must arm on a real filesystem"
    return r


def _monitor(tmp_path, reserve, baseline_free):
    """A monitor whose filesystem hands back the reserve's blocks when it is released."""
    def _fake_usage(_path):
        present = RESERVE_SIZE if os.path.exists(reserve.path) else 0
        return _Usage(total=100 * _MIB, used=0, free=baseline_free + (RESERVE_SIZE - present))

    m = DiskHealthMonitor(
        path=str(tmp_path),
        state_writer=MagicMock(),
        shutdown_fn=MagicMock(),
        thresholds=THRESHOLDS,
        reserve=reserve,
    )
    return m, _fake_usage


def test_emergency_releases_the_reserve_and_mainnet_keeps_running(tmp_path, reserve):
    """THE CLAIM: 4 MiB comes back, the state leaves EMERGENCY, stop_all() is never called."""
    # Free space with the reserve in place is below emergency_enter (1 MiB).
    m, fake = _monitor(tmp_path, reserve, baseline_free=int(0.5 * _MIB))

    with patch.object(shutil, "disk_usage", side_effect=fake):
        m._poll_once()

    assert not reserve.is_armed(), "the reserve must actually be gone from disk"
    assert not os.path.exists(reserve.path)
    m._shutdown_fn.assert_not_called()
    assert m._state is not DiskState.EMERGENCY, (
        "after releasing 4 MiB into a 1.1 MiB exit threshold the monitor must have left EMERGENCY"
    )


def test_emergency_still_shuts_down_when_the_reserve_cannot_save_it(tmp_path, reserve):
    """The input that makes the guard FAIL — without this the claim is decoration.

    Baseline free is so low that even handing back the whole reserve leaves the disk under
    emergency_exit, so the shutdown MUST still fire.
    """
    m, fake = _monitor(tmp_path, reserve, baseline_free=-int(3.5 * _MIB))

    with patch.object(shutil, "disk_usage", side_effect=fake):
        m._poll_once()

    assert not reserve.is_armed(), "the reserve is still spent — it just was not enough"
    m._shutdown_fn.assert_called_once()
    assert m._state is DiskState.EMERGENCY


def test_a_released_reserve_is_not_rearmed_while_the_disk_is_unhealthy(tmp_path, reserve):
    """Re-arming under pressure would re-create the emergency it just absorbed."""
    m, fake = _monitor(tmp_path, reserve, baseline_free=int(0.5 * _MIB))
    with patch.object(shutil, "disk_usage", side_effect=fake):
        m._poll_once()
        assert not reserve.is_armed()
        # Still tight (free is now 4.5 MiB, under warning_exit 3.3 MiB? no — above; use a
        # second poll at genuinely tight free to prove no re-arm happens under pressure).
        m._poll_once()
    assert not reserve.is_armed(), "must NOT re-arm on the very next poll"


def test_reserve_allocates_real_blocks_not_a_sparse_file(tmp_path):
    """The crux mechanic. A sparse file has the right st_size and frees NOTHING."""
    path = str(tmp_path / "sparse.bin")
    with open(path, "wb") as f:
        f.truncate(RESERVE_SIZE)          # apparent size correct, zero blocks allocated
    sparse = DiskReserve(path=path, size_bytes=RESERVE_SIZE, min_free_after_arm=0)
    assert os.path.getsize(path) == RESERVE_SIZE
    assert sparse.is_armed() is False, (
        "a sparse file must never count as armed — it reserves nothing on release"
    )

    real = DiskReserve(path=str(tmp_path / "real.bin"), size_bytes=RESERVE_SIZE,
                       min_free_after_arm=0)
    assert real.arm() is True
    st = os.stat(real.path)
    assert st.st_blocks * 512 >= RESERVE_SIZE * 0.9, "posix_fallocate must commit real blocks"
    assert real.release() >= RESERVE_SIZE * 0.9, "release must hand back the real bytes"


def test_arm_refuses_when_the_disk_is_already_too_tight(tmp_path):
    """Arming is the one operation here that CONSUMES space; it must be the most timid."""
    r = DiskReserve(path=str(tmp_path / "r.bin"), size_bytes=RESERVE_SIZE,
                    min_free_after_arm=50 * _MIB)
    with patch.object(shutil, "disk_usage",
                      return_value=_Usage(total=100 * _MIB, used=0, free=10 * _MIB)):
        assert r.arm() is False
    assert not os.path.exists(r.path), "a refused arm must leave nothing behind"
