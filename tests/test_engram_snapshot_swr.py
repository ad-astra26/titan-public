"""Falsifier: the engrams endpoint must not parse a 28 MB snapshot in-request."""
import json
import os
import time

import pytest

from titan_hcl.api import synthesis_engram_handlers as H


@pytest.fixture(autouse=True)
def _clean():
    H._reset_cache_for_tests()
    yield
    H._reset_cache_for_tests()


def _write(p, tag, mtime=None):
    p.write_text(json.dumps({"version": 1, "exported_at": tag,
                             "concepts": [{"engram_id": "e1", "version": 1,
                                           "groundedness": 0.5, "tag": tag}]}))
    if mtime:
        os.utime(p, (mtime, mtime))


def test_cold_load_parses(tmp_path):
    p = tmp_path / "spine_snapshot.json"
    _write(p, "first")
    d = H._load_snapshot(str(p))
    assert d["exported_at"] == "first"


def test_same_mtime_is_a_cache_hit(tmp_path):
    p = tmp_path / "spine_snapshot.json"
    _write(p, "first", mtime=1_000_000)
    assert H._load_snapshot(str(p))["exported_at"] == "first"
    # Rewrite CONTENT but keep mtime — a cache hit must not re-read.
    p.write_text(json.dumps({"exported_at": "sneaky", "concepts": []}))
    os.utime(p, (1_000_000, 1_000_000))
    assert H._load_snapshot(str(p))["exported_at"] == "first"


def test_new_mtime_serves_the_OLD_view_immediately(tmp_path):
    """THE FALSIFIER — a new snapshot must NOT be parsed in the request path."""
    p = tmp_path / "spine_snapshot.json"
    _write(p, "first", mtime=1_000_000)
    assert H._load_snapshot(str(p))["exported_at"] == "first"

    _write(p, "second", mtime=2_000_000)
    t0 = time.time()
    got = H._load_snapshot(str(p))
    elapsed = time.time() - t0

    assert got["exported_at"] == "first", (
        "the request-path load returned the NEW payload, meaning it parsed "
        "in-request — that is the 2.08s cost that timed the endpoint out")
    assert elapsed < 0.5, f"request path blocked for {elapsed:.2f}s"


def test_background_refresh_eventually_installs_the_new_view(tmp_path):
    """Stale, but only briefly — the refresh must actually land."""
    p = tmp_path / "spine_snapshot.json"
    _write(p, "first", mtime=1_000_000)
    H._load_snapshot(str(p))
    _write(p, "second", mtime=2_000_000)
    H._load_snapshot(str(p))              # triggers the background refresh

    for _ in range(100):
        if H._load_snapshot(str(p)).get("exported_at") == "second":
            break
        time.sleep(0.02)
    assert H._load_snapshot(str(p))["exported_at"] == "second", (
        "background refresh never installed the new snapshot — the view would "
        "be frozen forever, which is worse than the timeout it replaced")


def test_missing_file_returns_none(tmp_path):
    assert H._load_snapshot(str(tmp_path / "nope.json")) is None
