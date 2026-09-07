"""`scripts/backup_inventory.py` —."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "backup_inventory.py"

pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="backup_inventory.py not present")


def _fake_titan(tmp_path: Path, *, with_birth=True, extra=()):
    """A minimal Titan-shaped checkout: the birth certificate plus whatever else is asked for."""
    d = tmp_path / "data"
    d.mkdir(parents=True)
    if with_birth:
        (d / "genesis_record.json").write_text('{"titan_pubkey":"x"}', encoding="utf-8")
    for rel in extra:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 128)
    return tmp_path


def _run(repo_root: Path, *args):
    return subprocess.run([sys.executable, str(SCRIPT), "--repo-root", str(repo_root), *args],
                          capture_output=True, text=True, timeout=600, cwd=str(ROOT))


def test_a_checkout_with_no_birth_certificate_is_REFUSED(tmp_path):
    """A worktree is not an empty Titan and must not be mistaken for one."""
    r = _run(_fake_titan(tmp_path, with_birth=False, extra=("data/some.db",)))
    assert r.returncode == 3, (
        f"expected exit 3, got {r.returncode}. A gitignored data/ makes a worktree look like a "
        f"nearly-empty Titan; without this guard a puller would back up almost nothing and report "
        f"success.\nstderr: {r.stderr[:300]}")
    assert "genesis_record.json" in r.stderr


def test_an_unclassified_file_lands_in_the_COMPLEMENT_and_is_backed_up(tmp_path):
    """The whole point of deriving E. A subsystem invented tomorrow is included today."""
    root = _fake_titan(tmp_path, extra=("data/brand_new_subsystem_nobody_listed.db",))
    r = _run(root, "--json")
    assert r.returncode == 0, r.stderr[:400]
    inv = json.loads(r.stdout)
    hit = [i for i in inv["items"] if "brand_new_subsystem" in i["path"]]
    assert hit, "an unclassified data/ file was not picked up at all — it would be silently unbacked"
    assert hit[0]["tier"] == "E_complement" and hit[0]["exists"]


def test_the_secret_bearing_paths_are_FLAGGED(tmp_path):
    """Storing it unencrypted turns a 2-of-3 into a 1-of-1 for whoever holds the destination disk."""
    root = _fake_titan(tmp_path, extra=("data/titan_identity_keypair.json",))
    inv = json.loads(_run(root, "--json").stdout)
    flagged = {i["path"].rstrip("/") for i in inv["items"] if i["secret_bearing"]}
    assert "data/genesis_record.json" in flagged, (
        "genesis_record.json is not flagged secret-bearing — a naive pull would copy a Shamir shard "
        "in plaintext")
    assert "data/titan_identity_keypair.json" in flagged


def test_the_total_is_a_UNION_not_a_sum_of_tiers(tmp_path):
    """A complement dir containing claimed children must not be counted twice — a total that is wrong in the
    REASSURING direction is the worst kind.
    """
    root = _fake_titan(tmp_path, extra=("data/timechain/chain_main.bin", "data/timechain/other.bin"))
    inv = json.loads(_run(root, "--json").stdout)
    t = inv["totals"]
    assert t["bytes"] <= t["bytes_naive_sum"], t
    if t["overlapping"]:
        assert t["bytes"] < t["bytes_naive_sum"], (
            "an overlap was detected but the union total equals the naive sum — the dedupe is a no-op")


def test_the_tier_lists_come_FROM_CODE_not_from_a_copy():
    """If this file ever grows its own transcription of PERSONALITY_PATHS, the backup gains a second home for 'what
    to back up' — the exact defect that hit F-218, F4 and the chained-incrementals config in one day, with the
    worst blast radius.
    """
    body = SCRIPT.read_text(encoding="utf-8")
    assert "RebirthBackup.PERSONALITY_PATHS" in body
    assert "RebirthBackup.WEEKLY_EXTRA_PATHS" in body
    assert "RebirthBackup.TIMECHAIN_PATHS" in body
    assert "inner_memory.db" not in body, (
        "a PERSONALITY path is hardcoded here — the list must be READ from code, never restated")


def test_it_writes_nothing_and_touches_no_network(tmp_path):
    """is discovery. A dry-run that mutates is not a dry-run."""
    root = _fake_titan(tmp_path, extra=("data/a.db",))
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    assert _run(root, "--json").returncode == 0
    after = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    assert before == after, "the inventory modified the tree it was inspecting"
    body = SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("requests", "urllib", "socket", "subprocess", "open(", "shutil"):
        assert forbidden not in body, f"{forbidden!r} appears in a read-only discovery script"
