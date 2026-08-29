"""The janitor may not report success while the disk is full of things it cannot name.

🚨 **The defect, measured on T1 2026-08-29.** `titan-hygiene.service` ran at 13:00:35, exited **0**,
and its own closing line read `done — 100% used, 1.1G free`. It swept, succeeded, and reclaimed
essentially nothing — because every one of the top consumers sat outside the two roots it scans
(`find /tmp -maxdepth 1` and `find data`):

    /tmp/claude-1000/**      8.5 G   nested — `-maxdepth 1` never descends
    ~/engram-backups/        6.4 G   outside /tmp and data/ entirely
    ~/.claude-mem/           4.5 G   outside both roots
    /tmp/tmp*/p2.db          ~1.3 G  a *directory* named tmp* — rule 1a is `-type f`

**Why this is a different defect from `test_hygiene_sweeps_by_extension_not_allowlist`.** That one
fixed *what* the janitor matches (name-allowlist → extension). This one is about *where it looks* and
*what it owes*: the sweep is still pinned to two hardcoded roots at depth 1, so the very next leak in
a new location is invisible again — and invisible in the one way that is indistinguishable from
working. The sibling test's own docstring names the principle and the fix stopped one level short of
it: **an allowlist of PATHS is an allowlist too.**

**The architectural close.** Widening patterns is the treadmill — you can only ever add the shape that
already bit you. The janitor is instead made *accountable for the outcome*: after sweeping it
enumerates the largest consumers it does not own and reports them as UNEXPLAINED, and when the
filesystem is above the high-water mark it **exits non-zero** so systemd records a failure. A leak
anywhere on the box is then either cleaned or named, by the job itself — never silently absent.

This is the missing half of a loop that already exists: `disk_watch.sh` pages at 80/90% and tells the
Maker to *"run scripts/titan_hygiene.sh"*, which then reports success and frees nothing. The alarm
knows the disk is full; nothing in the loop knows WHAT filled it, so every occurrence has ended in a
manual hunt.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "titan_hygiene.sh"
MODULE = ROOT / "scripts" / "disk_accountability.py"

pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="titan_hygiene.sh not present")


def _run_module(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        # `--survey-above-pct 0` forces the walk: these tests assert on CONTENT, and the live
        # box's fill level must not decide whether they exercise anything. The threshold itself is
        # asserted by its own tests below.
        [sys.executable, str(MODULE), "--survey-above-pct", "0", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )


def _plant(root: Path, rel: str, size: int) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * size)
    return p


# ─────────────────────────────────────────────────────────────────────────────
# 1. The core claim: an unowned consumer gets NAMED.
# ─────────────────────────────────────────────────────────────────────────────

def test_an_unowned_consumer_is_named(tmp_path):
    """The 8.5 G `/tmp/claude-1000` case: big, nested, and in no sweep rule.

    A janitor that cannot say this name is the janitor we had — it reported success for seven days
    while this exact shape grew."""
    _plant(tmp_path, "claude-1000/some/deep/nest/session.db", 400_000)
    r = _run_module("--roots", str(tmp_path), "--min-bytes", "100000", "--json")
    assert r.returncode in (0, 2), f"module failed to run: {r.stderr}"
    named = [c["path"] for c in json.loads(r.stdout)["unexplained"]]
    assert any("claude-1000" in n for n in named), (
        f"the survey did not name the largest unowned consumer. Named: {named}. This is the whole "
        f"defect: the disk was at 100% and the job that is supposed to explain it said nothing.")


def test_it_descends_past_depth_one(tmp_path):
    """`-maxdepth 1` is the specific reason /tmp/claude-1000/** was invisible. A survey that only
    sees the top level reproduces the bug it is meant to close."""
    _plant(tmp_path, "a/b/c/d/e/buried.bin", 500_000)
    r = _run_module("--roots", str(tmp_path), "--min-bytes", "100000", "--json")
    named = [c["path"] for c in json.loads(r.stdout)["unexplained"]]
    assert named, "nothing was reported at all — the survey never descended below the root."


# ─────────────────────────────────────────────────────────────────────────────
# 2. The opposite direction — noise is what gets a gate ignored.
# ─────────────────────────────────────────────────────────────────────────────

def test_an_OWNED_artifact_is_NOT_reported_as_unexplained(tmp_path):
    """🚨 The direction that decides whether anyone reads the output.

    A report that lists everything explains nothing. Artifacts the janitor actively sweeps are
    already accounted for — flagging them would train the reader to skip the report, and *a gate that
    is always bypassed is worse than none, because it looks like protection.*"""
    _plant(tmp_path, "tmpABC123.duckdb", 400_000)      # exactly what rule 1a sweeps
    r = _run_module("--roots", str(tmp_path), "--min-bytes", "100000", "--json")
    named = [c["path"] for c in json.loads(r.stdout)["unexplained"]]
    assert not any("tmpABC123" in n for n in named), (
        f"an artifact the janitor already sweeps was reported as UNEXPLAINED: {named}. Every such "
        f"false positive is a reason to stop reading the one report that names real leaks.")


def test_small_fry_is_below_the_floor(tmp_path):
    """A survey with no size floor names hundreds of irrelevant paths and buries the one that
    matters."""
    _plant(tmp_path, "tiny.bin", 10)
    r = _run_module("--roots", str(tmp_path), "--min-bytes", "100000", "--json")
    assert not json.loads(r.stdout)["unexplained"], "a 10-byte file was reported as a disk consumer."


# ─────────────────────────────────────────────────────────────────────────────
# 3. Accountability: it may not report success while the disk is full.
# ─────────────────────────────────────────────────────────────────────────────

def test_it_ESCALATES_when_the_disk_is_full_and_something_is_unexplained(tmp_path):
    """The heart of it. `exit 0` at 100% used is the signal that was missing — systemd recorded a
    clean run every hour while the box was full."""
    _plant(tmp_path, "hog/big.bin", 400_000)
    r = _run_module("--roots", str(tmp_path), "--min-bytes", "100000", "--use-pct", "97")
    # Assert it escalated *for the right reason*. A missing or crashing module also exits non-zero,
    # so a bare `returncode == 2` passes vacuously against no implementation at all -- a false green
    # inside the very test written to catch a false green. The marker proves the survey reached its
    # own verdict rather than the interpreter reaching an error.
    assert "UNEXPLAINED" in r.stdout, (
        f"the survey never reached a verdict (stdout={r.stdout!r} stderr={r.stderr!r}).")
    assert r.returncode == 2, (
        f"the survey exited {r.returncode} with the disk at 97% and an unexplained consumer present. "
        f"Reporting success here is precisely what made seven days of filling invisible.")


def test_it_stays_QUIET_when_the_disk_is_healthy(tmp_path):
    """Unexplained-but-roomy is not an incident. Escalating at 40% would make the failure signal
    worthless within a week."""
    _plant(tmp_path, "hog/big.bin", 400_000)
    r = _run_module("--roots", str(tmp_path), "--min-bytes", "100000", "--use-pct", "40")
    assert r.returncode == 0, (
        f"exited {r.returncode} on a healthy filesystem. A gate that cries at 40% gets muted, and "
        f"then it is not a gate.")


# ─────────────────────────────────────────────────────────────────────────────
# 4. RULE 2 — does the PRODUCT actually run this?
# ─────────────────────────────────────────────────────────────────────────────

def test_the_janitor_actually_invokes_the_survey():
    """A module nothing calls is decoration. Delete the call-site in titan_hygiene.sh and this must
    go red — that is the only thing separating this from a green suite over an unexercised path."""
    assert "disk_accountability.py" in SCRIPT.read_text(encoding="utf-8"), (
        "scripts/titan_hygiene.sh never invokes the survey. The hourly job — the only thing that "
        "runs on a cadence — would keep reporting success while the disk fills.")


def test_the_survey_covers_the_roots_that_actually_filled_the_disk():
    """Scoping the survey to /tmp alone would rebuild the original blind spot: 11 G of the 2026-08-29
    fill (engram-backups + .claude-mem) was in the home directory, not /tmp."""
    body = SCRIPT.read_text(encoding="utf-8")
    call = body[body.index("disk_accountability.py"):]
    call = call[:call.index("\n\n")] if "\n\n" in call else call
    assert "$HOME" in call or "/home" in call, (
        "the survey is pointed only at /tmp. The largest single grower on 2026-08-29 was "
        "~/engram-backups at 6.4 G — outside /tmp entirely.")


# ─────────────────────────────────────────────────────────────────────────────
# 5. The fact now has two homes — force them to agree.
# ─────────────────────────────────────────────────────────────────────────────

def test_owned_globs_stay_in_sync_with_the_sweep():
    """`OWNED_GLOBS` mirrors the shapes `titan_hygiene.sh` sweeps, and a copy of a load-bearing fact
    with no forced path between the two homes is a bug waiting (RULE 0: *a change to a fact is not
    done until every derived copy has moved with it*).

    The drift is silent in the dangerous direction: add a sweep rule to the script and forget this
    list, and the survey starts reporting an artifact that IS being reclaimed — a false positive in
    the one report whose entire value is that everything on it is real."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import re

    import disk_accountability

    body = SCRIPT.read_text(encoding="utf-8")
    swept = set(re.findall(r"-name '([^']+)'", body))
    # `data/`-scoped rules are not part of the /tmp+home survey surface.
    swept = {g for g in swept if not g.startswith((".turn_index", "consciousness.db", "personality_"))}
    missing = sorted(swept - set(disk_accountability.OWNED_GLOBS))
    assert not missing, (
        f"titan_hygiene.sh sweeps {missing} but disk_accountability.OWNED_GLOBS does not list them. "
        f"The survey will report artifacts that a scheduled job already reclaims, and a report with "
        f"false entries is one nobody finishes reading.")


# ─────────────────────────────────────────────────────────────────────────────
# 6. A container is not a finding.
# ─────────────────────────────────────────────────────────────────────────────

def test_a_container_is_split_into_the_children_that_actually_grew(tmp_path):
    """🚨 Measured on the real box before this rule existed: the top line of the report was
    `55.69 GB /home/youruser/projects` — true, useless, and sitting above every row a human could
    act on.

    "Your projects directory is large" is not a finding; *which* project grew is. A survey that stops
    at depth 1 reproduces `-maxdepth 1` in the reporting layer after having fixed it in the
    measurement layer — the same blind spot, one storey up.

    The partition must not double-count: a parent reported alongside its own children inflates the
    total and makes the report unreadable in the other direction."""
    _plant(tmp_path, "projects/alpha/big.bin", 800_000)
    _plant(tmp_path, "projects/beta/big.bin", 700_000)
    _plant(tmp_path, "projects/loose.bin", 50)

    r = _run_module("--roots", str(tmp_path), "--min-bytes", "200000", "--json")
    named = [c["path"] for c in json.loads(r.stdout)["unexplained"]]

    assert any(n.endswith("alpha") for n in named) and any(n.endswith("beta") for n in named), (
        f"the survey named the container instead of the growers. Named: {named}")
    assert not any(n.endswith("projects") for n in named), (
        f"the container itself was reported alongside its children — the same bytes counted twice. "
        f"Named: {named}")


def test_a_directory_that_is_ITSELF_the_grower_is_still_named(tmp_path):
    """The opposite direction. Splitting must not go so far that a genuine single-owner store gets
    shattered into a hundred rows: `~/engram-backups` holding seven ~1 GB tarballs is ONE finding
    ('this store grows ~1 GB/day'), not seven. A directory whose children are all below the floor is
    the thing to name."""
    # \u26a0\ufe0f The children must be DIRECTORIES that are each below the floor. An earlier version of
    # this test planted plain files here and passed against a deliberately sabotaged partition --
    # the split only ever acts on directories, so files could never have been shattered and the
    # test proved nothing. A proof that survives its own sabotage is a stub.
    for i in range(7):
        _plant(tmp_path, f"engram-backups/day{i}/part.tar.enc", 60_000)

    r = _run_module("--roots", str(tmp_path), "--min-bytes", "200000", "--json")
    named = [c["path"] for c in json.loads(r.stdout)["unexplained"]]

    assert any(n.endswith("engram-backups") for n in named), (
        f"a store whose individual files are all small was not named at all. Named: {named}")
    assert not any(re.search(r"day\\d", n) for n in named), (
        f"the store was shattered into its individual files: {named}. Seven rows saying the same "
        f"thing is how a report stops being read.")


# ─────────────────────────────────────────────────────────────────────────────
# 7. The survey must not cost more than it saves.
# ─────────────────────────────────────────────────────────────────────────────

def _run_raw(*args: str) -> subprocess.CompletedProcess:
    """Without the forced-walk flag — exercises the real default gating."""
    return subprocess.run([sys.executable, str(MODULE), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=300)


def test_it_does_NOT_walk_the_tree_on_a_roomy_disk(tmp_path):
    """🚨 Measured 2026-08-29: a full walk of /tmp + $HOME took **3m40s**. This job shares four cores
    with mainnet T1, and *a monitor that costs more than the thing it monitors gets disabled* — which
    puts us straight back to a silent fill, having spent the effort to end one.

    A disk does not go from roomy to full in an hour, so there is nothing to learn from walking one.
    The walk is the expensive part and it is skipped entirely below the pressure threshold; the cheap
    sweep still runs hourly."""
    _plant(tmp_path, "hog/big.bin", 400_000)
    r = _run_raw("--roots", str(tmp_path), "--min-bytes", "100000",
                 "--use-pct", "40", "--survey-above-pct", "80", "--json")
    assert r.returncode == 0
    out = json.loads(r.stdout)
    assert out.get("surveyed") is False, (
        "the survey walked the whole tree on a disk at 40%. That is 3m40s of I/O per hour buying a "
        "fact nobody needs, on the box running mainnet.")
    assert out["unexplained"] == [], "it reported consumers it never actually measured."


def test_it_DOES_walk_once_the_disk_is_under_pressure(tmp_path):
    """The other direction — a threshold that never fires is not a saving, it is the original bug."""
    _plant(tmp_path, "hog/big.bin", 400_000)
    r = _run_raw("--roots", str(tmp_path), "--min-bytes", "100000",
                 "--use-pct", "91", "--survey-above-pct", "80", "--json")
    out = json.loads(r.stdout)
    assert out.get("surveyed") is True and out["unexplained"], (
        "the disk was at 91% and the survey still declined to look. The threshold has swallowed the "
        "one case the whole module exists for.")


def test_the_report_is_capped_to_something_a_human_reads(tmp_path):
    """The first real run printed 40+ rows trailing off into 0.5 GB build caches. A report nobody
    finishes is a report that does not name the culprit — the tail buries the head."""
    for i in range(12):
        _plant(tmp_path, f"d{i}/f.bin", 300_000 + i)
    r = _run_module("--roots", str(tmp_path), "--min-bytes", "100000", "--top", "5", "--json")
    assert len(json.loads(r.stdout)["unexplained"]) == 5, "the --top cap was ignored."


def test_the_size_map_is_bounded_by_depth_not_by_tree_size():
    """The map may only retain what the reporting layer can still ask about.

    ⚠️ **This test was written for a reason that turned out to be false, and is kept for a true one.**
    It was added because `systemctl show -p MemoryPeak` read **1.2 GB** and I called that RSS. It is
    not: `MemoryPeak` is the CGROUP peak — anon + page cache + kernel slab. Measured properly the
    process holds **19 MB** (`/usr/bin/time -v`), of which `anon` is 13 MB; the rest is dentry/inode
    cache that walking millions of paths necessarily fills and the kernel reclaims on demand. There
    was never a memory problem here.

    The bound is still worth asserting on its own terms — an unbounded map grows with the box rather
    than with the report, and that is a real (if latent) coupling. But the justification is
    correctness, not a rescue from pressure that did not exist.

    Asserted on the map's SIZE rather than on process RSS: RSS drifts with the interpreter and would
    make this a flaky test that gets deleted, and the retention is the actual mechanism."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import disk_accountability

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        # 300 directories, all far below the reporting depth.
        for i in range(100):
            os.makedirs(os.path.join(td, f"a{i}", "b", "c", "d", "e"), exist_ok=True)
            with open(os.path.join(td, f"a{i}", "b", "c", "d", "e", "f.bin"), "wb") as fh:
                fh.write(b"x" * 128)

        sizes = disk_accountability._size_map(td, os.stat(td).st_dev, max_depth=3)

    # Assert the MECHANISM, not a magic number: nothing below the reporting horizon may be retained.
    # (A first pass asserted `len(sizes) < 250` and failed at the correct value of 301 — root + the
    # three levels the partition actually reads. A threshold picked by eye tests the threshold.)
    root_depth = td.rstrip(os.sep).count(os.sep)
    too_deep = [k for k in sizes if k.count(os.sep) - root_depth > 3]
    assert not too_deep, (
        f"{len(too_deep)} entries below the reporting horizon were retained, e.g. {too_deep[:3]}. "
        f"Scaled to $HOME that is the 1.2 GB peak measured on the mainnet box — the monitor becoming "
        f"the pressure it exists to report.")
    assert len(sizes) == 301, (
        f"expected root + 3 retained levels of a 100-wide tree = 301 entries, got {len(sizes)}.")
    # And it must still be CORRECT: the shallow entries the partition actually reads survive.
    assert sizes.get(os.path.join(td, "a0")) == 128, (
        "pruning ate a size the reporting layer needs — a bounded map that reports wrong numbers is "
        "worse than an unbounded one.")
