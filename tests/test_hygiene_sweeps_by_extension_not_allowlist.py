"""The janitor must catch orphaned temp databases it has never been told about.

🚨 **The defect.** `scripts/titan_hygiene.sh` exists *specifically* to stop a recurring `/tmp` fill —
its own header calls itself the scheduled replacement for a manual cleanup. On 2026-08-22 **8 GB of
`/tmp/tmp*.duckdb`** accumulated anyway, while the janitor ran clean every day and reclaimed **0 MB**:
its `/tmp` rule was an **allowlist of known names** (`tmp*.bin`, `tmp*.db`, a handful of tarballs) and
`tmp*.duckdb` matched nothing it looked for.

*A cleanup job that cannot see the thing filling the disk is indistinguishable from one that is
working* — and this one reported success daily throughout.

⚠️ **Why the fix is by EXTENSION and not "add .duckdb".** Adding the name that bit us would leave the
same shape in place: an allowlist only ever catches yesterday's leak. `[V]` 2026-08-26 **no code in
this repo creates a temp `.duckdb` at all** — the producer is a library or an external process — so a
janitor that can only clean what we remember writing is structurally the wrong instrument.

**Both directions are asserted below**, because a sweep that eats live files is worse than one that
misses dead ones: a stale orphan must go, and a FRESH file of the same shape must survive.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "titan_hygiene.sh"

pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="titan_hygiene.sh not present")

#: Shapes a `tempfile.mkstemp()` leak actually takes. `.duckdb` is the one that cost 8 GB.
_ORPHAN_SUFFIXES = (".duckdb", ".sqlite", ".sqlite3", ".db", ".db-wal", ".db-shm")


def _sweep_rule_text() -> str:
    """The /tmp portion of the script, read as text.

    The sweep itself is exercised for real in the live test below; this is for asserting the RULE's
    shape, which a live run cannot show (a passing run proves the rule fired, not that it is general).
    """
    return SCRIPT.read_text(encoding="utf-8")


@pytest.mark.parametrize("suffix", _ORPHAN_SUFFIXES)
def test_the_rule_covers_each_orphan_shape(suffix):
    body = _sweep_rule_text()
    assert f"-name 'tmp*{suffix}'" in body, (
        f"the /tmp sweep does not match tmp*{suffix}. An allowlist that omits a shape lets that "
        f"shape accumulate silently while the janitor reports success — which is exactly how 8 GB "
        f"of tmp*.duckdb was reached.")


def test_a_STALE_orphan_is_actually_swept(tmp_path, monkeypatch):
    """The live half — the verification the bug entry itself specifies: plant a stale orphan, run the
    real script, confirm it is gone. Runs against the REAL /tmp because that is the path the rule
    names; the filenames are uniquely prefixed so nothing else can be touched."""
    tag = f"tmp_pytest_hygiene_{os.getpid()}"
    planted = []
    for suffix in _ORPHAN_SUFFIXES:
        p = Path("/tmp") / f"{tag}{suffix}"
        p.write_bytes(b"x" * 1024)
        old = time.time() - 3 * 86400          # 3 days — past the 1-day guard
        os.utime(p, (old, old))
        planted.append(p)

    subprocess.run(["bash", str(SCRIPT)], cwd=ROOT, capture_output=True, timeout=600)

    survivors = [p.name for p in planted if p.exists()]
    for p in planted:                          # never leave litter behind, pass or fail
        p.unlink(missing_ok=True)
    assert not survivors, (
        f"the janitor ran and left these stale orphans behind: {survivors}. It reports success "
        f"either way, which is what made the original 8 GB fill invisible.")


def test_a_FRESH_file_of_the_same_shape_SURVIVES(tmp_path):
    """🚨 The direction that matters more. A sweep with no age guard would delete a database another
    process is mid-write on. The `-mtime +1` guard is what makes this rule safe to generalise, and a
    test that only checked deletion would happily pass over a janitor that eats live data."""
    tag = f"tmp_pytest_hygiene_fresh_{os.getpid()}"
    fresh = Path("/tmp") / f"{tag}.duckdb"
    fresh.write_bytes(b"x" * 1024)             # mtime = now
    try:
        subprocess.run(["bash", str(SCRIPT)], cwd=ROOT, capture_output=True, timeout=600)
        assert fresh.exists(), (
            "the janitor deleted a FRESH temp database. The age guard is gone or wrong — this sweep "
            "would destroy a file a live process is still writing.")
    finally:
        fresh.unlink(missing_ok=True)
