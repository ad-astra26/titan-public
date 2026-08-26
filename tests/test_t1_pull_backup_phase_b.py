"""Phase B/C/D of the T1 local pull backup (`RFP_t1_local_pull_backup`).

The puller itself is PowerShell -- it runs on the Maker's Windows machine, because a pull-based
backup must not be startable from the box being backed up. `pwsh` is available on this box, so the
ledger merge is EXECUTED here rather than described: `Test-Ledger.ps1` extracts the real functions
out of the shipped script and asserts against them, so a change to the merge fails this suite.

!! THE SCRIPTS LIVE UNDER `titan-docs/`, DELIBERATELY, AND THAT IS LOAD-BEARING. They carry T1's
public SSH address. `titan-docs/` is not in `ALLOWED_TOPLEVEL_DIRS`, so it cannot reach the public
mirror; `scripts/` is fail-closed but public-bound, and putting them there would have published the
box address on the first sync. `test_backup_dir_never_reaches_public` pins that, so a future
allowlist edit cannot quietly undo it.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BACKUP_DIR = REPO / "titan-docs" / "backup"
PULLER = BACKUP_DIR / "Pull-T1-Backup.ps1"
INSTALLER = BACKUP_DIR / "Install-T1-Task.ps1"

# `titan-docs/` is private-repo material, so it is absent from a public checkout by design. Skipping
# is correct there; failing would make the public suite red for a file it must never contain.
pytestmark = pytest.mark.skipif(
    not BACKUP_DIR.is_dir(), reason="titan-docs/backup is private-repo only"
)


def _pwsh() -> str | None:
    return shutil.which("pwsh") or shutil.which("powershell")


def test_scripts_parse_as_powershell():
    """A shipped script that does not parse is a backup that never runs."""
    pwsh = _pwsh()
    if not pwsh:
        pytest.skip("no pwsh on this box")
    for path in (PULLER, INSTALLER):
        proc = subprocess.run(
            [pwsh, "-NoProfile", "-Command",
             "$e=$null;$t=$null;"
             f"[System.Management.Automation.Language.Parser]::ParseFile('{path}',[ref]$t,[ref]$e)"
             "|Out-Null; if($e){$e|%{$_.Message}; exit 1}"],
            capture_output=True, text=True, timeout=180,
        )
        assert proc.returncode == 0, f"{path.name} does not parse:\n{proc.stdout}{proc.stderr}"


def test_ledger_merge_invariants():
    """Executes the REAL `Merge-BackupLedger` out of the shipped puller.

    Covers gate 6 (two writers, neither erases the other), gate 8 (no secret material in a row),
    gate 10 (`run_kind` recorded), RULE -1 (nothing is ever deleted), and the one that is easiest to
    get backwards: failure to look is NOT evidence of absence.
    """
    pwsh = _pwsh()
    if not pwsh:
        pytest.skip("no pwsh on this box")
    proc = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(BACKUP_DIR / "Test-Ledger.ps1")],
        capture_output=True, text=True, timeout=300, cwd=str(BACKUP_DIR),
    )
    assert proc.returncode == 0, f"ledger merge assertions failed:\n{proc.stdout}{proc.stderr}"
    assert "all merge assertions passed" in proc.stdout


def test_secret_bearing_pull_is_refused_without_a_recipient():
    """Gate 11, structurally rather than by inspection.

    `data/genesis_record.json` holds `shard2_hex` in plaintext, and Shard-3 is deliberately public
    on-chain -- so that one file plus the chain is 2 of 3. The puller must REFUSE rather than write
    it unencrypted, and must refuse rather than silently SKIP it: skipping is worse, because the run
    then reports success while the file it most needed to protect was never copied.
    """
    src = PULLER.read_text(encoding="utf-8")
    # The predicate itself, not a comment about it.
    assert "$secret.Count -gt 0 -and -not $Recipient" in src
    body = src.split("$secret.Count -gt 0 -and -not $Recipient", 1)[1][:600]
    assert "Refusing" in body, "the guard must refuse, not warn"
    assert "return $null" in body, "the guard must abort the pull"


def test_installer_requires_a_recipient():
    """The refusal is moved forward to install time, when a human is definitely watching.

    An unattended task that refuses at 03:00 refuses into a log nobody opens.
    """
    pwsh = _pwsh()
    if not pwsh:
        pytest.skip("no pwsh on this box")
    proc = subprocess.run(
        [pwsh, "-NoProfile", "-File", str(INSTALLER), "-PrintXml"],
        capture_output=True, text=True, timeout=180, cwd=str(BACKUP_DIR),
    )
    assert proc.returncode != 0, "installer accepted a run with no age recipient"
    assert "Recipient is required" in (proc.stdout + proc.stderr)


def test_prose_strings_carry_no_control_characters():
    """PowerShell turns a backtick inside a double-quoted string into an ESCAPE.

    `` `restrict `` is `\\r`, which makes a warning overwrite itself and read as garbage -- a real
    defect found in this file's first draft. Comments are exempt: a backtick in a comment is
    literal.
    """
    pwsh = _pwsh()
    if not pwsh:
        pytest.skip("no pwsh on this box")
    for path in (PULLER, INSTALLER):
        proc = subprocess.run(
            [pwsh, "-NoProfile", "-Command",
             "$e=$null;$t=$null;"
             f"[System.Management.Automation.Language.Parser]::ParseFile('{path}',[ref]$t,[ref]$e)"
             "|Out-Null;"
             "$t | ? { $_.Kind -eq 'StringExpandable' -or $_.Kind -eq 'StringLiteral' } | "
             # `n and `t are legitimate separators in -split; the destructive ones in prose are the
             # others, and \r is the one that actually bit.
             "? { $_.Value -match '[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f]' } | "
             "% { 'CONTROL CHAR: ' + $_.Value }"],
            capture_output=True, text=True, timeout=180,
        )
        assert "CONTROL CHAR" not in proc.stdout, f"{path.name}:\n{proc.stdout}"


def test_backup_dir_never_reaches_public():
    """Gate 9. `titan-docs/backup/` holds T1's SSH address and the ledger's absolute paths.

    Pinned as a test rather than trusted to the allowlist's current contents, because the failure
    mode is a future edit that adds `titan-docs` for a good reason and publishes this by accident.
    """
    filter_lib = REPO / "scripts" / "public_sync" / "filter_lib.sh"
    if not filter_lib.is_file():
        pytest.skip("public_sync not present")
    text = filter_lib.read_text(encoding="utf-8")
    start = text.index("ALLOWED_TOPLEVEL_DIRS=(")
    allowed = text[start:text.index(")", start)]
    # Only uncommented entries count -- the file documents exclusions as comments inside the array.
    entries = [
        line.split("#")[0].strip().strip('"')
        for line in allowed.splitlines()[1:]
        if line.split("#")[0].strip()
    ]
    assert "titan-docs" not in entries, (
        "titan-docs became publishable -- Pull-T1-Backup.ps1 carries T1's SSH address"
    )


def test_path_list_has_exactly_one_home():
    """`INV-LPB-1`. The puller must read the backup set FROM T1, never keep a copy.

    A fallback list here would be the second home this design exists to prevent, and it would go
    stale invisibly while every run stayed green.

    !! ASSERTED AGAINST TOKENS, NOT AGAINST THE FILE'S TEXT. The first version of this test read
    the raw source and failed on the word `studio_exports/` sitting in a DOC COMMENT explaining why
    the tier matters. Prose that mentions a path is not a second copy of the path list -- code that
    contains one is. Grepping text cannot tell those apart, and the same mistake has now been made
    in three different test files in this repo.
    """
    pwsh = _pwsh()
    if not pwsh:
        pytest.skip("no pwsh on this box")
    proc = subprocess.run(
        [pwsh, "-NoProfile", "-Command",
         "$e=$null;$t=$null;"
         f"[System.Management.Automation.Language.Parser]::ParseFile('{PULLER}',[ref]$t,[ref]$e)"
         "|Out-Null;"
         "$t | ? { $_.Kind -ne 'Comment' } | % { $_.Text } | Out-String"],
        capture_output=True, text=True, timeout=180,
    )
    code = proc.stdout
    assert "backup_inventory.py --json" in code, "the puller no longer reads the set from T1"
    for leaked in ("PERSONALITY_PATHS", "WEEKLY_EXTRA_PATHS", "TIMECHAIN_PATHS", "studio_exports"):
        assert leaked not in code, (
            f"the puller now carries its own copy of the path set ({leaked!r}) in CODE"
        )


def test_own_backups_exclusion_does_not_over_match():
    """Q3b (Maker, 2026-08-26): `data/backups/` is excluded by NAME.

    It is Titan's own backup staging -- 6.23 GB of 15.60, backups of data this plane already pulls
    in full. Excluded by name with the reason attached, never by a size filter: a filter that
    quietly drops the biggest directory is indistinguishable from a backup that stopped working.

    The risk in a path prefix is OVER-matching, and it is silent -- `data/backups_archive/` would
    vanish from the backup with no error anywhere. Hence the `(/|$)` boundary, asserted here.
    """
    import re

    pattern = r"^data/backups(/|$)"
    excluded = ["data/backups", "data/backups/2026-08"]
    kept = [
        "data/backups_archive/x",   # different directory, must survive
        "data/backupsomething",     # prefix collision, must survive
        "backups/x",                # top-level, not ours
        "data/consciousness.db",
        "data/genesis_record.json",
        "studio_exports/a.png",
    ]
    for p in excluded:
        assert re.match(pattern, p), f"{p} should be excluded"
    for p in kept:
        assert not re.match(pattern, p), f"{p} was excluded by over-matching"


def test_exclusion_is_announced_and_recorded():
    """An exclusion nobody is told about becomes a gap nobody can explain.

    So it prints on every run AND lands in the ledger's run row -- the choice is never inferred
    from a byte count six months later.
    """
    src = PULLER.read_text(encoding="utf-8")
    assert "IncludeOwnBackups" in src, "the exclusion must be reversible by flag"
    assert "excluding data/backups/" in src, "the exclusion must announce itself"
    assert "own_backups_included" in src, "the ledger must record which way the run went"


def test_tilde_is_resolved_once_not_escaped_per_callsite():
    """`~` does not expand inside single quotes, and every path here is single-quoted on purpose.

    `mkdir -p '~/titan-mirror'` creates a directory literally named `~`. The backup then succeeds
    into a junk directory and `-Verify` PASSES, because everything downstream uses the same wrong
    path consistently -- a false green that is self-consistent and completely wrong.

    Asserted as *resolved once* rather than *escaped correctly everywhere*: eight call sites is
    eight chances to get it wrong, and the ninth gets added next month.
    """
    src = PULLER.read_text(encoding="utf-8")
    assert "function Resolve-WslPath" in src
    assert "$Mirror = Resolve-WslPath $Mirror" in src
    assert "$Key    = Resolve-WslPath $Key" in src
    # The resolution must happen before the first consumer, or it resolves nothing.
    assert src.index("$Mirror = Resolve-WslPath") < src.index("$mirrorEsc = $Mirror")
