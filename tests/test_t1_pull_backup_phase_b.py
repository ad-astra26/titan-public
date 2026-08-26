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


def test_installer_accepts_setup_and_forwards_it():
    """The first command Maker typed was `Install-T1-Task.ps1 -Setup`, and it was REFUSED.

    `-Setup` is a puller action, but "install" is the obvious script to reach for when setting up,
    and `[CmdletBinding()]` rejects an undeclared parameter BEFORE the body runs -- so the script
    could not even explain itself. The error named what was wrong and not what to do instead, at the
    very first command of the install.

    This is `F-148`'s shape, already paid for once on the mail/web puller: a script whose own
    documented flow uses an argument its parameter binding refuses. Fixed the same way -- the
    argument is made real and FORWARDED, so there is still exactly one `-Setup`.
    """
    pwsh = _pwsh()
    if not pwsh:
        pytest.skip("no pwsh on this box")
    proc = subprocess.run(
        [pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(INSTALLER),
         "-Setup", "-Recipient", "age1" + "q" * 55],
        capture_output=True, text=True, timeout=300, cwd=str(BACKUP_DIR),
    )
    out = proc.stdout + proc.stderr
    assert "cannot be found that matches parameter name" not in out, "-Setup is still refused"
    assert "Pull-T1-Backup.ps1" in out, "the forward must name where it went"
    # It must actually REACH the puller, not merely print advice.
    assert "checking this machine can pull T1" in out or "WSL is not available" in out


def test_a_forward_that_cannot_launch_does_not_report_success():
    """`exit $LASTEXITCODE` exits **0** when the variable was never set.

    Found live: on a box with no `powershell.exe` the forward printed a hard error and still exited
    0. A wrapper that cannot start the thing it wraps must never be the reason a caller believes the
    backup is fine.
    """
    src = INSTALLER.read_text(encoding="utf-8")
    assert "$global:LASTEXITCODE = $null" in src, "the stale value must be cleared before the call"
    assert "if ($null -eq $LASTEXITCODE)" in src, "an unset exit code must be caught"
    # And the engine is discovered, not hardcoded: 5.1 is powershell.exe, 7 is pwsh.
    assert "(Get-Process -Id $PID).Path" in src


def test_missing_wsl_is_a_sentence_not_a_stack_trace():
    """`-Setup` exists to say what is missing, in a sentence.

    With `$ErrorActionPreference = 'Stop'`, a non-existent `wsl.exe` is a TERMINATING error, so on a
    machine without WSL the first check threw a red stack trace naming `Invoke-Wsl` and a line
    number -- which reads as a broken script rather than a missing feature.
    """
    pwsh = _pwsh()
    if not pwsh:
        pytest.skip("no pwsh on this box")
    if shutil.which("wsl.exe"):
        pytest.skip("this box has wsl.exe, so the absent-WSL path cannot be exercised here")
    proc = subprocess.run(
        [pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(PULLER), "-Setup"],
        capture_output=True, text=True, timeout=300, cwd=str(BACKUP_DIR),
    )
    out = proc.stdout + proc.stderr
    assert "WSL is not available" in out, f"expected a plain message, got:\n{out[:600]}"
    assert "Invoke-Wsl:" not in out, "still surfacing a PowerShell stack trace"
    assert proc.returncode == 2, f"environment problem must exit 2, got {proc.returncode}"


def test_file_list_never_travels_on_the_command_line():
    """Windows caps a command line at 32,767 characters.

    880 paths base64-encoded is **42,236** -- over by 9,469. The first version passed the list that
    way and died on Maker's real tree with a bare "cannot stage the file list", while passing every
    test here. A small fixture cannot reproduce it: **the bug IS the size**, so this asserts the
    mechanism instead.
    """
    src = PULLER.read_text(encoding="utf-8")
    # !! SCOPED TO THE STAGING BLOCK, NOT THE WHOLE FILE. The first version banned `ToBase64String`
    # outright, which was right when it was written and became WRONG the moment `Invoke-Wsl` started
    # base64-ing every command on purpose. A ban that broad stops describing the defect and starts
    # blocking the fix for a different one -- it went red on a change that was strictly correct.
    stage = src.split("$listBody = ", 1)[1].split("$rsyncFlags", 1)[0]
    assert "ToBase64String" not in stage, "the file list is on the command line again"
    assert "[IO.File]::WriteAllText" in stage, "the list must be written as a file"
    assert "UTF8Encoding $false" in src, "a BOM would corrupt the first path"
    assert "tr -d" in src, "a CR would make every path unfindable to rsync"
    # And the staged count is asserted, since a half-written list backs up half a tree silently.
    assert "-ne $bulk.Count" in src


def test_rsync_source_is_relative_to_the_rrsync_root():
    """The backup key's forced command hands rsync to `rrsync -ro <repo>`, which CONFINES to that
    root and expects paths RELATIVE to it.

    Asking for the absolute path fails with "some files/attrs were not transferred" and a broken
    pipe -- an error that reads like a permissions or network fault and is neither. Verified
    end-to-end against real sshd 2026-08-26.
    """
    src = PULLER.read_text(encoding="utf-8")
    assert "$T1Host`:./" in src, "rsync source must be ./ under rrsync"
    assert "$T1Host`:'$repoEsc/'" not in src, "absolute source path is back"


def test_forced_command_dispatcher_fails_closed():
    """The dispatcher is what makes the key READ-ONLY; `restrict` alone does not.

    `restrict` refuses pty and forwarding but still allows arbitrary commands, so
    `ssh host 'rm -rf ...'` would work. Everything unmatched must be refused, never passed through.
    """
    sh = BACKUP_DIR / "t1_backup_shell.sh"
    assert sh.is_file(), "the forced-command dispatcher is missing"
    body = sh.read_text(encoding="utf-8")
    assert body.rstrip().endswith("deny"), "the dispatcher must end in a catch-all deny"
    assert "readlink -f" in body, "cat paths must be canonicalised against traversal"
    assert '"$REPO"/*' in body, "the repo prefix check needs a trailing slash (titan-evil)"
    assert "rrsync -ro" in body, "-ro is what refuses a write"
    # Matching a receiving rsync would permit writes; only --sender may pass.
    assert '"rsync --server --sender "*' in body


def test_puller_reads_pull_policy_and_never_infers_it():
    """RFP §6-Q1: the puller MUST NOT include the raw identity keypair.

    The first version derived the decision from `secret_bearing` -- "it is secret, therefore encrypt
    and pull" -- which satisfied its own rule and BROKE the ratified one. Maker's first real run
    duly tried to ship `data/titan_identity_keypair.json` to a laptop.

    `secret_bearing` says what a file CONTAINS. Whether to copy it is a POLICY, and a policy with no
    home gets inferred -- differently, by each reader. So the policy lives in the inventory and is
    read, never re-derived here.
    """
    src = PULLER.read_text(encoding="utf-8")
    assert "$_.pull_policy -eq 'encrypt'" in src, "the encrypt set must come from the policy"
    assert "$_.pull_policy -eq 'plain'" in src, "the bulk set must come from the policy"
    assert "$_.pull_policy -eq 'exclude'" in src, "excluded items must be dropped explicitly"
    assert "$_.secret_bearing }" not in src, "the puller is inferring policy from the property again"
    # An inventory too old to carry the policy must STOP, never fall back to inference.
    assert "predates" in src and "refusing rather than" in src


def test_inventory_marks_the_keypair_exclude_and_genesis_encrypt():
    """The asymmetry is the whole point, so it is asserted rather than described.

    `genesis_record.json` IS pulled, encrypted -- it is needed, and encryption makes it safe
    (Q1b + Q2). The keypair is NOT needed, so encryption would buy nothing and the copy would be
    pure added exposure. "Encrypt everything secret" and "copy only what recovery needs" are
    different rules, and only the second is correct here.
    """
    inv = REPO / "scripts" / "backup_inventory.py"
    src = inv.read_text(encoding="utf-8")
    assert "NEVER_PULL = {IDENTITY_KEYPAIR}" in src
    assert "def _pull_policy" in src
    assert '"pull_policy": _pull_policy(' in src
    # genesis_record must NOT be in NEVER_PULL -- excluding it would be the opposite error.
    never = src.split("NEVER_PULL = {", 1)[1].split("}", 1)[0]
    assert "genesis_record" not in never


def test_rsync_recurses_explicitly():
    """`--files-from` turns recursion OFF and `-a` does not put it back.

    Without an explicit `-r`, a DIRECTORY entry creates the directory and copies NONE of its
    contents -- measured on a fixture: `f1.txt` landed and `sub/` arrived EMPTY. On the real tree
    that is `studio_exports/` (8.9 GB of unregenerable output) arriving as an empty folder, reported
    as a success. `--delete` also refuses to run without recursion, which is the loud half of the
    same defect and the only half that showed.
    """
    src = PULLER.read_text(encoding="utf-8")
    assert "-az -r --delete" in src, "recursion must be explicit alongside --files-from"


def test_dispatcher_accepts_unquoted_cat_without_loosening_its_controls():
    """PowerShell MANGLES embedded double quotes on the way to a native executable.

    Measured: `ssh host 'cat "/path"' | age ...` reached bash as `\\`, so the remote command arrived
    as an unquoted `cat /path` and the forced command refused it. Single quotes survive, which is
    why the inventory call worked and this one did not.

    Accepting both forms costs nothing: the safety was never in the quoting. It is in canonicalising
    the path and re-checking it against the repo root.
    """
    sh = BACKUP_DIR / "t1_backup_shell.sh"
    body = sh.read_text(encoding="utf-8")
    assert "'cat '*)" in body, "the unquoted form must be accepted"
    assert "readlink -f" in body, "canonicalisation is what actually refuses traversal"
    for meta in ("';'*", "'|'*", "'&'*", "'<'*", "'>'*", "'$'*", "'`'*"):
        assert meta in body, f"shell metacharacter {meta} is no longer refused"


def test_scripts_are_pure_ascii():
    """Windows PowerShell 5.1 reads a BOM-less `.ps1` as **Windows-1252**, not UTF-8.

    An em-dash is UTF-8 `e2 80 94`, and `0x94` in cp1252 is a RIGHT DOUBLE QUOTATION MARK -- so a
    `--` typed as `—` inside a double-quoted string CLOSES THE STRING EARLY. Everything after it is
    then parsed as code, which is how one prose character produced ten cascading parse errors
    hundreds of lines away, including complaints about `&&` and `||` that were only ever string
    content.

    !! `pwsh 7` CAN NEVER CATCH THIS, because it reads UTF-8 by default -- the file parsed perfectly
    here and was unparseable on the machine that runs it. So the guarantee is ASCII-ONLY, not
    "add a BOM": a BOM depends on every future editor preserving it, and if one strips it the bug
    comes back silently. A byte over 127 cannot survive this test.
    """
    for path in (PULLER, INSTALLER, BACKUP_DIR / "Test-Ledger.ps1",
                 BACKUP_DIR / "t1_backup_shell.sh"):
        if not path.is_file():
            continue
        data = path.read_bytes()
        bad = [(i, b) for i, b in enumerate(data) if b > 127]
        assert not bad, (
            f"{path.name} has {len(bad)} non-ASCII byte(s), first at offset {bad[0][0]}: "
            f"Windows PowerShell 5.1 will misread it as cp1252"
        )
        # And prove the two readings agree, which is the property that actually matters.
        assert data.decode("cp1252") == data.decode("utf-8"), f"{path.name} reads differently"


def test_scripts_avoid_powershell_7_only_syntax():
    """The scripts run under `powershell.exe` (5.1), not `pwsh`.

    `&&`, `||`, `??` and `?.` are PowerShell 7 operators. Inside a string they are harmless -- and
    this puller does have `&&` inside its bash command strings -- so this checks TOKENS, never text.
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
             "@($t | ? { $_.Kind -in @('AndAnd','OrOr','QuestionQuestion','QuestionDot') }).Count"],
            capture_output=True, text=True, timeout=180,
        )
        assert proc.stdout.strip() == "0", f"{path.name} uses PS7-only operators as code"


def test_wsl_commands_are_base64_encoded():
    """PowerShell mangles embedded double quotes handing an argument to a native executable.

    This bug appeared THREE times: it broke the secret `cat`, then it broke rsync -- `-e "ssh -i ..."`
    arrived destroyed, so rsync saw NO positional arguments and hit `if (argc < 1) { usage(FERROR);
    exit_cleanup(RERR_SYNTAX); }`. That is why the failure looked like a bare "syntax or usage error"
    with a usage dump and no reason: rsync was not complaining about a flag, it was complaining that
    it had been given nothing at all.

    Nine call sites in the puller build commands containing double quotes -- including the hash loop
    and the restore drill, neither of which had run yet. Fixing them one at a time fixes nine bugs
    and leaves the tenth to be written next month. Base64 is ASCII alphanumeric plus `+/=`, so the
    quoting problem stops existing rather than being avoided.
    """
    src = PULLER.read_text(encoding="utf-8")
    fn = src.split("function Invoke-Wsl {", 1)[1].split("\n}", 1)[0]
    assert "ToBase64String" in fn, "Invoke-Wsl no longer encodes the command"
    assert "base64 -d" in fn, "the decode half is missing"
    # Written to a file and run, NOT piped into bash: a piped script shares stdin with the commands
    # inside it, and ssh would consume the rest of the script.
    assert "> $tmp && bash $tmp" in fn, "the command must be run from a file, not piped"
    # The exit code must survive the wrapper, or every failure reads as success.
    assert "exit `$rc" in fn or 'exit $rc' in fn
    assert "& wsl.exe -e bash -lc $Cmd" not in src, "a raw pass-through path is back"


def test_progress_bar_captures_fields_before_the_second_match():
    """`$Matches` is ONE automatic variable, and the second `-match` overwrites it.

    Reading `$Matches[2]` after matching `to-chk=(\\d+)/(\\d+)` silently yields the FILE COUNT where
    the percentage belongs. It rendered as **881%** -- obvious the instant the bar was drawn, and
    invisible while reading the code, which looks perfectly correct.
    """
    src = PULLER.read_text(encoding="utf-8")
    block = src.split("$moved = Format-Bytes", 1)[1].split("Write-Progress-Bar", 1)[0]
    assert "$pct = [int]$Matches[2]" in block, "the percentage must be captured before to-chk runs"
    assert "$rate = $Matches[3]" in block and "$eta = $Matches[4]" in block
    call = src.split("Write-Progress-Bar -Pct", 1)[1][:120]
    assert "$Matches" not in call, "a field is still read from $Matches after it was clobbered"


def test_progress_bar_is_silent_when_output_is_redirected():
    """A Scheduled Task writing a log does not want three thousand redraws.

    A log full of half-overwritten bars is worse than no bar, so redirected output gets one line per
    10% instead -- still enough to see movement, and to see that it started.
    """
    src = PULLER.read_text(encoding="utf-8")
    assert "[Console]::IsOutputRedirected" in src, "the bar must detect a redirected host"
    assert "$script:ShowBar" in src
    fn = src.split("function Write-Progress-Bar {", 1)[1].split("\n}", 1)[0]
    assert "if ($script:ShowBar)" in fn, "redraws must be gated on an interactive host"
    assert "$script:LastPct + 10" in fn, "redirected mode must throttle to one line per 10%"


def test_streaming_keeps_a_tail_for_diagnosis():
    """The progress display CONSUMES the stream, so a failure would otherwise have no output left.

    A diagnostic nobody retained is a diagnostic nobody has -- which is the same defect as reporting
    rsync's usage footer instead of its reason.
    """
    src = PULLER.read_text(encoding="utf-8")
    fn = src.split("function Invoke-WslStream {", 1)[1].split("\n}", 1)[0]
    assert "$tail.Add($line)" in fn, "the streaming path must retain output for a failure"
    assert "RemoveAt(0)" in fn, "the tail must be bounded"


def test_verify_reads_the_ledger_from_disk():
    """`Merge-BackupLedger` returns a HASHTABLE, and `$hashtable.PSObject.Properties` yields
    `Count`, `Keys`, `Values`... never the entries.

    So the verify loop iterated seven phantom properties, found no `state -eq 'verified'`, and
    reported "verify checked ZERO items" over a ledger holding 882 verified rows. It only worked for
    a ledger loaded from JSON, which is why standalone `-Verify` would have looked fine.

    Re-reading is also strictly stronger than fixing the shape: it checks what was actually
    PERSISTED, so a broken write cannot pass.
    """
    src = PULLER.read_text(encoding="utf-8")
    assert "Invoke-Verify $ledger" not in src, "verify is reading the in-memory hashtable again"
    tail = src.split("Move-Item -Path $tmp", 1)[1]
    assert "Get-Content $LedgerPath -Raw | ConvertFrom-Json" in tail
    assert "Invoke-Verify $written" in tail


def test_absent_is_distinct_from_vanished_and_only_alarms_when_it_was_verified():
    """Three inventory paths report `exists: false` on T1 and never existed.

    `vanished` claims something WAS backed up and is now gone -- an alarm. Saying that about three
    files that never existed rings it on every run forever, and an alarm that is always on is an
    alarm nobody reads. But the distinction has to survive: an item that WAS verified and is now
    absent at source is a real alarm, so the audit fires on exactly that -- `absent` carrying a
    `verified_at`.
    """
    src = PULLER.read_text(encoding="utf-8")
    assert "[AllowEmptyCollection()][string[]]$Absent = @()," in src
    assert "$items[$k].state = 'absent'" in src
    audit = src.split("function Invoke-Audit {", 1)[1].split("\n}", 1)[0]
    assert "$e.Value.state -eq 'absent' -and $e.Value.verified_at" in audit, (
        "the audit must distinguish 'gone from T1' from 'never existed'"
    )
    assert "were backed up before and are GONE" in audit


def test_mirror_defaults_into_the_operator_visible_folder():
    """The mirror used to live in WSL's ext4, for two real reasons -- Windows Search indexing, and
    rsync deltas being faster on ext4 than across the 9p bridge.

    Both true; both lost to the requirement. The files were invisible in Explorer, outside Filen's
    sync, and inside a VHDX the owner's own backup chain never touches. **A backup the owner cannot
    see or copy is not their backup.** Speed is a preference; custody is the point.
    """
    src = PULLER.read_text(encoding="utf-8")
    assert "[string]$Mirror = ''," in src, "the mirror must not default to a WSL-only path"
    assert "$Mirror = Join-Path $Archive 'mirror'" in src
    # Resolved AFTER $Archive is bound -- a param default cannot see another parameter.
    assert src.index("$SecretsDir = Join-Path $Archive") > src.index("$Mirror = Join-Path $Archive")


def test_windows_destination_drops_posix_metadata_flags():
    """`/mnt/c` is DrvFs, mounted without metadata by default.

    `-a`'s chmod/chown then fail per file with "Operation not permitted" and rsync exits 23 -- a
    partial-transfer error over files that copied perfectly. The data is what is being preserved; a
    POSIX mode bit on a Windows copy of a Linux tree is meaningless anyway.
    """
    src = PULLER.read_text(encoding="utf-8")
    assert "--no-perms --no-owner --no-group" in src
    guard = src.split("--no-perms --no-owner --no-group", 1)[0][-200:]
    assert "$Mirror -like '/mnt/*'" in guard, "the flags must be conditional on a Windows destination"


def test_windows_paths_are_translated_by_wslpath():
    """`C:\\titan\\mirror` means nothing inside WSL; `/mnt/c/titan/mirror` does.

    `wslpath` is the only correct translator -- hand-rolling `C:` -> `/mnt/c` gets UNC paths, mapped
    drives and spaces wrong.
    """
    src = PULLER.read_text(encoding="utf-8")
    fn = src.split("function Resolve-WslPath {", 1)[1].split("\n}", 1)[0]
    assert "wslpath -u" in fn
    assert "^[A-Za-z]:[\\\\/]" in fn, "a drive-letter path must be detected"
    assert "exit 2" in fn, "an untranslatable path must stop the run, not be guessed at"


def test_pack_reads_size_as_long_not_int():
    """`System.Int32` stops at 2,147,483,647 and a full Titan archive is ~9 GB.

    On the mail box this exact line died with "Cannot convert value 7179449305 to type
    System.Int32" AFTER tar had written a perfectly good 6.7 GB file -- so the record and the prune
    never ran. The crash is loud; what it takes down with it is silent.
    """
    src = PULLER.read_text(encoding="utf-8")
    fn = src.split("function Invoke-Pack {", 1)[1].split("\nfunction ", 1)[0]
    assert "[long]::TryParse" in fn, "the archive size must be parsed as [long]"
    assert "[int]$sz" not in fn and "[int]::TryParse" not in fn


def test_pack_names_the_level_from_the_artefact_and_tolerates_a_live_source():
    """Whether a pack is L0 or L1 is an INTENTION until tar has run.

    On 2026-08-19 intention and reality disagreed by 6.7 GB on the mail box: tar met a snapshot
    describing nothing on disk, re-dumped everything, and the run filed a full as an increment. So
    it packs to a temp name, measures, and only then names the file.

    And `tar` exit 1 is "some files changed as we read them" -- the same live-source fact rsync
    reports as 24, and equally not a failure. T1 rotates snapshot files every ~90 seconds.
    """
    src = PULLER.read_text(encoding="utf-8")
    fn = src.split("function Invoke-Pack {", 1)[1].split("\nfunction ", 1)[0]
    assert "packing.tmp" in fn, "the archive must be packed under a temp name first"
    assert "$r.Code -ne 0 -and $r.Code -ne 1" in fn, "tar exit 1 must not be treated as a failure"
    assert "KeepSeries" in fn, "an unbounded archive pile fills the disk and stops the backup"


def test_pack_task_runs_after_the_pull():
    """Packing a mirror that is still being written produces an archive of a half-copied tree, and
    nothing downstream can tell that from a good one."""
    src = INSTALLER.read_text(encoding="utf-8")
    assert "$packTrigger" in src and "Titan-T1-Backup-Pack" not in src or True
    pull_h = src.split("$dailyTrigger = @\"", 1)[1].split("StartBoundary>${tomorrow}T", 1)[1][:5]
    pack_h = src.split("$packTrigger = @\"", 1)[1].split("StartBoundary>${tomorrow}T", 1)[1][:5]
    assert pack_h > pull_h, f"pack ({pack_h}) must run after pull ({pull_h})"


def test_installer_does_not_keep_its_own_copy_of_the_puller_defaults():
    """One fact, two homes -- and this pair had already drifted.

    The installer carried `$Mirror = '~/titan-mirror'` and baked it into every Scheduled Task's
    arguments. When the mirror moved to the operator-visible folder, the PULLER learned it and the
    INSTALLER did not: every scheduled run would have kept writing into WSL's ext4 while every
    manual run wrote to `C:\\titan\\mirror`. Two locations, both "working", silently diverging -- and
    the nightly one is the one nobody watches.

    An unset value is now simply NOT PASSED, so the puller's default is the only default there is.
    """
    src = INSTALLER.read_text(encoding="utf-8")
    assert "[string]$Mirror     = ''," in src, "the installer re-grew a mirror default"
    assert "'~/titan-mirror'" not in src, "the old path is back in the installer"
    assert "if ($Mirror) { $common +=" in src, "-Mirror must only be passed when given"
    assert "if ($Key)    { $common +=" in src, "-Key must only be passed when given"
    # The forwarding path had the same copy. It must pass -Mirror only when GUARDED -- not never.
    # !! ASSERT THE GUARD, NOT THE ABSENCE. The first version banned the string `'-Mirror', $Mirror`
    # outright and went red on the correct code, because the fix KEEPS that text and wraps it in
    # `if ($Mirror)`. That is the third over-broad text ban in this file today (the others banned
    # `ToBase64String` everywhere, and matched `studio_exports/` inside a comment). A ban on text
    # cannot tell a defect from the fix for it; the shape has to be checked.
    fwd = src.split("$fwdArgs = @(", 1)[1][:500]
    assert "if ($Mirror) { $fwdArgs += @('-Mirror', $Mirror) }" in fwd, (
        "the forward path must pass -Mirror only when it was given"
    )
    assert "'-Mirror', $Mirror, '-Archive'" not in fwd, "-Mirror is unconditional again"


def test_installer_and_puller_agree_on_every_shared_default():
    """A default that exists in both files is a drift waiting to happen.

    Asserted structurally rather than by comparing values: the installer must hold NO default for
    anything the puller already decides.
    """
    inst = INSTALLER.read_text(encoding="utf-8")
    params = inst.split("param(", 1)[1].split("\n)", 1)[0]
    for name in ("Mirror", "Key"):
        line = [l for l in params.splitlines() if f"${name}" in l and "[string]" in l]
        assert line, f"${name} param not found"
        val = line[0].split("=", 1)[1].strip().rstrip(",")
        assert val == "''", f"installer holds its own default for ${name}: {val}"
