"""One home for backup scratch directories — how they are made, and who cleans them up.

🚨 **Why this exists.** Backup builds its artefacts in `/tmp` scratch dirs of ~560 MB–900 MB
each. Every *clean* exit path releases them: `_ship_staged_event_v2` releases on halt, on missing
ArweaveStore, on manifest failure, and in a `finally` around the ship
(`BUG-BACKUP-RSS-FLAP-AND-TMP-STAGING-LEAK`, closed 2026-08-21/26).

**No `finally` runs on SIGKILL.** A guardian kill, an OOM, a power loss or a `kill -9` leaves the
directory behind with nothing in the product that will ever look at it again. Until now the only
thing that swept them was `scripts/titan_hygiene.sh` — an external cron. That is *compensation,
not ownership*: the process that creates a resource is the one that should reclaim its own
orphans, and a janitor living outside the component fails exactly when that component does.

🔑 **The trap this module is shaped to avoid.** `BUG-ORPHANED-TMP-DUCKDB-FILLS-THE-DISK-20260822`
was 8 GB of leaked temp files accumulating while a janitor ran daily and reclaimed 0 MB — because
the janitor held an **allowlist of names** and the leak had a name it did not know. *An
allowlist-shaped janitor only ever catches yesterday's leak.* So the prefixes are **not** written
down twice here: `new_scratch_dir()` is the only sanctioned way to create one and `sweep_orphans()`
derives what to sweep from the same tuple. A kind that can be created is, by construction, a kind
that gets swept — and `test_backup_scratch_sweep.py` fails if a new `mkdtemp` call site appears
outside this module.
"""
from __future__ import annotations

import glob
import logging
import os
import shutil
import tempfile
import time

logger = logging.getLogger(__name__)

#: Every per-Titan scratch kind. The SINGLE definition — creation and sweeping both read it, so
#: they cannot drift apart. Add a kind here and it is swept from the moment it can be created.
SCRATCH_KINDS: tuple[str, ...] = (
    "titan_backup_stage",     # staged unified build (backup.py, upload pipeline)
    "titan_backup_event",     # per-event upload scratch
    "titan_restore_test",     # §24.12 restore-test scratch
)

#: Nothing in flight is older than this. A backup cycle runs every ~2 h and each scratch is
#: consumed within minutes; the boot sweep additionally runs when this Titan has no backup in
#: flight at all. 2 h is therefore a wide margin that cannot touch a live build — the same
#: threshold `titan_hygiene.sh` rule 1b uses, deliberately, so the two agree.
DEFAULT_ORPHAN_AGE_S = 2 * 60 * 60


def scratch_prefix(kind: str, titan_id: str) -> str:
    """The one true prefix for a scratch dir. `titan_id` scoping is load-bearing: T2 and T3
    share a box, and a sweep that ignored it would delete a peer Titan's live build."""
    if kind not in SCRATCH_KINDS:
        raise ValueError(
            f"unknown scratch kind {kind!r} — add it to SCRATCH_KINDS so the sweeper "
            f"knows about it; a kind that can be created but not swept is a disk leak")
    return f"{kind}_{titan_id}_"


def new_scratch_dir(kind: str, titan_id: str) -> str:
    """Create a scratch dir. The ONLY sanctioned constructor — see the module docstring."""
    return tempfile.mkdtemp(prefix=scratch_prefix(kind, titan_id))


def sweep_orphans(titan_id: str, older_than_s: float = DEFAULT_ORPHAN_AGE_S,
                  root: str | None = None) -> int:
    """Remove this Titan's scratch dirs orphaned by a kill. Returns bytes reclaimed.

    Never raises: a cleanup that can crash its caller is worse than the leak it fixes.
    """
    root = root or tempfile.gettempdir()
    cutoff = time.time() - older_than_s
    reclaimed = 0
    for kind in SCRATCH_KINDS:
        pattern = os.path.join(root, scratch_prefix(kind, titan_id) + "*")
        for path in glob.glob(pattern):
            try:
                if not os.path.isdir(path):
                    continue
                if os.path.getmtime(path) >= cutoff:
                    continue          # possibly a live build — never touch it
                size = 0
                for dirpath, _dirnames, filenames in os.walk(path):
                    for fn in filenames:
                        try:
                            size += os.path.getsize(os.path.join(dirpath, fn))
                        except OSError:
                            pass
                shutil.rmtree(path, ignore_errors=True)
                if not os.path.exists(path):
                    reclaimed += size
                    logger.warning(
                        "[BackupScratch] reclaimed orphaned scratch %s (%.1f MB) — left by a "
                        "kill that ran no cleanup", path, size / (1024 * 1024))
            except OSError as e:
                logger.warning("[BackupScratch] sweep failed for %s: %s", path, e)
    return reclaimed
