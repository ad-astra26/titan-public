"""One home for backup scratch directories — how they are made, and who cleans them up."""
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
    "titan_restore_test",     # restore-test scratch
)

DEFAULT_ORPHAN_AGE_S = 2 * 60 * 60


def scratch_prefix(kind: str, titan_id: str) -> str:
    """The one true prefix for a scratch dir."""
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
    """Remove this Titan's scratch dirs orphaned by a kill. Returns bytes reclaimed."""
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
