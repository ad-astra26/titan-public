"""Per-shadow data directory isolation ( fix)."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def resolve_data_path(rel: str) -> str:
    """Resolve a 'data/...' relative path through TITAN_DATA_DIR env var."""
    base = os.environ.get("TITAN_DATA_DIR", "data")
    if rel.startswith("./"):  # "./data/foo.db" is the same path as "data/foo.db"
        rel = rel[2:]
    if rel.startswith("data/"):
        rel = rel[len("data/"):]
    elif rel == "data":
        return base
    return os.path.join(base, rel)


def shadow_data_dir_for_port(port: int, root: Path | str = ".") -> Path:
    """Canonical per-shadow data dir name. One per port avoids collisions across overlapping swap attempts."""
    return Path(root) / f"data_shadow_{int(port)}"


HARDLINK_BREAK_RECENCY_THRESHOLD_S = 300


def _break_db_hardlinks(dst: Path,
                         recency_threshold_s: int = HARDLINK_BREAK_RECENCY_THRESHOLD_S) -> int:
    """Replace recently-modified hardlinked top-level files in `dst` with real copies."""
    broken = 0
    cutoff = time.time() - recency_threshold_s
    for f in dst.iterdir():
        if not f.is_file():
            continue
        try:
            st = f.stat()
            if st.st_nlink <= 1:
                continue  # already a separate inode
            if st.st_mtime < cutoff:
                continue  # mtime too old — not concurrently written, safe to keep hardlinked
            tmp = f.with_suffix(f.suffix + ".unlink.tmp")
            shutil.copy2(f, tmp)
            os.replace(tmp, f)
            broken += 1
        except Exception as e:
            logger.warning(
                "[shadow_data_dir] failed to break hardlink for %s: %s — "
                "shadow may contend with old kernel on this file", f, e)
    return broken


def break_canonical_db_hardlinks(canonical: Path | str,
                                   recency_threshold_s: int = HARDLINK_BREAK_RECENCY_THRESHOLD_S) -> int:
    """Layer 3 — break leftover hardlinks on canonical data dir's SQLite/DuckDB DBs before a swap."""
    canonical = Path(canonical)
    if not canonical.exists():
        return 0
    broken = 0
    cutoff = time.time() - recency_threshold_s
    for f in canonical.iterdir():
        if not f.is_file():
            continue
        try:
            st = f.stat()
            if st.st_nlink <= 1:
                continue
            if st.st_mtime < cutoff:
                continue  # not concurrently written — safe to keep hardlinked
            tmp = f.with_suffix(f.suffix + ".unlink.tmp")
            shutil.copy2(f, tmp)
            os.replace(tmp, f)
            broken += 1
        except Exception as e:
            logger.warning(
                "[shadow_data_dir] Layer 3 hardlink-break failed for "
                "%s: %s — file remains link>1 (corruption surface "
                "until next successful break)", f, e)
    tc_index = canonical / "timechain" / "index.db"
    if tc_index.exists() and tc_index.is_file():
        try:
            st = tc_index.stat()
            if st.st_nlink > 1 and st.st_mtime >= cutoff:
                tmp = tc_index.with_suffix(".db.unlink.tmp")
                shutil.copy2(tc_index, tmp)
                os.replace(tmp, tc_index)
                broken += 1
        except Exception as e:
            logger.warning(
                "[shadow_data_dir] Layer 3 hardlink-break failed for "
                "timechain/index.db: %s", e)
    return broken


def copy_data_dir(src: Path | str, dst: Path | str,
                  use_reflink: bool = True) -> tuple[bool, str]:
    """Replicate src into dst as a per-shadow snapshot."""
    src = Path(src)
    dst = Path(dst)
    if not src.exists():
        return False, "src_missing"
    # If dst exists, refuse — caller should cleanup_shadow_dir first
    if dst.exists():
        return False, "dst_exists"

    dst.parent.mkdir(parents=True, exist_ok=True)

    src_arg = f"{src}/."

    def _try(extra_flags: list[str]) -> int:
        # Recreate dst fresh for each attempt — partial state from a
        # failed reflink would otherwise corrupt the next attempt.
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True, exist_ok=True)
        return subprocess.run(
            ["cp"] + extra_flags + ["-a", src_arg, str(dst)],
            capture_output=True,
        ).returncode

    if use_reflink:
        if _try(["--reflink=always"]) == 0:
            return True, "reflink"

    if _try(["-l"]) == 0:
        broken = _break_db_hardlinks(dst)
        if broken:
            logger.info(
                "[shadow_data_dir] broke %d SQLite/DuckDB hardlinks in %s "
                "(safety: shadow gets independent inodes for DB writers)",
                broken, dst)
        return True, "hardlink"

    # Last resort: real copy
    rc = subprocess.run(
        ["cp", "-a", src_arg, str(dst)], capture_output=True,
    )
    if rc.returncode == 0:
        return True, "copy"

    return False, f"all_methods_failed: {rc.stderr.decode()[:200]}"


def cleanup_shadow_dir(shadow_dir: Path | str) -> bool:
    """Remove a shadow dir + all its contents. Used on swap failure or after a successful canonical-swap (data →
    data.OLD; shadow → data).
    """
    p = Path(shadow_dir)
    if not p.exists():
        return True
    try:
        shutil.rmtree(p)
        return True
    except Exception as e:
        logger.warning("[shadow_data_dir] cleanup failed for %s: %s", p, e)
        return False


def swap_data_dirs(canonical: Path | str, shadow: Path | str) -> tuple[bool, str]:
    """After successful swap: rotate canonical → backup; shadow → canonical."""
    canonical = Path(canonical)
    shadow = Path(shadow)
    if not shadow.exists():
        return False, "shadow_dir_missing"

    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    backup = Path(f"{canonical}.OLD.{ts}")

    # Step 1: canonical → backup
    if canonical.exists():
        try:
            canonical.rename(backup)
        except Exception as e:
            return False, f"backup_rename_failed: {e}"

    # Step 2: shadow → canonical
    try:
        shadow.rename(canonical)
    except Exception as e:
        # Roll back step 1 if needed
        if backup.exists() and not canonical.exists():
            try:
                backup.rename(canonical)
            except Exception:
                pass
        return False, f"shadow_promotion_failed: {e}"

    return True, f"backup={backup}"


def cleanup_old_backups(canonical: Path | str, keep_count: int = 2) -> int:
    """Remove canonical.OLD.<ts> dirs beyond `keep_count` most-recent."""
    canonical = Path(canonical)
    parent = canonical.parent
    name = canonical.name
    candidates = sorted(parent.glob(f"{name}.OLD.*"), reverse=True)
    removed = 0
    for old in candidates[keep_count:]:
        if cleanup_shadow_dir(old):
            removed += 1
    return removed
