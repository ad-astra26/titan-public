"""Full-ship encoder for FAISS indices + small JSONs."""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import shutil
import tempfile
import time
from typing import Optional

logger = logging.getLogger(__name__)


# Marker substring on every backup snapshot path. Recognized by the
# backup-scope skip-lists (titan_hcl/logic/backup.py: _tier_specs_from_paths
# IGNORE_SUFFIXES + _BACKUP_SKIP_PATTERNS) and by sweep_orphan_snapshots().
BKSNAP_MARKER = ".bksnap."
_SQLITE_SNAP_MARKER = ".snap."
_SCRATCH_DIRNAME = ".bksnap_scratch"


def _scratch_dir_for(current_path: str) -> str:
    """Resolve a same-filesystem scratch dir for `current_path`'s snapshot."""
    p = os.path.abspath(current_path)
    parts = p.split(os.sep)
    if "data" in parts:
        # last 'data' component is the data root for this path
        i = len(parts) - 1 - parts[::-1].index("data")
        data_root = os.sep.join(parts[: i + 1]) or os.sep
    else:
        data_root = os.path.dirname(os.path.dirname(p)) or os.path.dirname(p)
    scratch = os.path.join(data_root, _SCRATCH_DIRNAME)
    os.makedirs(scratch, exist_ok=True)
    return scratch


_COPY_SNAPSHOT_MAX_BYTES = 64 * 1024 * 1024  # 64 MB


def _should_copy_snapshot(current_path: str) -> bool:
    """True → use a real copy (separate inode, truncation-immune); False → hardlink (zero-copy). Copy the truncation-
    prone files: rotating text logs (.json/.jsonl, rewritten/truncated in place by live workers) and anything
    small enough that a copy is cheap.
    """
    if current_path.endswith((".json", ".jsonl")):
        return True
    try:
        return os.path.getsize(current_path) <= _COPY_SNAPSHOT_MAX_BYTES
    except OSError:
        return False


def _race_safe_snapshot(current_path: str) -> tuple[str, bool]:
    """Materialize a race-immune pointer to `current_path` bytes."""
    src_base = os.path.basename(current_path)
    scratch_dir = _scratch_dir_for(current_path)
    fd, snap_path = tempfile.mkstemp(
        prefix=f"{src_base}{BKSNAP_MARKER}", dir=scratch_dir)
    os.close(fd)
    os.unlink(snap_path)   # mkstemp leaves an empty file; remove before link

    if _should_copy_snapshot(current_path):
        try:
            shutil.copy2(current_path, snap_path)
            return snap_path, True
        except OSError as ce:
            logger.warning(
                "[full_ship] copy snapshot failed for %s: %s — falling back to "
                "hardlink (truncation-race window reopens)", current_path, ce)
            try:
                os.unlink(snap_path)
            except OSError:
                pass
            fd2, snap_path = tempfile.mkstemp(
                prefix=f"{src_base}{BKSNAP_MARKER}", dir=scratch_dir)
            os.close(fd2)
            os.unlink(snap_path)

    try:
        os.link(current_path, snap_path)
        return snap_path, True
    except OSError as e:
        if e.errno in (errno.EXDEV, errno.EOPNOTSUPP, errno.EPERM):
            # Hardlink unsupported on this fs / cross-device — fall back
            # to a streaming copy. Slower but still race-immune.
            try:
                shutil.copy2(current_path, snap_path)
                return snap_path, True
            except OSError as e2:
                logger.warning(
                    "[full_ship] hardlink+copy snapshot failed for %s: %s; "
                    "falling back to direct source path (race window open)",
                    current_path, e2)
                # best-effort cleanup of empty placeholder
                try:
                    os.unlink(snap_path)
                except OSError:
                    pass
                return current_path, False
        try:
            os.unlink(snap_path)
        except OSError:
            pass
        raise


def sweep_orphan_snapshots(data_root: str = "data",
                           max_age_s: float = 3600.0) -> int:
    """Remove leaked backup snapshots — from the out-of-tree scratch dir AND any stray in-tree LEGACY `.bksnap.`
    orphans. Best-effort; never raises.
    """
    removed = 0
    now = time.time()
    scratch = os.path.join(data_root, _SCRATCH_DIRNAME)
    # ── Pass 1: scratch dir (age-gated — never race an in-flight snapshot) ──
    try:
        if os.path.isdir(scratch):
            for name in os.listdir(scratch):
                if BKSNAP_MARKER not in name and _SQLITE_SNAP_MARKER not in name:
                    continue
                fp = os.path.join(scratch, name)
                try:
                    if now - os.path.getmtime(fp) < max_age_s:
                        continue
                    os.unlink(fp)
                    removed += 1
                except OSError:
                    pass
    except OSError:
        pass
    # ── Pass 2: in-tree legacy `.bksnap.` orphans (the never-reaped residue) ──
    try:
        for dirpath, dirnames, filenames in os.walk(data_root):
            # Prune the scratch dir (pass 1 owns it) + the orchestrator's active
            # drip dirs (live artifacts — not orphans).
            dirnames[:] = [d for d in dirnames
                           if d != _SCRATCH_DIRNAME
                           and not d.startswith(".orch_drip_")]
            for name in filenames:
                if BKSNAP_MARKER not in name:
                    continue
                try:
                    os.unlink(os.path.join(dirpath, name))
                    removed += 1
                except OSError:
                    pass
    except OSError:
        pass
    return removed


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_diff(current_path: str, baseline_path: Optional[str] = None,
                **opts) -> dict:
    """Encode full content (baseline_path is ignored — full-ship is by design)."""
    snap_path, owned = _race_safe_snapshot(current_path)
    try:
        size = os.path.getsize(snap_path)
        root = _sha256_file(snap_path)
    except Exception:
        if owned:
            try:
                os.unlink(snap_path)
            except OSError:
                pass
        raise
    return {
        "diff_mode": "full",
        "patch_path": snap_path,
        "patch_owned": owned,
        "patch_size_bytes": size,
        "merkle_root": root,
        "size_bytes": size,
        "encoder": "full_ship",
    }


def apply_diff(baseline_path: Optional[str], diff_dict: dict,
               output_path: str, verify_output: bool = True) -> None:
    """Write the full content + verify."""
    if diff_dict.get("diff_mode") != "full":
        raise ValueError(
            f"full_ship only supports diff_mode='full', got {diff_dict.get('diff_mode')!r}"
        )
    parent = os.path.dirname(output_path) or "."
    os.makedirs(parent, exist_ok=True)
    patch_path = diff_dict.get("patch_path")
    if patch_path is not None and os.path.exists(patch_path):
        # STREAMING path
        with open(patch_path, "rb") as src, open(output_path, "wb") as dst:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                dst.write(chunk)
    else:
        with open(output_path, "wb") as f:
            f.write(diff_dict["patch_bytes"])

    expected_size = diff_dict["size_bytes"]
    actual_size = os.path.getsize(output_path)
    if actual_size != expected_size:
        msg = (f"full_ship apply size mismatch: expected {expected_size}, "
               f"got {actual_size} at {output_path}")
        if verify_output:
            raise ValueError(msg)
        logger.warning("[full_ship] %s — proceeding: source tarball "
                       "on-chain-arc-verified; post-apply check advisory.", msg)
    actual_root = _sha256_file(output_path)
    if actual_root != diff_dict["merkle_root"]:
        msg = (f"full_ship apply merkle_root mismatch: expected "
               f"{diff_dict['merkle_root']}, got {actual_root} at {output_path}")
        if verify_output:
            raise ValueError(msg)
        logger.warning("[full_ship] %s — proceeding: source tarball "
                       "on-chain-arc-verified; post-apply check advisory.", msg)
