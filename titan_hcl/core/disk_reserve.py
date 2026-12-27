""""""
from __future__ import annotations

import logging
import os
import shutil
from typing import Optional

logger = logging.getLogger(__name__)

_GB = 1024 ** 3

DEFAULT_RESERVE_BYTES = 5 * _GB

#: Never arm unless the filesystem would still hold this much free AFTER allocating. Arming is
#: the one thing here that CONSUMES space, so it must be the most conservative operation in the
#: module — a reserve that itself triggers the emergency is a bug with a straight face.
DEFAULT_MIN_FREE_AFTER_ARM = 3 * _GB


class DiskReserve:
    """A file whose only purpose is to be deleted at the right moment."""

    def __init__(
        self,
        path: str,
        size_bytes: int = DEFAULT_RESERVE_BYTES,
        min_free_after_arm: int = DEFAULT_MIN_FREE_AFTER_ARM,
    ):
        self._path = path
        self._size_bytes = int(size_bytes)
        self._min_free_after_arm = int(min_free_after_arm)

    @property
    def path(self) -> str:
        return self._path

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    # ------------------------------------------------------------------
    # Measurement — always ACTUAL blocks, never the requested size
    # ------------------------------------------------------------------
    def _blocks_bytes(self) -> int:
        """Bytes the filesystem has actually allocated to the reserve file."""
        try:
            st = os.stat(self._path)
        except (FileNotFoundError, NotADirectoryError):
            return 0
        except OSError as e:
            logger.warning("[DiskReserve] stat failed for %s: %s", self._path, e)
            return 0
        return int(st.st_blocks) * 512

    def is_armed(self) -> bool:
        """True when the reserve holds a materially useful number of real blocks."""
        return self._blocks_bytes() >= int(self._size_bytes * 0.9)

    # ------------------------------------------------------------------
    # Arm / release
    # ------------------------------------------------------------------
    def arm(self) -> bool:
        """Allocate the reserve. Returns True when it is armed on return."""
        if self.is_armed():
            logger.info(
                "[DiskReserve] already armed — %.2f GB reserved at %s (no allocation needed)",
                self._blocks_bytes() / _GB, self._path)
            return True

        # A partially-written or sparse leftover is removed first — otherwise its blocks count
        # toward free space in the check below and we would under-allocate.
        self.release(quiet=True)

        try:
            free = shutil.disk_usage(os.path.dirname(self._path) or "/").free
        except OSError as e:
            logger.warning("[DiskReserve] cannot stat filesystem for %s: %s", self._path, e)
            return False

        if free - self._size_bytes < self._min_free_after_arm:
            logger.warning(
                "[DiskReserve] NOT arming — %.2f GB free would leave %.2f GB after a %.2f GB "
                "reserve, under the %.2f GB floor. The disk is already too tight to reserve.",
                free / _GB, (free - self._size_bytes) / _GB,
                self._size_bytes / _GB, self._min_free_after_arm / _GB,
            )
            return False

        fd = None
        try:
            os.makedirs(os.path.dirname(self._path) or "/", exist_ok=True)
            fd = os.open(self._path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
            # posix_fallocate COMMITS blocks (or raises ENOSPC). This is the whole mechanic —
            # see the module docstring on why truncate/seek-write would be theatre.
            os.posix_fallocate(fd, 0, self._size_bytes)
        except OSError as e:
            logger.error(
                "[DiskReserve] arm failed (%s): %s — the reserve is NOT protecting this disk",
                self._path, e,
            )
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = None
            self.release(quiet=True)
            return False
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

        armed = self.is_armed()
        if armed:
            logger.info(
                "[DiskReserve] armed — %.2f GB reserved at %s",
                self._blocks_bytes() / _GB, self._path,
            )
        else:
            # Allocation reported success but the blocks are not there (sparse-mounted or
            # exotic fs). Say so loudly: a reserve believed-armed and actually empty is worse
            # than no reserve, because it removes the reason to act.
            logger.error(
                "[DiskReserve] arm reported success but only %.2f GB of blocks are allocated "
                "at %s — treating as NOT armed",
                self._blocks_bytes() / _GB, self._path,
            )
        return armed

    def release(self, quiet: bool = False) -> int:
        """Delete the reserve. Returns the bytes actually handed back to the filesystem."""
        freed = self._blocks_bytes()
        try:
            os.unlink(self._path)
        except FileNotFoundError:
            return 0
        except OSError as e:
            logger.error("[DiskReserve] release FAILED for %s: %s", self._path, e)
            return 0
        if not quiet:
            logger.error(
                "[DiskReserve] RELEASED — %.2f GB handed back to the filesystem from %s. "
                "This is an emergency measure: the disk is full and he is now running on "
                "borrowed space that will NOT be re-armed until it is healthy again.",
                freed / _GB, self._path,
            )
        return freed

    def snapshot(self) -> dict:
        """Reserve state for /health consumers — the observable that proves it is armed."""
        return {
            "path": self._path,
            "armed": self.is_armed(),
            "size_bytes": self._size_bytes,
            "allocated_bytes": self._blocks_bytes(),
        }
