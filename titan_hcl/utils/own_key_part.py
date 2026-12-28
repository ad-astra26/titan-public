"""The part of the key that stays with him ("part 2"), in a locked file of its own."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

from titan_hcl.utils.crypto import decrypt_for_machine, encrypt_for_machine
from titan_hcl.utils.shamir import share_at

logger = logging.getLogger(__name__)

FILE = "own_key_part.enc"
OWN = 2                                     # his part is the second of the three
RECORD, OLD_FIELD = "genesis_record.json", "shard2_hex"


def _salt(data_dir: Path) -> str:
    return str(data_dir / "hw_salt.bin")


def _write(path: Path, data: bytes, mode: int) -> None:
    """All of it or nothing, and never readable by others in between."""
    new = path.with_name(path.name + ".new")
    new.unlink(missing_ok=True)
    fd = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(new, path)


def load_part(data_dir) -> Optional[bytes]:
    """His part, or None when there is none or this machine cannot open it."""
    path = Path(data_dir) / FILE
    if not path.exists():
        return None
    try:
        return decrypt_for_machine(path.read_bytes(), _salt(path.parent))
    except Exception as e:
        logger.warning("[OwnKeyPart] %s cannot be opened on this machine (%s)", path, type(e).__name__)
        return None


def save_part(data_dir, part: bytes, *, new_key: bool = False) -> Path:
    """Lock his part away and read it back. The part of another key is refused, or with `new_key` (a birth) put
    aside; never lost.
    """
    if len(part) != 65 or part[0] != OWN:
        raise ValueError("this is not the second part of a key")
    path = Path(data_dir) / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        have = load_part(data_dir)
        if have == part:
            return path
        if have is not None and not new_key:
            raise FileExistsError(f"{path} holds the part of another key")
        path.rename(path.with_name(f"{FILE}.before-{time.time_ns()}"))
    _write(path, encrypt_for_machine(part, _salt(path.parent)), 0o600)
    if load_part(data_dir) != part:
        raise RuntimeError(f"{path} was written but does not give the part back")
    return path


def part_from(key: bytes, other_part: bytes) -> bytes:
    """His part again, from the key and any other part of the same split."""
    return other_part if other_part[0] == OWN else share_at([b"\x00" + key, other_part], OWN)


def move_out_of_record(data_dir) -> bool:
    """True = moved."""
    record_path = Path(data_dir) / RECORD
    if not record_path.exists():
        return False
    record = json.loads(record_path.read_text())
    if OLD_FIELD not in record:
        return False
    part = bytes.fromhex(record.pop(OLD_FIELD) or "")
    if part:
        save_part(data_dir, part)
        if load_part(data_dir) != part:
            raise RuntimeError("his part could not be locked away; the birth record stays as it is")
    _write(record_path, json.dumps(record, indent=2).encode(), record_path.stat().st_mode & 0o777)
    return True


if __name__ == "__main__":                  # the installer runs it with his own Python: -m titan_hcl.utils.own_key_part <data folder>
    print("moved" if move_out_of_record(sys.argv[1]) else "nothing to move")
