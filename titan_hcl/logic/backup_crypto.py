"""Backup encryption primitives —."""

import base64
import json
import os
from typing import Tuple

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

MASTER_KEY_SALT = b"titan-backup-master-v1"
PER_BACKUP_KEY_INFO_PREFIX = b"backup/"

SEED_LEN = 32
KEY_LEN = 32
IV_LEN = 12
TAG_LEN = 16

ALGORITHM_ID = "AES-256-GCM"
KEY_ID_FORMAT = "hkdf:master:backup_{backup_id}:{backup_type}"


def derive_master_key(keypair_bytes: bytes, titan_pubkey: str) -> bytes:
    """HKDF-SHA256 from the Ed25519 seed (first 32B of the 64B keypair) bound to titan_pubkey."""
    if not isinstance(keypair_bytes, (bytes, bytearray)) or len(keypair_bytes) < SEED_LEN:
        raise ValueError(
            f"keypair_bytes must be ≥{SEED_LEN} bytes (got {len(keypair_bytes)})"
        )
    if not titan_pubkey:
        raise ValueError("titan_pubkey required for domain separation")

    seed = bytes(keypair_bytes[:SEED_LEN])
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=KEY_LEN,
        salt=MASTER_KEY_SALT,
        info=titan_pubkey.encode("utf-8"),
    )
    return hkdf.derive(seed)


def derive_backup_key(master_key: bytes, backup_id, backup_type: str) -> bytes:
    """Per-backup 32-byte key from master; unique per (backup_id, backup_type) pair."""
    if not isinstance(master_key, (bytes, bytearray)) or len(master_key) != KEY_LEN:
        raise ValueError(f"master_key must be {KEY_LEN} bytes")
    if backup_id is None or str(backup_id) == "":
        raise ValueError("backup_id required")
    if not backup_type:
        raise ValueError("backup_type required")

    info = PER_BACKUP_KEY_INFO_PREFIX + f"{backup_id}/{backup_type}".encode("utf-8")
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=KEY_LEN,
        salt=b"",
        info=info,
    )
    return hkdf.derive(bytes(master_key))


def key_id(backup_id, backup_type: str) -> str:
    """Stable string that goes into the manifest. Not a secret."""
    return KEY_ID_FORMAT.format(backup_id=backup_id, backup_type=backup_type)


def encrypt_tarball(plaintext: bytes, backup_key: bytes) -> Tuple[bytes, bytes, bytes]:
    """AES-256-GCM encrypt. Returns (ciphertext_with_tag, iv, tag)."""
    if not isinstance(backup_key, (bytes, bytearray)) or len(backup_key) != KEY_LEN:
        raise ValueError(f"backup_key must be {KEY_LEN} bytes")
    iv = os.urandom(IV_LEN)
    ct_and_tag = AESGCM(bytes(backup_key)).encrypt(iv, bytes(plaintext), None)
    tag = ct_and_tag[-TAG_LEN:]
    return ct_and_tag, iv, tag


def decrypt_tarball(ciphertext_with_tag: bytes, iv: bytes, backup_key: bytes) -> bytes:
    """Inverse of encrypt_tarball. Raises InvalidTag on auth failure (wrong key / tamper)."""
    if not isinstance(backup_key, (bytes, bytearray)) or len(backup_key) != KEY_LEN:
        raise ValueError(f"backup_key must be {KEY_LEN} bytes")
    if not isinstance(iv, (bytes, bytearray)) or len(iv) != IV_LEN:
        raise ValueError(f"iv must be {IV_LEN} bytes")
    return AESGCM(bytes(backup_key)).decrypt(bytes(iv), bytes(ciphertext_with_tag), None)



def component_backup_id(plaintext_tarball: bytes) -> str:
    """The per-component backup_id = sha256(plaintext)[:16] (== the memo arc[:16])."""
    import hashlib
    return hashlib.sha256(plaintext_tarball).hexdigest()[:16]


def encrypt_component_tarball(plaintext_tarball: bytes, master_key: bytes,
                              component: str) -> Tuple[bytes, str]:
    """Mode-B producer: encrypt one component tarball for the v=3 chain."""
    import base64
    backup_id = component_backup_id(plaintext_tarball)
    bkey = derive_backup_key(master_key, backup_id, component)
    ct_and_tag, iv, _tag = encrypt_tarball(plaintext_tarball, bkey)
    return ct_and_tag, base64.b64encode(iv).decode("ascii")


def decrypt_component_tarball(ciphertext_with_tag: bytes, iv_b64: str,
                              master_key: bytes, component: str, arc: str) -> bytes:
    """Mode-B restore inverse: decrypt a fetched ciphertext tarball."""
    import base64
    if not arc or len(arc) < 16:
        raise ValueError("arc fragment too short to derive backup_id")
    backup_id = arc[:16]
    bkey = derive_backup_key(master_key, backup_id, component)
    iv = base64.b64decode(iv_b64)
    return decrypt_tarball(ciphertext_with_tag, iv, bkey)


def decrypt_from_manifest(ciphertext_with_tag: bytes,
                            encryption_manifest: dict,
                            keypair_bytes: bytes,
                            titan_pubkey: str,
                            backup_type: str) -> bytes:
    """Restore-side one-shot: given raw bytes + manifest stanza + keypair, return plaintext. Handles legacy
    (algorithm="none") as passthrough.
    """
    algo = (encryption_manifest or {}).get("algorithm", "none")
    if algo == "none" or not encryption_manifest:
        return ciphertext_with_tag  # legacy: tarball was never encrypted

    if algo != ALGORITHM_ID:
        raise ValueError(f"Unsupported encryption algorithm: {algo}")

    import base64 as _b64
    iv = _b64.b64decode(encryption_manifest["iv_b64"])
    backup_id = encryption_manifest.get("backup_id")
    if not backup_id:
        raise ValueError("encryption manifest missing backup_id")

    master = derive_master_key(keypair_bytes, titan_pubkey)
    bkey = derive_backup_key(master, backup_id, backup_type)
    return decrypt_tarball(ciphertext_with_tag, iv, bkey)


def load_keypair_bytes(keypair_path: str) -> Tuple[bytes, str]:
    """Read the Titan Ed25519 keypair JSON. Returns (64-byte keypair, pubkey_b58)."""
    with open(keypair_path) as f:
        raw = json.load(f)
    if not isinstance(raw, list) or len(raw) < 64:
        raise ValueError(f"malformed keypair at {keypair_path}")
    kp_bytes = bytes(raw)
    try:
        from solders.keypair import Keypair as _KP
        pubkey = str(_KP.from_bytes(kp_bytes).pubkey())
    except Exception:
        pubkey = kp_bytes[32:64].hex()
    return kp_bytes, pubkey


class BackupLock:
    """Locks a backup before it leaves, and opens it again. Works from file to file in pieces, so a backup of any
    size needs only a few MB of memory.
    """
    CHUNK = 4 << 20

    def __init__(self, keypair_bytes: bytes, titan_pubkey: str) -> None:
        self.master = derive_master_key(keypair_bytes, titan_pubkey)

    @classmethod
    def from_key_file(cls, path: str) -> "BackupLock":
        """Raises when the key cannot be read: then there is no backup, instead of an open one."""
        return cls(*load_keypair_bytes(path))

    def lock_file(self, src: str, dst: str, component: str, sha256: str) -> str:
        """Write `src` encrypted to `dst`; `sha256` is the checksum of the open file. Returns the iv (base64)."""
        iv = os.urandom(IV_LEN)
        gcm = Cipher(algorithms.AES(derive_backup_key(self.master, sha256[:16], component)), modes.GCM(iv)).encryptor()
        with open(src, "rb") as f, open(dst, "wb") as out:
            while piece := f.read(self.CHUNK):
                out.write(gcm.update(piece))
            out.write(gcm.finalize() + gcm.tag)
        return base64.b64encode(iv).decode("ascii")

    def open_file(self, src: str, dst: str, component: str, arc: str, iv_b64: str) -> None:
        """Write the encrypted `src` open to `dst`; `arc` is the beginning of the open file's checksum. Raises, and
        leaves no `dst`, when one byte was changed or the key is another.
        """
        if not arc or len(arc) < 16:
            raise ValueError("arc is too short to find the key")
        left = os.path.getsize(src) - TAG_LEN
        if left < 0:
            raise ValueError("too short for an encrypted backup")
        gcm = Cipher(algorithms.AES(derive_backup_key(self.master, arc[:16], component)), modes.GCM(base64.b64decode(iv_b64))).decryptor()
        part = dst + ".unproven"                    # what comes out is only trusted after the last byte
        try:
            with open(src, "rb") as f, open(part, "wb") as out:
                while left:
                    piece = f.read(min(self.CHUNK, left))
                    if not piece:
                        raise ValueError("the encrypted backup ends too early")
                    left -= len(piece)
                    out.write(gcm.update(piece))
                gcm.finalize_with_tag(f.read(TAG_LEN))
            os.replace(part, dst)
        finally:
            if os.path.exists(part):
                os.unlink(part)
