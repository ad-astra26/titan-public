"""utils/crypto.py Cryptographic Root of Trust for the Titan V2.0 Sovereign Stack."""
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)

# Buffer size for streaming file hashes (8 KB)
_HASH_CHUNK_SIZE = 8192

# Salt file stored alongside the encrypted keypair
_HW_SALT_FILE = "data/hw_salt.bin"


# ---------------------------------------------------------------------------
# State Hashing — Deterministic SHA-256 for on-chain anchoring
# ---------------------------------------------------------------------------
def generate_state_hash(data: Union[dict, bytes, str]) -> str:
    """Deterministic SHA-256 hash of the Titan's cognitive state."""
    if isinstance(data, dict):
        # Sorted keys for determinism across Python versions/runs
        raw = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
    elif isinstance(data, str):
        raw = data.encode("utf-8")
    else:
        raw = bytes(data)

    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# File Hashing — Streaming SHA-256 for large archives
# ---------------------------------------------------------------------------
def hash_file(file_path: Union[str, Path]) -> str:
    """Stream a file and return its SHA-256 hex digest."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(_HASH_CHUNK_SIZE), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def verify_file_integrity(file_path: Union[str, Path], expected_hash: str) -> bool:
    """Verify a file's SHA-256 hash against an expected value."""
    try:
        actual = hash_file(file_path)
        if actual == expected_hash:
            logger.debug("[Crypto] File integrity verified: %s", file_path)
            return True
        logger.warning(
            "[Crypto] File integrity FAILED for %s — expected %s, got %s",
            file_path, expected_hash[:16], actual[:16],
        )
        return False
    except FileNotFoundError:
        logger.error("[Crypto] File not found for integrity check: %s", file_path)
        return False


# ---------------------------------------------------------------------------
# Solana Message Signing — Unified keypair.sign_message wrapper
# ---------------------------------------------------------------------------
def sign_solana_payload(keypair, payload: str) -> str | None:
    """Sign an arbitrary message with a Solana Ed25519 keypair."""
    if keypair is None:
        logger.error("[Crypto] Cannot sign — no keypair provided.")
        return None

    try:
        sig = keypair.sign_message(payload.encode("utf-8"))
        return str(sig)
    except Exception as e:
        logger.error("[Crypto] Signing failed: %s", e)
        return None


# ---------------------------------------------------------------------------
# Shadow Drive Authentication — Standardized message format
# ---------------------------------------------------------------------------
def sign_shadow_drive_message(
    keypair, storage_account: str, filename: str,
) -> tuple[str, str] | None:
    """Construct and sign the exact message format required by GenesysGo Shadow Drive for file upload authentication."""
    if keypair is None:
        logger.error("[Crypto] Cannot sign Shadow Drive request — no keypair.")
        return None

    message = (
        f"Shadow Drive Signed Message:\n"
        f"Storage Account: {storage_account}\n"
        f"Upload file: {filename}"
    )

    sig_str = sign_solana_payload(keypair, message)
    if sig_str is None:
        return None

    try:
        signer = str(keypair.pubkey())
        return (sig_str, signer)
    except Exception as e:
        logger.error("[Crypto] Failed to get signer pubkey: %s", e)
        return None


# ---------------------------------------------------------------------------
# Maker Signature Verification — Ed25519 Divine Inspiration guard
# ---------------------------------------------------------------------------
def verify_maker_signature(
    message: str, signature: str, maker_pubkey_str: str,
) -> bool:
    """Verify that a Prime Directive update was signed by the Maker's Ed25519 key. Protects the Sovereign Soul from
    identity hijacking.
    """
    if not maker_pubkey_str:
        logger.warning("[Crypto] No maker pubkey provided — cannot verify.")
        return False

    try:
        from solders.pubkey import Pubkey
        from solders.signature import Signature

        pubkey = Pubkey.from_string(maker_pubkey_str)
        sig = Signature.from_string(signature)
        verified = sig.verify(pubkey, message.encode("utf-8"))

        if verified:
            logger.info("[Crypto] Maker signature verified.")
        else:
            logger.warning("[Crypto] Maker signature verification FAILED.")

        return verified

    except ImportError:
        logger.error("[Crypto] solders not installed — signature verification unavailable.")
        return False
    except Exception as e:
        logger.error("[Crypto] Signature verification error: %s", e)
        return False


# ---------------------------------------------------------------------------
# Hardware-Bound Encryption — Machine-specific key for "warm reboot" persistence
# ---------------------------------------------------------------------------
def get_hardware_fingerprint(salt_path: str = _HW_SALT_FILE) -> bytes:
    """Generate a composite hardware fingerprint unique to this machine."""
    components = []

    # Source 1: /etc/machine-id (Linux standard, stable across reboots)
    try:
        with open("/etc/machine-id", "r") as f:
            components.append(f.read().strip())
    except (FileNotFoundError, PermissionError):
        logger.debug("[Crypto] /etc/machine-id not available.")

    # Source 2: DMI product UUID (requires root on some systems)
    try:
        with open("/sys/class/dmi/id/product_uuid", "r") as f:
            components.append(f.read().strip())
    except (FileNotFoundError, PermissionError):
        logger.debug("[Crypto] DMI product UUID not available.")

    # Source 3: hostname
    import socket
    components.append(socket.gethostname())

    if not components:
        logger.warning(
            "[Crypto] No hardware identifiers found. "
            "Hardware-bound encryption will be weak on this platform."
        )
        components.append("fallback_no_hw_id")

    # Source 4: Local random salt (generated once, stored on disk)
    salt_path = Path(salt_path)
    if salt_path.exists():
        salt = salt_path.read_bytes()
    else:
        salt = os.urandom(32)
        salt_path.parent.mkdir(parents=True, exist_ok=True)
        salt_path.write_bytes(salt)
        logger.info("[Crypto] Generated new hardware salt at %s", salt_path)

    # Combine all sources into a single fingerprint
    combined = "|".join(components).encode("utf-8") + salt
    fingerprint = hashlib.pbkdf2_hmac(
        "sha256",
        combined,
        b"TITAN_HW_BIND_V2",
        iterations=100_000,
        dklen=32,
    )
    return fingerprint


def encrypt_for_machine(
    data: bytes, salt_path: str = _HW_SALT_FILE,
) -> bytes:
    """Encrypt data using a hardware-bound AES-256-GCM key."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    key = get_hardware_fingerprint(salt_path)
    nonce = os.urandom(12)

    aesgcm = AESGCM(key)
    ciphertext = aesgcm.encrypt(nonce, data, b"titan_hw_bound_v2.0")
    return nonce + ciphertext


def decrypt_for_machine(
    encrypted: bytes, salt_path: str = _HW_SALT_FILE,
) -> bytes:
    """Decrypt hardware-bound AES-256-GCM ciphertext."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if len(encrypted) < 28:  # 12 nonce + 16 tag minimum
        raise ValueError("Encrypted data too short — corrupted or not hardware-bound.")

    key = get_hardware_fingerprint(salt_path)
    nonce = encrypted[:12]
    ciphertext = encrypted[12:]

    aesgcm = AESGCM(key)
    return aesgcm.decrypt(nonce, ciphertext, b"titan_hw_bound_v2.0")
