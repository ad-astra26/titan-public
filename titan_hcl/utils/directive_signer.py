"""titan_hcl/utils/directive_signer.py — Prime Directive Signing & Verification."""
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Default paths
CONSTITUTION_PATH = "titan_constitution.md"
SIGNATURE_FILE = "data/titan_directives.sig"


class DirectiveTamperingError(Exception):
    """Raised when prime directives are compromised and unrecoverable."""
    pass


def compute_constitution_hash(constitution_path: str = CONSTITUTION_PATH) -> str:
    """Compute SHA256 hash of the constitution file. Microsecond operation."""
    text = Path(constitution_path).read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sign_directives(
    constitution_path: str = CONSTITUTION_PATH,
    signature_file: str = SIGNATURE_FILE,
    keypair_path: str = None,
    *,
    key: bytes = None,
) -> dict:
    """Fingerprint of the constitution, signed with his key (over the hex text of the fingerprint, kept as hex), into
    the signature file.
    """
    directive_hash = compute_constitution_hash(constitution_path)
    sig_data = {
        "hash": directive_hash,
        "constitution_path": os.path.basename(constitution_path),
        "signed_at": time.time(),
        "signed_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ed25519_signature": None,
    }
    if key is None and keypair_path and os.path.exists(keypair_path):
        with open(keypair_path) as f:
            key = bytes(json.load(f))
    if key is not None:
        from solders.keypair import Keypair
        signer = Keypair.from_bytes(key)
        sig_data.update(ed25519_signature=bytes(signer.sign_message(directive_hash.encode())).hex(), signer_pubkey=str(signer.pubkey()))
        logger.info("[DirectiveSigner] Constitution signed with Ed25519")

    # Write signature file atomically
    os.makedirs(os.path.dirname(signature_file) or ".", exist_ok=True)
    tmp_path = signature_file + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(sig_data, f, indent=2)
    os.replace(tmp_path, signature_file)

    logger.info("[DirectiveSigner] Constitution hash: %s...%s",
                directive_hash[:8], directive_hash[-8:])
    return sig_data


def verify_directives(
    constitution_path: str = CONSTITUTION_PATH,
    signature_file: str = SIGNATURE_FILE,
) -> bool:
    """Verify constitution hash matches stored signature. Microsecond operation."""
    try:
        if not os.path.exists(constitution_path):
            logger.error("[DirectiveSigner] Constitution file missing: %s", constitution_path)
            return False

        if not os.path.exists(signature_file):
            logger.warning("[DirectiveSigner] No signature file — constitution unsigned")
            return False

        current_hash = compute_constitution_hash(constitution_path)

        with open(signature_file) as f:
            sig_data = json.load(f)

        stored_hash = sig_data.get("hash", "")
        return current_hash == stored_hash

    except Exception as e:
        logger.error("[DirectiveSigner] Verification error: %s", e)
        return False


_PRIME_DIRECTIVES_CACHE: dict = {}


def get_prime_directives(
    constitution_path: str = CONSTITUTION_PATH,
    signature_file: str = SIGNATURE_FILE,
) -> list[str]:
    """Return the Prime Directives as a list of strings, read DIRECTLY from the signed constitution file — no bus-
    RPC.
    """
    try:
        if not (os.path.exists(constitution_path) and os.path.exists(signature_file)):
            return []
        current_hash = compute_constitution_hash(constitution_path)
        stored = get_stored_hash(signature_file)
        if not stored or current_hash != stored:
            # Integrity mismatch — never return forged directives.
            logger.error(
                "[DirectiveSigner] get_prime_directives: hash mismatch "
                "(constitution tampered or unsigned) — returning empty")
            return []
        cached = _PRIME_DIRECTIVES_CACHE.get(current_hash)
        if cached is not None:
            return cached
        text = Path(constitution_path).read_text(encoding="utf-8")
        directives: list[str] = []
        in_section = False
        for raw in text.splitlines():
            line = raw.strip()
            if line.startswith("## "):
                # Enter on the Prime Directives heading, exit on the next H2.
                in_section = line.lower().startswith("## prime directive")
                continue
            if not in_section:
                continue
            if line == "---":
                break  # section terminator
            if line.startswith(("* ", "- ")):
                directives.append(line[2:].strip())
        _PRIME_DIRECTIVES_CACHE[current_hash] = directives
        return directives
    except Exception as e:  # noqa: BLE001 — directives are best-effort on the hot path
        logger.error("[DirectiveSigner] get_prime_directives failed: %s", e)
        return []


def get_stored_hash(signature_file: str = SIGNATURE_FILE) -> Optional[str]:
    """Get the stored constitution hash without full verification."""
    try:
        if os.path.exists(signature_file):
            with open(signature_file) as f:
                return json.load(f).get("hash")
    except Exception:
        pass
    return None


def restore_from_arweave(genesis_nft_address: str = None, rpc_url: str = None) -> bool:
    """Restore constitution from Arweave permanent storage."""
    logger.critical(
        "[DirectiveSigner] Arweave restore requested (genesis=%s) — "
        "NOT YET IMPLEMENTED (requires M2 GenesisNFT)",
        genesis_nft_address)
    return False


def ensure_signed(
    constitution_path: str = CONSTITUTION_PATH,
    signature_file: str = SIGNATURE_FILE,
    keypair_path: str = None,
) -> dict:
    """Ensure constitution is signed. Sign if not yet signed or if hash changed."""
    if verify_directives(constitution_path, signature_file):
        with open(signature_file) as f:
            sig_data = json.load(f)
        if sig_data.get("ed25519_signature") or not (keypair_path and os.path.exists(keypair_path)):
            logger.info("[DirectiveSigner] Constitution verified (signed %s)",
                        sig_data.get("signed_at_iso", "?"))
            return sig_data

    # Not signed, hash changed, or only a fingerprint without his signature — (re)sign
    logger.info("[DirectiveSigner] Signing constitution...")
    return sign_directives(constitution_path, signature_file, keypair_path)
