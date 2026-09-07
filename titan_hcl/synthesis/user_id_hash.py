"""Per-Titan user_id hashing for conversation-fork TX tagging."""
from __future__ import annotations

import hashlib
import logging
import secrets
import threading
from typing import Optional
from titan_hcl.params import load_titan_params

logger = logging.getLogger(__name__)

_HASH_LEN_HEX = 16

# Tag literal prefix — arch normative.
_USER_TAG_PREFIX = "user:"

# Process-local cache of the salt bytes. First call resolves from
# secrets.toml or generates atomically; subsequent calls hit the cache.
# Reset via `clear_cache()` (tests / rotation).
_salt_cache: Optional[bytes] = None
_salt_lock = threading.Lock()


def _generate_salt() -> str:
    """Generate a fresh 32-byte salt as hex (64 chars). 32 bytes = 256 bits of entropy — far more than the 64-bit
    hash truncation needs. Persists at first call ever and remains constant for the Titan's lifetime.
    """
    return secrets.token_hex(32)


def get_user_id_hash_salt() -> bytes:
    """Return the per-Titan salt as bytes."""
    global _salt_cache
    if _salt_cache is not None:
        return _salt_cache

    with _salt_lock:
        # Double-check under lock — another thread may have populated.
        if _salt_cache is not None:
            return _salt_cache

        from titan_hcl.params import update_secret

        cfg = load_titan_params() or {}
        synth_section = cfg.get("synthesis") or {}
        salt_hex = synth_section.get("user_id_hash_salt", "")

        if not isinstance(salt_hex, str) or len(salt_hex) < 32:
            salt_hex = _generate_salt()
            ok = False
            try:
                ok = update_secret(
                    "synthesis", "user_id_hash_salt", salt_hex)
            except Exception as persist_err:
                logger.warning(
                    "[user_id_hash] update_secret raised %s: %s — "
                    "falling back to process-local salt (will regenerate "
                    "next restart, breaking bundle continuity)",
                    type(persist_err).__name__, persist_err)
            if not ok:
                logger.warning(
                    "[user_id_hash] failed to persist user_id_hash_salt "
                    "to ~/.titan/secrets.toml — using process-local salt "
                    "(will REGENERATE next restart, breaking bundle "
                    "continuity). Check tomli_w installed + secrets file "
                    "permissions.")
            else:
                logger.info(
                    "[user_id_hash] generated + persisted new per-Titan "
                    "user_id_hash_salt (32B hex) in "
                    "~/.titan/secrets.toml [synthesis]")

        try:
            _salt_cache = bytes.fromhex(salt_hex)
        except ValueError:
            logger.error(
                "[user_id_hash] secrets.toml [synthesis].user_id_hash_salt is "
                "CORRUPT (not valid hex) — NOT auto-rotating (that would orphan "
                "every prior user bundle). Using a non-persisted process-local "
                "salt this run; restore the real salt to recover continuity.")
            _salt_cache = hashlib.sha256(
                ("corrupt-salt-fallback:" + salt_hex).encode("utf-8")).digest()

        return _salt_cache


def hash_user_id(user_id: str) -> str:
    """Return the canonical `"user:<16-hex>"` tag value for a user_id."""
    if not user_id or user_id == "anonymous":
        return ""

    salt = get_user_id_hash_salt()
    h = hashlib.sha256()
    h.update(salt)
    h.update(b":")
    h.update(user_id.encode("utf-8", errors="replace"))
    digest_hex = h.hexdigest()[:_HASH_LEN_HEX]
    return f"{_USER_TAG_PREFIX}{digest_hex}"


def hash_user_id_raw(user_id: str) -> str:
    """Return ONLY the hex digest (no `user:` prefix) for use in content fields like `content.user_id_hash` per arch
    normative content shape. Empty user_id → empty string.
    """
    tag = hash_user_id(user_id)
    if not tag:
        return ""
    return tag[len(_USER_TAG_PREFIX):]


def clear_cache() -> None:
    """Clear the process-local salt cache. Called by tests + any future salt-rotation flow. Next call to
    `get_user_id_hash_salt()` re-reads from `~/.titan/secrets.toml`.
    """
    global _salt_cache
    with _salt_lock:
        _salt_cache = None


__all__ = [
    "hash_user_id",
    "hash_user_id_raw",
    "get_user_id_hash_salt",
    "clear_cache",
]
