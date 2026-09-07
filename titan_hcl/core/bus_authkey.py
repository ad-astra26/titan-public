"""bus_authkey — HKDF-SHA256 derivation of the bus authkey from Titan's identity."""
from __future__ import annotations

import hashlib
import hmac

# ── Locked constants — change only with simultaneous Rust + parity test bump ─

BUS_AUTHKEY_SALT = b"titan-bus-v1"   # version-bumpable for rotation without identity touch
BUS_AUTHKEY_INFO = b"titan-bus"      # HKDF info — domain separation constant per
BUS_AUTHKEY_LEN = 32                 # 256-bit HMAC key (matches AUTH_TAG_SIZE in _frame)


# ── HKDF-SHA256 (RFC 5869) ─────────────────────────────────────────────────


def _hkdf_sha256_extract(salt: bytes, ikm: bytes) -> bytes:
    """HKDF-Extract: PRK = HMAC-SHA256(salt, IKM). Output is 32 bytes."""
    return hmac.new(salt, ikm, hashlib.sha256).digest()


def _hkdf_sha256_expand(prk: bytes, info: bytes, length: int) -> bytes:
    """HKDF-Expand: T(N) = HMAC-SHA256(PRK, T(N-1) || info || N)."""
    if length > 255 * 32:
        raise ValueError("HKDF-Expand length exceeds 255*HashLen")
    out = bytearray()
    t_prev = b""
    counter = 1
    while len(out) < length:
        t_prev = hmac.new(
            prk, t_prev + info + bytes([counter]), hashlib.sha256
        ).digest()
        out.extend(t_prev)
        counter += 1
    return bytes(out[:length])


# ── Public API ─────────────────────────────────────────────────────────────


def derive_bus_authkey(identity_secret_bytes: bytes) -> bytes:
    """Derive the bus HMAC authkey from Titan's identity secret via HKDF-SHA256."""
    if not isinstance(identity_secret_bytes, (bytes, bytearray)):
        raise TypeError(
            f"identity_secret_bytes must be bytes, got {type(identity_secret_bytes).__name__}"
        )
    if len(identity_secret_bytes) == 0:
        raise ValueError("identity_secret_bytes is empty — cannot derive authkey")
    prk = _hkdf_sha256_extract(salt=BUS_AUTHKEY_SALT, ikm=bytes(identity_secret_bytes))
    return _hkdf_sha256_expand(prk=prk, info=BUS_AUTHKEY_INFO, length=BUS_AUTHKEY_LEN)
