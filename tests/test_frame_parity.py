"""Rust parity vectors for titan_hcl/core/_frame.py."""
from __future__ import annotations

import struct

from titan_hcl.core._frame import (
    AUTH_TAG_SIZE,
    CHALLENGE_SIZE,
    LENGTH_PREFIX_SIZE,
    MAX_FRAME_SIZE,
    compute_hmac,
)


# ── Locked constants (immutable; bump only with simultaneous Rust update) ──


def test_parity_constants_v1():
    """Wire protocol v1 constants. Rust impl MUST use these exact values."""
    assert CHALLENGE_SIZE == 32
    assert AUTH_TAG_SIZE == 32
    assert LENGTH_PREFIX_SIZE == 4
    assert MAX_FRAME_SIZE == 16777216  # 16 MB exactly


# ── HMAC-SHA256 fixed vectors ──────────────────────────────────────────────
# Generated with Python's hmac.new(key, msg, hashlib.sha256).digest().
# Verified against RFC 4231 Case 2 + custom Titan vectors.


def test_parity_hmac_rfc_test_case_2():
    """RFC 4231 Case 2 — HMAC-SHA256("Jefe", "what do ya want for nothing?")."""
    key = b"Jefe"
    msg = b"what do ya want for nothing?"
    expected = bytes.fromhex(
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    )
    assert compute_hmac(key, msg) == expected


def test_parity_hmac_rfc_test_case_1():
    """RFC 4231 Case 1 — HMAC-SHA256(0x0b * 20, "Hi There")."""
    key = bytes.fromhex("0b" * 20)
    msg = b"Hi There"
    expected = bytes.fromhex(
        "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
    )
    assert compute_hmac(key, msg) == expected


def test_parity_hmac_titan_zero_key_zero_challenge():
    """Edge case: 32-byte zero key + 32-byte zero challenge."""
    key = b"\x00" * 32
    challenge = b"\x00" * 32
    expected = bytes.fromhex(
        "33ad0a1c607ec03b09e6cd9893680ce210adf300aa1f2660e1b22e10f170f92a"
    )
    assert compute_hmac(key, challenge) == expected


def test_parity_hmac_titan_canonical():
    """A Titan-canonical vector — uses ASCII bytes that are easy to inspect."""
    key = b"titan-bus-authkey-vector-32bytes"  # 32 bytes
    challenge = b"abcdefghijklmnopqrstuvwxyz012345"  # 32 bytes
    assert len(key) == 32
    assert len(challenge) == 32
    digest = compute_hmac(key, challenge)
    expected = bytes.fromhex(
        "93de31ec6b7d38ee281759e50e47532536c8a806c173327c3f30d289a7dabe7a"
    )
    assert digest == expected
    assert len(digest) == AUTH_TAG_SIZE


# ── Length-prefix encoding fixed vectors ───────────────────────────────────
# Length prefix is 4-byte little-endian uint32. Rust impl uses
# u32::to_le_bytes() which produces identical bytes.


def test_parity_length_prefix_zero():
    """Empty frame — 4 zero bytes."""
    assert struct.pack("<I", 0) == b"\x00\x00\x00\x00"


def test_parity_length_prefix_one():
    assert struct.pack("<I", 1) == b"\x01\x00\x00\x00"


def test_parity_length_prefix_256():
    """256 = 0x100 — verifies multi-byte little-endian ordering."""
    assert struct.pack("<I", 256) == b"\x00\x01\x00\x00"


def test_parity_length_prefix_max():
    """MAX_FRAME_SIZE = 16 MB = 0x01000000 in little-endian."""
    assert struct.pack("<I", MAX_FRAME_SIZE) == b"\x00\x00\x00\x01"


# ── Documentation hint for implementer ─────────────────────────────


def test_parity_documentation_present():
    """Reminder for: this file documents the wire protocol."""
    # This test exists to surface the documentation in `pytest -v` output.
    assert True
