"""_frame — Shared length-prefixed framing + HMAC primitives for Microkernel v2 IPC."""
from __future__ import annotations

import hashlib
import hmac
import socket
import struct

# ── Wire-protocol constants (locked; do not change without bumping protocol) ─

CHALLENGE_SIZE = 32         # bytes — server's random nonce per connection
AUTH_TAG_SIZE = 32          # bytes — HMAC-SHA256 output (constant by hash choice)
LENGTH_PREFIX_SIZE = 4      # bytes — uint32 little-endian frame length prefix
MAX_FRAME_SIZE = 16 * 1024 * 1024  # 16 MB hard ceiling per frame

# ── Framing ────────────────────────────────────────────────────────────────


def send_frame(sock: socket.socket, payload: bytes) -> None:
    """Send a length-prefixed frame in a single sendall (no torn-write)."""
    if len(payload) > MAX_FRAME_SIZE:
        raise ValueError(
            f"Frame {len(payload)}B exceeds MAX_FRAME_SIZE {MAX_FRAME_SIZE}B"
        )
    sock.sendall(struct.pack("<I", len(payload)) + payload)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly n bytes from sock; raises ConnectionError if peer closes early."""
    if n == 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError(
                f"Peer closed connection after {len(buf)}/{n} bytes"
            )
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock: socket.socket) -> bytes:
    """Read a length-prefixed frame. Returns the payload (length prefix stripped)."""
    prefix = recv_exact(sock, LENGTH_PREFIX_SIZE)
    n = struct.unpack("<I", prefix)[0]
    if n == 0:
        return b""
    if n > MAX_FRAME_SIZE:
        raise ValueError(
            f"Incoming frame {n}B exceeds MAX_FRAME_SIZE {MAX_FRAME_SIZE}B"
        )
    return recv_exact(sock, n)


# ── HMAC challenge-response ────────────────────────────────────────────────


def compute_hmac(authkey: bytes, challenge: bytes) -> bytes:
    """HMAC-SHA256 of challenge with shared authkey. Returns AUTH_TAG_SIZE bytes."""
    return hmac.new(authkey, challenge, hashlib.sha256).digest()


def constant_time_eq(a: bytes, b: bytes) -> bool:
    """Constant-time bytes equality — defensive against timing oracles in HMAC verify."""
    return hmac.compare_digest(a, b)


# ── Backwards-compat aliases ────────────────────────────────────────────────
# kernel_rpc.py historically used leading-underscore names. Aliases preserved
# so external imports (if any) continue to work; new code should use public names.

_send_frame = send_frame
_recv_exact = recv_exact
_recv_frame = recv_frame
_compute_hmac = compute_hmac
