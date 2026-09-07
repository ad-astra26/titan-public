"""api/maker_presence_session.py —."""
from __future__ import annotations

import logging
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# A signing challenge is short-lived + single-use (replay-resistant): a captured
# signature is useless once its nonce is consumed or aged out.
NONCE_TTL_S: float = 120.0
# A minted verified-Maker marker is valid for one working session; the Maker
# re-signs after it lapses. Mirrors verify_maker_auth's "fresh proof" spirit at
# a session (not per-request) granularity so chat UX stays a single popup.
MARKER_TTL_S: float = 3600.0

# Hard caps so a flood of nonce/marker requests can't grow memory unbounded.
_MAX_NONCES = 256
_MAX_MARKERS = 256

# The nonce is prefixed so the wallet-signed payload is self-describing in the
# wallet UI ("Titan: verify Maker presence …") and can never collide with the
# "{ts}:{body}" proposal-sign payload verify_maker_auth consumes.
NONCE_PREFIX = "titan-maker-presence:"


@dataclass
class _Marker:
    expires_at: float


class VerifiedMakerSessions:
    """Per-process store of issued nonces + minted verified-Maker markers."""

    def __init__(self, *, nonce_ttl_s: float = NONCE_TTL_S,
                 marker_ttl_s: float = MARKER_TTL_S) -> None:
        self._nonce_ttl = float(nonce_ttl_s)
        self._marker_ttl = float(marker_ttl_s)
        self._lock = threading.Lock()
        # nonce -> (session_key, expires_at). Single-use: consumed on verify.
        self._nonces: dict[str, tuple[str, float]] = {}
        # session_key -> _Marker
        self._markers: dict[str, _Marker] = {}

    # ── housekeeping ────────────────────────────────────────────────────────
    def _gc(self, now: float) -> None:
        """Drop expired nonces/markers. Caller holds the lock."""
        if self._nonces:
            dead = [n for n, (_, exp) in self._nonces.items() if exp <= now]
            for n in dead:
                self._nonces.pop(n, None)
        if self._markers:
            dead_m = [k for k, m in self._markers.items() if m.expires_at <= now]
            for k in dead_m:
                self._markers.pop(k, None)
        # Bound memory even under a churn of distinct sessions/nonces.
        if len(self._nonces) > _MAX_NONCES:
            for n in sorted(self._nonces, key=lambda x: self._nonces[x][1])[
                    :len(self._nonces) - _MAX_NONCES]:
                self._nonces.pop(n, None)
        if len(self._markers) > _MAX_MARKERS:
            for k in sorted(self._markers,
                            key=lambda x: self._markers[x].expires_at)[
                    :len(self._markers) - _MAX_MARKERS]:
                self._markers.pop(k, None)

    # ── nonce issue ───────────────────────────────────────────────────────────
    def issue_nonce(self, session_key: str) -> str:
        """Mint a fresh single-use challenge bound to this Privy session. The caller signs the RETURNED string verbatim
        with the Maker wallet.
        """
        now = time.time()
        nonce = NONCE_PREFIX + secrets.token_urlsafe(24)
        with self._lock:
            self._gc(now)
            self._nonces[nonce] = (str(session_key), now + self._nonce_ttl)
        return nonce

    # ── verify + mint ─────────────────────────────────────────────────────────
    def verify_and_mint(self, session_key: str, nonce: str, signature: str,
                        maker_pubkey: str) -> bool:
        """Consume the nonce (single-use), verify the Ed25519 signature against `maker_pubkey`, and on success mint a
        verified-Maker marker for this session. Returns True iff a marker was minted. Honest-failure on every bad-
        input path (unknown/expired/mismatched nonce, bad signature) → no marker, no bond.
        """
        if not nonce or not signature or not maker_pubkey or not session_key:
            return False
        now = time.time()
        with self._lock:
            self._gc(now)
            entry = self._nonces.pop(nonce, None)   # single-use: pop on attempt
        if entry is None:
            return False
        bound_key, expires_at = entry
        if expires_at <= now or bound_key != str(session_key):
            return False
        try:
            from titan_hcl.utils.crypto import verify_maker_signature
            ok = verify_maker_signature(nonce, signature, str(maker_pubkey))
        except Exception as e:  # noqa: BLE001
            logger.warning("[MakerPresence] signature verify raised: %s", e)
            return False
        if not ok:
            logger.info("[MakerPresence] verify-presence signature REJECTED "
                        "(session=%s)", _redact(session_key))
            return False
        with self._lock:
            self._markers[str(session_key)] = _Marker(
                expires_at=now + self._marker_ttl)
        logger.info("[MakerPresence] verified-Maker marker minted "
                    "(session=%s ttl=%.0fs)", _redact(session_key),
                    self._marker_ttl)
        return True

    # ── read ──────────────────────────────────────────────────────────────────
    def is_verified(self, session_key: str) -> bool:
        """True iff this session holds an unexpired verified-Maker marker."""
        if not session_key:
            return False
        now = time.time()
        with self._lock:
            m = self._markers.get(str(session_key))
            if m is None:
                return False
            if m.expires_at <= now:
                self._markers.pop(str(session_key), None)
                return False
            return True


def emit_maker_presence(request, channel: str) -> None:
    """Fire MAKER_PRESENCE_VERIFIED{channel}."""
    bridge = getattr(getattr(request, "app", None), "state", None)
    bridge = getattr(bridge, "chat_bridge_bus", None) if bridge is not None else None
    if bridge is None or not hasattr(bridge, "emit"):
        return
    try:
        from titan_hcl import bus
        payload = {"channel": str(channel), "ts": time.time()}
        bridge.emit("synthesis", bus.MAKER_PRESENCE_VERIFIED, dict(payload))
        bridge.emit("emot_cgn", bus.MAKER_PRESENCE_VERIFIED, dict(payload))
    except Exception:  # noqa: BLE001
        logger.debug("[MakerPresence] emit failed", exc_info=True)


def session_key_from_claims(claims: Optional[dict]) -> str:
    """Derive a stable per-session key from Privy claims. Binds the marker to the Privy session (`sid` when present)
    under the user DID (`sub`) so a marker cannot leak across users/sessions. Empty when unauthenticated.
    """
    if not claims:
        return ""
    sub = str(claims.get("sub", "") or "")
    sid = str(claims.get("sid", "") or "")
    if not sub:
        return ""
    return f"{sub}|{sid}" if sid else sub


def _redact(session_key: str) -> str:
    s = str(session_key)
    return (s[:10] + "…") if len(s) > 12 else s
