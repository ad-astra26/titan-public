"""EMOT-CGN Kin Protocol — Titan↔Titan emotion transmission."""
from __future__ import annotations

import logging
import time
from typing import Optional

logger = logging.getLogger(__name__)

KIN_EMOT_STATE_MSG_TYPE = "KIN_EMOT_STATE"

# MSL concept index — matches emot_bundle_protocol.MSL_CONCEPTS order.
MSL_IDX_I = 0
MSL_IDX_YOU = 1
MSL_IDX_ME = 2
MSL_IDX_WE = 3
MSL_IDX_YES = 4
MSL_IDX_NO = 5

# Relay cadence (seconds) — rate limit for outgoing KIN_EMOT_STATE emission.
# At 30s default, 2 emissions/min × 3 kin = 360/h traffic — well within
# daily-limit (48/day/kin = no issue). Tunable via config.
DEFAULT_EMIT_INTERVAL_S = 30.0

# Peer freshness window — stale KIN state gets ignored.
DEFAULT_PEER_FRESHNESS_S = 300.0


def build_kin_emot_state_payload(
    *,
    titan_src: str,
    region_id: int,
    region_signature: int,
    region_confidence: float,
    region_residence_s: float,
    regions_emerged: int,
    valence: float,
    arousal: float,
    novelty: float,
    legacy_idx: int,
    encoder_id: int,
    ts_ms: Optional[int] = None,
) -> dict:
    """Construct a KIN_EMOT_STATE payload. Defaults coerced defensively."""
    if ts_ms is None:
        ts_ms = int(time.time() * 1000)
    return {
        "titan_src": str(titan_src),
        "peer_ts_ms": int(ts_ms),
        "region_id": int(region_id),
        "region_signature": int(region_signature) & 0xFFFFFFFFFFFFFFFF,
        "region_confidence": float(max(0.0, min(1.0, region_confidence))),
        "region_residence_s": float(max(0.0, region_residence_s)),
        "regions_emerged": int(max(0, regions_emerged)),
        "valence": float(max(-1.0, min(1.0, valence))),
        "arousal": float(max(-1.0, min(1.0, arousal))),
        "novelty": float(max(0.0, min(1.0, novelty))),
        "legacy_idx": int(max(0, min(7, legacy_idx))),
        "encoder_id": int(encoder_id),
        "signature": "",  # reserved for future ed25519 sig
    }


def parse_kin_emot_state(
    payload: dict,
    expected_self_id: str = "",
    freshness_s: float = DEFAULT_PEER_FRESHNESS_S,
) -> Optional[dict]:
    """Validate + parse an incoming KIN_EMOT_STATE payload."""
    try:
        if not isinstance(payload, dict):
            return None
        titan_src = str(payload.get("titan_src", ""))
        if not titan_src:
            return None
        # Own-emission skip (bus dst="all" bounces back locally).
        if expected_self_id and titan_src == expected_self_id:
            return None
        peer_ts_ms = int(payload.get("peer_ts_ms", 0))
        if peer_ts_ms <= 0:
            return None
        age_s = (time.time() * 1000 - peer_ts_ms) / 1000.0
        if age_s > freshness_s:
            return None  # stale
        return {
            "titan_src": titan_src,
            "peer_ts_ms": peer_ts_ms,
            "age_s": age_s,
            "region_id": int(payload.get("region_id", -2)),
            "region_signature": int(
                payload.get("region_signature", 0)) & 0xFFFFFFFFFFFFFFFF,
            "region_confidence": float(payload.get("region_confidence", 0.0)),
            "region_residence_s": float(
                payload.get("region_residence_s", 0.0)),
            "regions_emerged": int(payload.get("regions_emerged", 0)),
            "valence": float(payload.get("valence", 0.0)),
            "arousal": float(payload.get("arousal", 0.0)),
            "novelty": float(payload.get("novelty", 0.5)),
            "legacy_idx": int(payload.get("legacy_idx", 0)),
            "encoder_id": int(payload.get("encoder_id", 0)),
        }
    except Exception as e:
        logger.debug("[KinEmotProtocol] parse failed: %s", e)
        return None


def compute_msl_activations(
    *,
    self_region_confidence: float,
    self_region_signature: int,
    self_valence: float,
    peer_state: Optional[dict] = None,
) -> list[float]:
    """Compute 6D MSL activations from self + optional peer state."""
    I = float(max(0.0, min(1.0, self_region_confidence)))
    v = float(max(-1.0, min(1.0, self_valence)))
    ME = float(abs(v))
    YES = float(max(0.0, min(1.0, 0.5 * (v + 1.0))))
    NO = float(max(0.0, min(1.0, 0.5 * (1.0 - v))))

    if peer_state is None:
        YOU = 0.0
        WE = 0.0
    else:
        peer_conf = float(peer_state.get("region_confidence", 0.0))
        YOU = float(max(0.0, min(1.0, peer_conf)))
        same_region = (
            peer_state.get("region_signature", 0) == self_region_signature
            and self_region_signature != 0
        )
        both_confident = I > 0.5 and peer_conf > 0.5
        WE = 1.0 if (same_region and both_confident) else 0.0

    return [I, YOU, ME, WE, YES, NO]
