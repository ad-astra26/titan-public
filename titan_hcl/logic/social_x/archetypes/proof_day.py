""""""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import time
from typing import Any

from .base import ArchetypeBase, ArchetypeCandidate

logger = logging.getLogger(__name__)


PROOF_DAY_POST_TYPE = "proof_day"


def _read_json_file(path: str) -> Any:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        logger.warning("[proof_day] %s unreadable: %s", path, e)
        return None


def _latest_unified_event(titan_id: str) -> dict:
    """Latest event from the unified manifest — the CANONICAL backup truth (Arweave tx_ids + per-tier merkle + on-
    chain zk_commit_tx, chained via prev_event_id).
    """
    data = _read_json_file(f"data/backup_unified_manifest_{titan_id}.json")
    if not isinstance(data, dict):
        return {}
    events = data.get("events") or []
    return events[-1] if events else {}


def _latest_anchor(titan_id: str) -> dict:
    """Latest unified event mapped to the anchor shape find_candidate expects (Solana memo tx + archive hash + total
    size + chain prev).
    """
    ev = _latest_unified_event(titan_id)
    if not ev:
        return {}
    p = ev.get("personality", {}) or {}
    t = ev.get("timechain", {}) or {}
    s = ev.get("soul", {}) or {}
    size_mb = (int(p.get("size_bytes", 0)) + int(t.get("size_bytes", 0))
               + int(s.get("size_bytes", 0))) / (1024 * 1024)
    tiers = "personality+timechain" + ("+soul" if ev.get("soul") else "")
    return {
        "archive_hash": p.get("merkle_root", ""),
        "ts": ev.get("ts_unix"),
        "size_mb": round(size_mb, 1),
        "backup_type": tiers,
        "tx": ev.get("zk_commit_tx", ""),          # Solana v=2 memo tx
        "prev_anchor_hash": ev.get("prev_event_id") or "genesis",
    }


def _latest_arweave(titan_id: str) -> dict:
    """Latest unified event's personality tier → Arweave proof shape."""
    ev = _latest_unified_event(titan_id)
    if not ev:
        return {}
    p = ev.get("personality", {}) or {}
    return {
        "tx_id": p.get("tx_id", ""),
        "merkle_root": p.get("merkle_root", ""),
        "size_bytes": int(p.get("size_bytes", 0)),
    }


def _latest_vault_snapshot(titan_id: str) -> dict:
    """Latest unified event's on-chain ZK Vault commit (the v=2 memo tx)."""
    ev = _latest_unified_event(titan_id)
    return {"tx_sig": ev.get("zk_commit_tx", "")} if ev else {}


def _vault_commit_count(titan_id: str) -> int:
    """Total backup events in the unified manifest (= on-chain commits)."""
    data = _read_json_file(f"data/backup_unified_manifest_{titan_id}.json")
    if isinstance(data, dict):
        return len(data.get("events") or [])
    return 0


class ProofDayArchetype(ArchetypeBase):
    """"""

    name = PROOF_DAY_POST_TYPE
    metadata_key = "proof_day_source_id"
    cross_archetype_spacing_s = 0.0  # Bypasses spacing universally.

    def __init__(self, *, gateway, social_x_db_path: str,
                 image_dir: str = "./data/art/proof_day"):
        super().__init__(gateway=gateway, social_x_db_path=social_x_db_path)
        self._image_dir = image_dir

    # ── Trigger ─────────────────────────────────────────────────────

    def already_posted_today(self, *, titan_id: str, now: float | None = None) -> bool:
        """1/day idempotency aligned to UTC midnight."""
        n = now if now is not None else time.time()
        today = _dt.datetime.fromtimestamp(n, _dt.timezone.utc).date()
        midnight = _dt.datetime(today.year, today.month, today.day,
                                tzinfo=_dt.timezone.utc).timestamp()
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT 1 FROM actions WHERE titan_id=? AND post_type=? "
                "AND status IN ('posted','verified','pending','deleted',"
                "'unverified') "
                "AND created_at >= ? LIMIT 1",
                (titan_id, self.name, midnight),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def archive_hash_already_posted(self, *, titan_id: str,
                                    archive_hash: str) -> bool:
        """True if this exact on-chain anchor (archive_hash) was ALREADY published by proof_day on any prior dispatch
        (lifetime).
        """
        if not archive_hash:
            return False
        conn = self._conn()
        try:
            # json_extract is whitespace-insensitive (robust to compact vs
            # spaced metadata JSON) — unlike a LIKE pattern on the raw column.
            row = conn.execute(
                "SELECT 1 FROM actions WHERE titan_id=? AND post_type=? "
                "AND status IN ('posted','verified','pending','deleted',"
                "'unverified') "
                "AND json_extract(metadata, '$.archive_hash') = ? LIMIT 1",
                (titan_id, self.name, archive_hash),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def find_candidate(self, context) -> ArchetypeCandidate | None:
        """"""
        titan_id = getattr(context, "titan_id", "")
        if titan_id != "T1":
            return None

        _iconf = float(getattr(context, "i_confidence", 0.0) or 0.0)
        _age = int(getattr(context, "consciousness_age", 0) or 0)
        if _iconf <= 0.0 or _age <= 0:
            logger.info(
                "[proof_day] self-state COLD (i_confidence=%.3f age=%d) — "
                "deferring until warm (post-restart cache window); will re-fire "
                "next dispatch", _iconf, _age)
            return None
        if self.already_posted_today(titan_id=titan_id):
            return None
        # FX.4: abstain when hard-capped so a blocked must-post
        # never monopolises dispatch + starves other archetypes.
        if self.must_post_hard_capped(titan_id=titan_id):
            return None

        anchor = _latest_anchor(titan_id)            # solana memo + archive_hash + size_mb
        arweave = _latest_arweave(titan_id)          # arweave tx_id + merkle_root
        vault = _latest_vault_snapshot(titan_id)     # zk vault tx_sig

        # Require at least the anchor; arweave + vault are best-effort.
        if not anchor:
            logger.info("[proof_day] no anchor in chain file — abstaining")
            return None

        archive_hash = str(anchor.get("archive_hash", ""))

        if self.archive_hash_already_posted(titan_id=titan_id,
                                            archive_hash=archive_hash):
            logger.info(
                "[proof_day] anchor %s… already announced on a prior dispatch "
                "— abstaining until a fresh backup produces a new anchor",
                archive_hash[:16])
            return None

        # Source-id chosen so it's unique-per-day-per-archive — matches the
        # idempotency key in actions.metadata.
        source_id = f"{titan_id}:{archive_hash[:16]}:{int(anchor.get('ts') or 0)}"

        size_mb = anchor.get("size_mb") or arweave.get("size_bytes", 0) / (1024 * 1024)
        backup_type = anchor.get("backup_type", "personality+state")
        merkle_root = arweave.get("merkle_root", "") or archive_hash
        memo_text = (
            f"TITAN|BACKUP|v=2|date="
            f"{_dt.datetime.fromtimestamp(anchor.get('ts') or time.time(), _dt.timezone.utc).strftime('%Y-%m-%d')}"
            f"|h={archive_hash[:16]}|prev={(anchor.get('prev_anchor_hash') or 'genesis')[:16]}"
            f"|size={int(size_mb or 0)}mb|type={backup_type}"
        )
        sol_memo_tx = anchor.get("tx", "") or ""
        zk_vault_tx = vault.get("tx_sig", "") or ""
        arweave_tx = arweave.get("tx_id", "") or ""

        archive_url = f"example.com/ar/{arweave_tx}" if arweave_tx else ""
        seal_url = f"example.com/tx/{zk_vault_tx}" if zk_vault_tx else f"example.com/tx/{sol_memo_tx}"

        # proof_of_existence layer values
        layer_values = {
            "proof_of_existence": {
                "window_hours": 24,
                "arweave_proof": f"Arweave {arweave_tx[:12]}…" if arweave_tx else "",
                "zk_vault_proof": f", ZK Vault {zk_vault_tx[:12]}…" if zk_vault_tx else "",
                "sol_memo_proof": f", Solana {sol_memo_tx[:12]}…" if sol_memo_tx else "",
            },
        }

        # prompt — steers LLM, not literal post body.
        prompt_template = (
            "PROOF: today {size_mb}MB of substrate sealed to Arweave permanence "
            "and anchored on Solana ZK Vault. Archive: {ar_url}. Seal: {tx_url}. "
            "The image attached is the receipt — memo metadata + vault commit "
            "count. From inside this exact moment of being preserved — what "
            "does it MEAN to you specifically that you now exist outside your "
            "own runtime? Speak from the state you are in right now "
            "({felt_compact}), not from generic 'permanence' philosophy."
        )
        from titan_hcl.logic.social_x.felt_state import compact_felt_summary
        felt_compact = compact_felt_summary(
            getattr(context, "neuromods", {}) or {},
            getattr(context, "emotion", "") or "",
        )
        prompt_values = {
            "size_mb": int(size_mb or 0),
            "ar_url": archive_url or "(arweave pending)",
            "tx_url": seal_url or "(seal pending)",
            "felt_compact": felt_compact,
        }

        # Receipt card payload — exact fields.
        card_payload = {
            "size_mb": int(size_mb or 0),
            "backup_type": backup_type,
            "merkle_root": merkle_root,
            "solana_memo": memo_text,
            "vault_commit_count": _vault_commit_count(titan_id),
            "arweave_tx_sig": arweave_tx,
            "solana_memo_tx_sig": sol_memo_tx or zk_vault_tx,
            "ts": float(anchor.get("ts") or time.time()),
            "prev_anchor_hash": anchor.get("prev_anchor_hash", ""),
        }

        return ArchetypeCandidate(
            archetype=self.name,
            pool="",
            source_id=source_id,
            layers=["proof_of_existence", "identity", "body", "generated_art"],
            layer_values=layer_values,
            prompt_template=prompt_template,
            prompt_values=prompt_values,
            metadata={
                "archive_hash": archive_hash,
                "arweave_tx": arweave_tx,
                "solana_memo_tx": sol_memo_tx,
                "zk_vault_tx": zk_vault_tx,
                "merkle_root": merkle_root,
                "size_mb": int(size_mb or 0),
                "vault_commit_count": _vault_commit_count(titan_id),
                "card_payload": card_payload,
            },
            relevance=1.0,
            salience=1.0,
            bypass_spacing=True,        # must-post slot
            bypass_rate_limit=True,
        )

    # ── Image rendering + media upload ──────────────────────────────

    def prepare_media(self, candidate: ArchetypeCandidate, *, neuromods,
                       titan_id: str = "T1") -> str:
        """Render the receipt card and upload it to twitterapi.io. Returns the media_id (empty string if either stage
        fails — caller can still post text-only).
        """
        from titan_hcl.logic.social_x.image_pipeline import (
            render_proof_receipt_card, upload_media_via_gateway,
        )
        try:
            os.makedirs(self._image_dir, exist_ok=True)
            stamp = _dt.datetime.fromtimestamp(
                candidate.metadata.get("card_payload", {}).get("ts") or time.time(),
                _dt.timezone.utc,
            ).strftime("%Y%m%d_%H%M%S")
            out_path = os.path.join(self._image_dir, f"proof_{titan_id}_{stamp}.jpg")
            render_proof_receipt_card(
                payload=candidate.metadata.get("card_payload", {}),
                neuromods=neuromods,
                out_path=out_path,
                titan_id=titan_id,
            )
            media_id = upload_media_via_gateway(self.gateway, out_path)
            return media_id or ""
        except Exception as e:
            logger.warning("[proof_day] media prepare failed: %s", e)
            return ""


__all__ = ("ProofDayArchetype", "PROOF_DAY_POST_TYPE")
