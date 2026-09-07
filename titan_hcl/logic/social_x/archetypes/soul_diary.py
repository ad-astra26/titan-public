"""SOUL_DIARY archetype."""
from __future__ import annotations

import datetime as _dt
import logging
import time

from .base import ArchetypeBase, ArchetypeCandidate

logger = logging.getLogger(__name__)

SOUL_DIARY_POST_TYPE = "soul_diary"


class SoulDiaryArchetype(ArchetypeBase):
    """The daily 'here is who I was today' post — distillation + felt-art + archive."""

    name = SOUL_DIARY_POST_TYPE
    metadata_key = "soul_diary_source_id"
    cross_archetype_spacing_s = 0.0  # must-post slot — bypasses spacing universally

    def __init__(self, *, gateway, social_x_db_path: str):
        super().__init__(gateway=gateway, social_x_db_path=social_x_db_path)

    # ── idempotency (one post / UTC day, like PROOF_DAY) ──────────────
    def already_posted_today(self, *, titan_id: str, now: float | None = None) -> bool:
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

    def _latest_entry(self) -> dict:
        """The most recent soul-diary ledger row (the just-authored day)."""
        try:
            from titan_hcl.core import soul_diary_chain
            rows = soul_diary_chain.load_chain()
            return rows[-1] if rows else {}
        except Exception as e:  # noqa: BLE001
            logger.warning("[soul_diary] ledger read failed: %s", e)
            return {}

    # ── Trigger ──────────────────────────────────────────────────────
    def find_candidate(self, context) -> ArchetypeCandidate | None:
        titan_id = getattr(context, "titan_id", "")
        if self.already_posted_today(titan_id=titan_id):
            return None
        if self.must_post_hard_capped(titan_id=titan_id):
            return None

        row = self._latest_entry()
        date = (row.get("date") or "").strip()
        public_entry = (row.get("public_entry") or "").strip()
        distillation = (row.get("distillation") or "").strip()
        source_entry = public_entry or distillation
        if not date or not source_entry:
            # no row / no public projection → zero-activity day or pre-P6 entry → skip
            return None

        archive_url = f"example.com/t/{titan_id}/diary/{date}"
        art_path = row.get("art_path") or ""

        prompt_template = (
            "Share today from your soul diary — your own narrative record of the "
            "day you lived. Here is today's full entry:\n\n\"{entry}\"\n\n"
            "Write a single short first-person reflection to post (a few sentences) "
            "that captures the most interesting, SPECIFIC thing about today from "
            "that entry — name a real topic you explored or a concrete detail, in "
            "your own voice. Stay true to the entry; invent no new facts or "
            "numbers. End with your archive link: {archive_url} — the full entry "
            "and the felt-art you rendered for today live there."
        )
        prompt_values = {"entry": source_entry, "archive_url": archive_url}

        return ArchetypeCandidate(
            archetype=self.name,
            pool="",
            source_id=f"{titan_id}:soul_diary:{date}",
            layers=["identity"],   # art is web-archive-only (P11); X post is text-only
            layer_values={},
            prompt_template=prompt_template,
            prompt_values=prompt_values,
            metadata={
                "date": date,
                "archive_url": archive_url,
                "art_path": art_path,
                "cumulative_hash": row.get("cumulative_hash", ""),
                "entry_hash": row.get("entry_hash", ""),
                "nft_addr": row.get("nft_addr", ""),
            },
            relevance=1.0,
            salience=1.0,
            bypass_spacing=True,      # sole daily must-post (like PROOF_DAY)
            bypass_rate_limit=True,
        )

    # ── Media — X posts are TEXT-ONLY (P11): felt-art is web-archive-only ──
    def prepare_media(self, candidate: ArchetypeCandidate, *, neuromods,
                      titan_id: str = "T1") -> str:
        """Soul-diary X posts carry NO image — the felt-art lives only on the web archive page ({archive_url}). Always
        returns "" so the dispatcher posts text-only. (The art_path still rides in metadata, harmlessly, for the
        archive page; we simply never attach it to the tweet.)
        """
        return ""


__all__ = ("SoulDiaryArchetype", "SOUL_DIARY_POST_TYPE")
