"""Procedural tool-call TX reader + chain content-hash reader."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)


# Match the consolidation_defaults pattern: read-only sqlite URI open.
_DEFAULT_INDEX_DB = "data/timechain/index.db"
# Default cap matches PLAN (mine_pass scans up to 5000 TXs per window).
_DEFAULT_ROW_CAP = 5000

# Default tool-call procedural fork name. Production sets this via
# the timechain fork_registry; the constant here is the fallback.
_PROCEDURAL_FORK_NAME = "procedural"

# Default chain payload directory (chain_<fork>.bin lives here).
_DEFAULT_CHAIN_DIR = "data/timechain"

_TOOL_CALL_INDEX_SQL = (
    "SELECT bi.block_hash, bi.fork_id, bi.block_height, bi.file_offset, "
    "bi.thought_type, bi.tags, bi.timestamp "
    "FROM block_index bi "
    "JOIN fork_registry fr ON bi.fork_id = fr.fork_id "
    "WHERE fr.fork_name = ? AND bi.timestamp > ? "
    "  AND bi.thought_type IN ('tool_call', 'tool_call_score') "
    "ORDER BY bi.timestamp DESC LIMIT ?"
)


def default_procedural_tool_call_reader(
    since_ts: float,
    limit: int = _DEFAULT_ROW_CAP,
    *,
    index_db_path: str = _DEFAULT_INDEX_DB,
    chain_dir: str = _DEFAULT_CHAIN_DIR,
    fork_name: str = _PROCEDURAL_FORK_NAME,
    overlay: bool = True,
) -> list[dict]:
    """Return tool-call TXs from the procedural fork since `since_ts`."""
    if not os.path.exists(index_db_path):
        return []
    try:
        conn = sqlite3.connect(
            f"file:{index_db_path}?mode=ro&immutable=0",
            uri=True, timeout=5.0,
        )
    except Exception as e:
        logger.warning("[procedural_tx_reader] index open failed: %s", e)
        return []
    try:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            _TOOL_CALL_INDEX_SQL,
            [fork_name, float(since_ts), int(limit)],
        )
        rows = list(cur.fetchall())
    except sqlite3.Error as e:
        logger.warning("[procedural_tx_reader] query failed: %s", e)
        return []
    finally:
        try:
            conn.close()
        except Exception:
            pass

    if not rows:
        return []

    from titan_hcl.synthesis.chain_reader import read_block_content_at
    from titan_hcl.logic.timechain_v2 import resolve_batch_summaries

    data_dir = Path(chain_dir).parent  # read_block_content_at takes the DATA dir
    out: list[dict] = []
    score_overlay: dict[str, str] = {}
    for r in rows:  # already ORDER BY timestamp DESC LIMIT in the SQL
        block_ts = float(r["timestamp"])
        try:
            content = read_block_content_at(
                data_dir, int(r["fork_id"]), int(r["file_offset"]))
        except Exception:
            continue
        if not isinstance(content, dict):
            continue
        try:
            summaries = resolve_batch_summaries(content)
        except Exception:
            # Pre-v2 / non-batch block: the content may itself be the per-TX
            # payload (legacy shape) — fall back to treating it as one TX.
            summaries = [content] if content.get("tool_id") else []
        for s in summaries or []:
            if not isinstance(s, dict):
                continue
            tags = list(s.get("tags") or [])
            stype = s.get("type") or s.get("thought_type") or "tool_call"
            if stype == "tool_call_score":
                # (AUDIT): a per-call llm scored_by patch — its tags
                # carry the verdict + the FULL parent tx (v2 sealing drops
                # content, so we read the TAGS). Overlaid below.
                parent = _parent_from_tags(tags)
                sb = _scored_by_from_tags(tags)
                if parent and sb:
                    score_overlay[parent] = sb
                continue
            if stype != "tool_call" and "tool_id" not in s:
                continue
            scored_by = _scored_by_from_tags(tags)
            tool_id = _tool_id_from_tags(tags) or s.get("tool_id", "")
            out.append({
                "tx_hash": s.get("hash") or s.get("tx_hash") or "",
                # Top-level scored_by + ts: the CoverageAnalyzer reads these
                # off the record root (oracle_coverage.analyze: tc.get("scored_by")).
                "scored_by": scored_by,
                "ts": block_ts,
                "content": {
                    "tool_id": tool_id,
                    "args": s.get("args", {}),
                    "success": s.get("success"),
                    "scored_by": scored_by,
                    "ts": block_ts,
                    "result_summary": s.get("result_summary", ""),
                },
                "tags": tags,
            })

    if overlay and score_overlay:
        for rec in out:
            if rec["scored_by"] in (None, ""):
                sb = score_overlay.get(rec["tx_hash"])
                if sb:
                    rec["scored_by"] = sb
                    rec["content"]["scored_by"] = sb

    return out[:limit]


def _scored_by_from_tags(tags: list) -> Optional[str]:
    """Extract the `scored_by` verdict from TX tags. `scored_by:none` → None (unscored); `scored_by:oracle`/`llm` →
    that value.
    """
    for t in tags:
        if isinstance(t, str) and t.startswith("scored_by:"):
            v = t.split(":", 1)[1]
            return None if v in ("none", "") else v
    return None


def _parent_from_tags(tags: list) -> str:
    """Extract the `parent:<full tx_hash>` tag written by a tool_call_score TX (AUDIT). Returns the full 64-hex
    parent tool_call tx, or '' if absent. The full hash (not a prefix) is the overlay join key so two calls
    sharing a short prefix never cross-contaminate scored_by.
    """
    for t in tags:
        if isinstance(t, str) and t.startswith("parent:"):
            return t.split(":", 1)[1]
    return ""


def _tool_id_from_tags(tags: list) -> str:
    for t in tags:
        if isinstance(t, str) and t.startswith("tool:"):
            return t.split(":", 1)[1]
    return ""


class ChainContentHashReader:
    """resolve a content hash → block dict (read-only)."""

    def __init__(self, *, chain_dir: str = _DEFAULT_CHAIN_DIR, fork_names: Optional[list] = None):
        self._chain_dir = chain_dir
        self._fork_names = fork_names or ["procedural", "declarative", "episodic",
                                            "meta", "conversation", "main"]
        # In-memory cache so repeated SkillVerifier passes on the same window
        # don't rescan chain_*.bin every time.
        self._cache: dict[str, Optional[dict]] = {}

    def read_tx_by_content_hash(self, h: str) -> Optional[dict]:
        """Return a dict with content_hash + fork + height fields, or None on miss."""
        if not h:
            return None
        if h in self._cache:
            return self._cache[h]
        try:
            from titan_hcl.synthesis.chain_reader import iter_block_contents
        except Exception:
            self._cache[h] = None
            return None
        try:
            import hashlib
        except Exception:
            return None

        for fork in self._fork_names:
            chain_path = Path(self._chain_dir) / f"chain_{fork}.bin"
            if not chain_path.exists():
                continue
            try:
                for height, thought_type, source, content in iter_block_contents(chain_path):
                    if not isinstance(content, dict):
                        continue
                    stored_hash = content.get("tx_hash") or content.get("content_hash")
                    if not stored_hash:
                        try:
                            canonical = json.dumps(
                                content, sort_keys=True, separators=(",", ":"),
                            ).encode()
                            stored_hash = hashlib.sha256(canonical).hexdigest()
                        except Exception:
                            continue
                    if stored_hash == h:
                        rec = {
                            "content_hash": stored_hash,
                            "fork": fork,
                            "height": height,
                            "thought_type": thought_type,
                        }
                        self._cache[h] = rec
                        return rec
            except Exception as e:
                logger.debug("[ChainContentHashReader] %s scan failed: %s", chain_path, e)
                continue

        self._cache[h] = None
        return None
