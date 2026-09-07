"""build_recall_reader — in-process read-only EngineRecall for the RECALL operator."""

from __future__ import annotations

import logging
import os
import sqlite3
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

__all__ = ["build_recall_reader"]


def build_recall_reader(
    *,
    data_dir: str,
    bridge_recall: Any,
    embedder: Optional[Callable[[str], list]] = None,
    faiss_reader: Optional[Any] = None,
    kuzu_reader: Optional[Any] = None,
    procedural_reader: Optional[Any] = None,
):
    """Construct a read-only `EngineRecall` for the cognitive_worker RECALL operator."""
    try:
        from titan_hcl.synthesis.recall import EngineRecall
        from titan_hcl.logic.timechain_v2 import RuleEvaluator
    except Exception as exc:
        logger.warning(
            "[recall_reader] import failed: %s — RECALL operator unavailable", exc,
        )
        return None

    if bridge_recall is None:
        logger.warning(
            "[recall_reader] bridge_recall is None — cannot build read-only "
            "EngineRecall (no activation source); caller falls back",
        )
        return None

    index_db_conn = None
    try:
        from titan_hcl.synthesis.ro_sqlite import ThreadLocalRoSqlite
        index_db_path = os.path.join(data_dir, "timechain", "index.db")
        if os.path.exists(index_db_path):
            index_db_conn = ThreadLocalRoSqlite(
                f"file:{index_db_path}?mode=ro", timeout=1.0)
        else:
            logger.info(
                "[recall_reader] index.db not present at %s — FORK_READ/"
                "CROSS_REF ops will be empty until it exists", index_db_path,
            )
    except Exception as exc:
        logger.warning("[recall_reader] index.db open failed: %s", exc)
        index_db_conn = None

    try:
        evaluator = RuleEvaluator(
            orchestrator=None,
            faiss_reader=faiss_reader,
            index_db=index_db_conn,
        )
        reader = EngineRecall(
            rule_evaluator=evaluator,
            activation_lookup=bridge_recall.activation_lookup,
            embedder=embedder,
            kuzu_reader=kuzu_reader,
            procedural_reader=procedural_reader,
        )
    except Exception as exc:
        logger.warning(
            "[recall_reader] EngineRecall construction failed: %s — caller "
            "falls back to legacy resolver", exc, exc_info=True,
        )
        return None

    logger.info(
        "[recall_reader] read-only EngineRecall built — index_db=%s faiss=%s kuzu=%s procedural=%s embedder=%s",
        "ro" if index_db_conn is not None else "missing",
        "attached" if faiss_reader is not None else "none",
        "attached" if kuzu_reader is not None else "none",
        "attached" if procedural_reader is not None else "none",
        "attached" if embedder is not None else "none",
    )
    return reader
