"""Kuzu Engram-spine schema bootstrap (Phase-B Concept→Engram migration)."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ── Schema definitions ──────────────────────────────────────────────

_NODE_TABLES: tuple[tuple[str, str], ...] = (
    (
        "Engram",
        "pk STRING, concept_id STRING, version INT64, name STRING, "
        "memory_type STRING, groundedness DOUBLE, anchor_tx STRING, "
        "created_at DOUBLE, "
        "created_epoch DOUBLE, "
        "axis_used DOUBLE, axis_verified DOUBLE, axis_felt DOUBLE, "
        "axis_fluent DOUBLE, domain_hint STRING, "
        "PRIMARY KEY(pk)",
    ),
    (
        "Production",
        "skill_id STRING, name STRING, utility_score DOUBLE, anchor_tx STRING, "
        "PRIMARY KEY(skill_id)",
    ),
    (
        "ActionChain",
        "chain_id STRING, shape STRING, success_count INT64, failure_count INT64, "
        "PRIMARY KEY(chain_id)",
    ),
    (
        "HypothesisFork",
        "fork_id STRING, root_anchor STRING, activation DOUBLE, status STRING, "
        "PRIMARY KEY(fork_id)",
    ),
    (
        "Self",
        "id STRING, created_at DOUBLE, PRIMARY KEY(id)",
    ),
    (
        "Learning",
        "id STRING, created_at DOUBLE, PRIMARY KEY(id)",
    ),
    (
        "Reasoning",
        "reasoning_id STRING, kind STRING, goal_class STRING, action STRING, "
        "oracle_id STRING, verdict STRING, anchor_tx STRING, created_at DOUBLE, "
        "idea_type STRING, "
        "source STRING, "
        "PRIMARY KEY(reasoning_id)",
    ),
    (
        "MakerAssessment",
        "reasoning_id STRING, score DOUBLE, scale STRING, reward DOUBLE, "
        "turn_summary STRING, created_at DOUBLE, PRIMARY KEY(reasoning_id)",
    ),
    (
        "Maker",
        "id STRING, created_at DOUBLE, PRIMARY KEY(id)",
    ),
    (
        "MakerFact",
        "fact_id STRING, category STRING, value STRING, provenance STRING, "
        "confidence DOUBLE, significance DOUBLE, research_urgency STRING, "
        "version INT64, superseded INT64, created_at DOUBLE, updated_at DOUBLE, "
        "anchor_tx STRING, PRIMARY KEY(fact_id)",
    ),
)

# Canonical id for the per-graph Self singleton (one Kuzu graph = one Titan).
SELF_NODE_ID = "self"
# Canonical id for the per-graph Learning singleton (one per Titan, under Self).
LEARNING_NODE_ID = "learning"
MAKER_NODE_ID = "maker"


# (rel_name, from_table, to_table). No properties on these rels in P4 — the
# spine relationship is identity-only; per-edge metadata (e.g. version-link
# context) lives on the Concept node row itself.
_REL_TABLES: tuple[tuple[str, str, str], ...] = (
    ("COMPOSED_FROM", "Engram", "Engram"),
    ("COMPOSED_INTO", "Engram", "Engram"),
    ("USES_SKILL", "Engram", "Production"),
    ("COMPILED_FROM", "Production", "ActionChain"),  # does NOT touch the spine node
    ("EXPLORES", "HypothesisFork", "Engram"),
    # SELF hub edges: his self-knowledge in one hop.
    ("SELF_HAS_ENGRAM", "Self", "Engram"),        # diary entries + self-about engrams
    ("SELF_HAS_SKILL", "Self", "Production"),     # what he can do (forward-compat)
    # Outer self-learning subtree (
    # v1.1): SELF → LEARNING → REASONING (macro ← leaves).
    ("SELF_HAS_LEARNING", "Self", "Learning"),
    ("LEARNING_HAS_REASONING", "Learning", "Reasoning"),
    ("REASONING_COMPOSED_FROM", "Reasoning", "Reasoning"),  # macro ← its leaf records
    # the Maker↔Titan bond: Maker ratings graphed under Self.
    ("SELF_HAS_MAKER_ASSESSMENT", "Self", "MakerAssessment"),
    # the model-of-the-Maker subtree
    # SELF → MAKER → MAKER_FACT (emergent fact↔fact links, populated).
    ("SELF_HAS_MAKER", "Self", "Maker"),
    ("MAKER_HAS_FACT", "Maker", "MakerFact"),
    ("MAKER_FACT_RELATES", "MakerFact", "MakerFact"),
)

# The 4 rel tables that reference the spine node (Concept→Engram migration must
# drop+recreate these; COMPILED_FROM is untouched — Production→ActionChain).
_SPINE_REL_TABLES: tuple[tuple[str, str, str], ...] = (
    ("COMPOSED_FROM", "Engram", "Engram"),
    ("COMPOSED_INTO", "Engram", "Engram"),
    ("USES_SKILL", "Engram", "Production"),
    ("EXPLORES", "HypothesisFork", "Engram"),
)


# ── Probes (Kuzu CALL TABLE_INFO / CALL SHOW_TABLES) ─────────────────

def _table_exists(conn, table_name: str) -> bool:
    """Return True if a Kuzu node/rel table of this name exists."""
    try:
        qr = conn.execute("CALL SHOW_TABLES() RETURN *")
        while qr.has_next():
            row = qr.get_next()
            # SHOW_TABLES row shape varies by version; name is the first or
            # second column. Compare against both for portability.
            if not row:
                continue
            if (len(row) >= 1 and row[0] == table_name) or (
                len(row) >= 2 and row[1] == table_name
            ):
                return True
    except Exception as e:
        logger.debug("[kuzu_spine_schema] SHOW_TABLES probe failed: %s", e)
    return False


def _column_exists(conn, table_name: str, column: str) -> bool:
    """Return True if `column` is present on an existing Kuzu node table. Uses CALL TABLE_INFO; the column name is
    the second field per row (shape varies by version → also scans the first).
    """
    try:
        qr = conn.execute(f"CALL TABLE_INFO('{table_name}') RETURN *")
        while qr.has_next():
            row = qr.get_next()
            if not row:
                continue
            if (len(row) >= 2 and row[1] == column) or (
                len(row) >= 1 and row[0] == column
            ):
                return True
    except Exception as e:
        logger.debug("[kuzu_spine_schema] TABLE_INFO(%s) probe failed: %s",
                     table_name, e)
    return False


_NODE_COLUMN_MIGRATIONS: tuple[tuple[str, str, str], ...] = (
    ("Reasoning", "idea_type", "STRING"),
    ("Engram", "created_epoch", "DOUBLE"),
    ("Reasoning", "source", "STRING"),
)


# ── Bootstrap entry-point ───────────────────────────────────────────

def bootstrap_spine_schema(graph: Any) -> dict:
    """Create the 5 node tables + 7 rel tables on the given Kuzu graph."""
    out: dict = {"created_nodes": [], "created_rels": [], "errors": []}
    conn = getattr(graph, "_conn", None)
    if conn is None:
        logger.warning(
            "[kuzu_spine_schema] graph has no _conn — skipping spine bootstrap"
        )
        out["errors"].append("no_conn")
        return out

    for table_name, schema in _NODE_TABLES:
        if _table_exists(conn, table_name):
            continue
        try:
            conn.execute(f"CREATE NODE TABLE {table_name}({schema})")
            out["created_nodes"].append(table_name)
            logger.info("[kuzu_spine_schema] created node table %s", table_name)
        except Exception as e:
            # Tolerate the rare race / version-quirk where _table_exists
            # missed it but CREATE raises "already exists".
            msg = str(e).lower()
            if "already exists" in msg or "binder exception" in msg:
                continue
            logger.warning(
                "[kuzu_spine_schema] CREATE NODE TABLE %s failed: %s",
                table_name, e,
            )
            out["errors"].append(f"node:{table_name}:{e}")

    # Additive column migrations on already-existing node tables (
    # Reasoning.idea_type). Fresh graphs got the column from the CREATE above
    # (probe short-circuits); deployed graphs get an ALTER TABLE ... ADD.
    for table_name, column, col_type in _NODE_COLUMN_MIGRATIONS:
        if not _table_exists(conn, table_name):
            continue  # the CREATE above already includes the column
        if _column_exists(conn, table_name, column):
            continue
        try:
            conn.execute(f"ALTER TABLE {table_name} ADD {column} {col_type}")
            out.setdefault("migrated_columns", []).append(f"{table_name}.{column}")
            logger.info("[kuzu_spine_schema] added column %s.%s", table_name, column)
        except Exception as e:
            msg = str(e).lower()
            if "already exists" in msg or "binder exception" in msg:
                continue
            logger.warning(
                "[kuzu_spine_schema] ALTER TABLE %s ADD %s failed: %s",
                table_name, column, e)
            out["errors"].append(f"col:{table_name}.{column}:{e}")

    for rel_name, src, dst in _REL_TABLES:
        if _table_exists(conn, rel_name):
            continue
        try:
            conn.execute(
                f"CREATE REL TABLE {rel_name}(FROM {src} TO {dst})"
            )
            out["created_rels"].append(rel_name)
            logger.info("[kuzu_spine_schema] created rel table %s", rel_name)
        except Exception as e:
            msg = str(e).lower()
            if "already exists" in msg or "binder exception" in msg:
                continue
            logger.warning(
                "[kuzu_spine_schema] CREATE REL TABLE %s failed: %s",
                rel_name, e,
            )
            out["errors"].append(f"rel:{rel_name}:{e}")

    return out


# ── — Concept → Engram copy-migration ────────────

def _count_nodes(conn, table: str) -> int:
    try:
        qr = conn.execute(f"MATCH (n:{table}) RETURN COUNT(n)")
        if qr.has_next():
            return int(qr.get_next()[0])
    except Exception:
        pass
    return 0


def _snapshot_kuzu_dir(db_path: Optional[str]) -> Optional[str]:
    """One-time pre-migration insurance copy of the Kuzu store (memory- preservation — a destructive DROP follows).
    Best-effort: a failed snapshot logs + returns None but does NOT abort (the copy-then-verify-before-drop
    ordering is the primary node-data safety).
    """
    import shutil
    try:
        if not db_path or not os.path.exists(db_path):
            return None
        dst = f"{db_path}.bak_pre_engram_{int(time.time())}"
        if os.path.isdir(db_path):
            shutil.copytree(db_path, dst)
        else:
            shutil.copy2(db_path, dst)
        logger.info("[engram_migration] pre-migration snapshot → %s", dst)
        return dst
    except Exception as e:
        logger.warning(
            "[engram_migration] snapshot failed (proceeding — verify-before-drop "
            "still protects node data): %s", e)
        return None


# (rel, MATCH-pattern, from-key-expr, to-key-expr) for capture; and the
# (src_table, src_key, dst_table, dst_key) for re-insert onto the Engram rels.
_SPINE_EDGE_CAPTURE: tuple = (
    ("COMPOSED_FROM", "(a:Concept)-[:COMPOSED_FROM]->(b:Concept)", "a.pk", "b.pk"),
    ("COMPOSED_INTO", "(a:Concept)-[:COMPOSED_INTO]->(b:Concept)", "a.pk", "b.pk"),
    ("USES_SKILL", "(a:Concept)-[:USES_SKILL]->(b:Production)", "a.pk", "b.skill_id"),
    ("EXPLORES", "(a:HypothesisFork)-[:EXPLORES]->(b:Concept)", "a.fork_id", "b.pk"),
)
_SPINE_EDGE_REINSERT: dict = {
    "COMPOSED_FROM": ("Engram", "pk", "Engram", "pk"),
    "COMPOSED_INTO": ("Engram", "pk", "Engram", "pk"),
    "USES_SKILL": ("Engram", "pk", "Production", "skill_id"),
    "EXPLORES": ("HypothesisFork", "fork_id", "Engram", "pk"),
}


def migrate_concept_to_engram(graph: Any) -> dict:
    """Copy-migrate a legacy `Concept` spine to `Engram`. Kuzu 0.11 cannot rename a node table, so we copy rows +
    edges, then drop the old tables. Idempotent + guarded; **data-safe by ordering** — `Engram` is fully populated
    + count-verified BEFORE anything is dropped.
    """
    out: dict = {"migrated": False, "reason": None, "nodes": 0, "edges": 0,
                 "snapshot": None}
    conn = getattr(graph, "_conn", None)
    if conn is None:
        out["reason"] = "no_conn"
        return out

    # Guard 1 — already migrated (re-run no-op).
    if _table_exists(conn, "Engram"):
        out["reason"] = "engram_exists"
        return out
    # Guard 2 — fresh install (no legacy Concept) → bootstrap makes Engram.
    if not _table_exists(conn, "Concept"):
        out["reason"] = "no_concept_fresh"
        return out

    # 1. Capture all Concept rows (the 8 legacy columns).
    rows: list = []
    try:
        qr = conn.execute(
            "MATCH (c:Concept) RETURN c.pk, c.concept_id, c.version, c.name, "
            "c.memory_type, c.groundedness, c.anchor_tx, c.created_at"
        )
        while qr.has_next():
            rows.append(qr.get_next())
    except Exception as e:
        logger.error("[engram_migration] Concept capture failed — abort: %s", e)
        out["reason"] = f"capture_failed:{e}"
        return out

    # 2. Capture all spine edges (key pairs) for the 4 spine rel tables.
    captured_edges: dict = {}
    for rel, pattern, fk, tk in _SPINE_EDGE_CAPTURE:
        pairs: list = []
        try:
            qr = conn.execute(f"MATCH {pattern} RETURN {fk}, {tk}")
            while qr.has_next():
                pairs.append(qr.get_next())
        except Exception as e:
            logger.warning("[engram_migration] edge capture %s failed: %s", rel, e)
        captured_edges[rel] = pairs
    total_edges = sum(len(v) for v in captured_edges.values())

    # 3. Snapshot ONLY when there is data to lose (the empty knowledge_graph.kuzu
    #    Concept table is a trivial 0-row migration — no big shared-graph copy).
    if rows:
        out["snapshot"] = _snapshot_kuzu_dir(getattr(graph, "_db_path", None))

    # 4. CREATE Engram (Phase-B schema, with axes) + copy rows (axes 0.0,
    #    domain_hint NULL).
    engram_schema = dict(_NODE_TABLES)["Engram"]
    try:
        conn.execute(f"CREATE NODE TABLE Engram({engram_schema})")
    except Exception as e:
        if "already exists" not in str(e).lower() and "binder" not in str(e).lower():
            logger.error("[engram_migration] CREATE Engram failed — abort: %s", e)
            out["reason"] = f"create_engram_failed:{e}"
            return out
    for r in rows:
        try:
            conn.execute(
                "CREATE (e:Engram {pk:$pk, concept_id:$cid, version:$ver, "
                "name:$name, memory_type:$mt, groundedness:$g, anchor_tx:$tx, "
                "created_at:$ca, axis_used:0.0, axis_verified:0.0, "
                "axis_felt:0.0, axis_fluent:0.0})",
                {"pk": r[0], "cid": r[1], "ver": r[2], "name": r[3],
                 "mt": r[4], "g": r[5], "tx": r[6], "ca": r[7]},
            )
        except Exception as e:
            logger.error("[engram_migration] row copy failed (%s) — abort + drop "
                         "partial Engram (Concept intact): %s", r[0], e)
            try:
                conn.execute("DROP TABLE Engram")
            except Exception:
                pass
            out["reason"] = f"copy_failed:{e}"
            return out

    # 5. VERIFY node count BEFORE any destructive drop.
    migrated = _count_nodes(conn, "Engram")
    if migrated != len(rows):
        logger.error("[engram_migration] count mismatch Engram=%d != Concept=%d "
                     "— abort + drop partial Engram (Concept intact)",
                     migrated, len(rows))
        try:
            conn.execute("DROP TABLE Engram")
        except Exception:
            pass
        out["reason"] = f"count_mismatch:{migrated}!={len(rows)}"
        return out

    # 6. DROP the 4 spine rels, then DROP Concept (rels FIRST — Kuzu refuses to
    #    drop a node table still referenced by a rel table).
    for rel in ("COMPOSED_FROM", "COMPOSED_INTO", "USES_SKILL", "EXPLORES"):
        try:
            conn.execute(f"DROP TABLE {rel}")
        except Exception as e:
            logger.warning("[engram_migration] DROP rel %s: %s", rel, e)
    try:
        conn.execute("DROP TABLE Concept")
    except Exception as e:
        logger.error("[engram_migration] DROP Concept failed (Engram populated; "
                     "next-boot guard will see Engram): %s", e)
        out["reason"] = f"drop_concept_failed:{e}"
        return out

    # 7. CREATE the 4 Engram rels + re-insert captured edges.
    for rel, src, dst in _SPINE_REL_TABLES:
        try:
            conn.execute(f"CREATE REL TABLE {rel}(FROM {src} TO {dst})")
        except Exception as e:
            if "already exists" not in str(e).lower() and "binder" not in str(e).lower():
                logger.warning("[engram_migration] CREATE rel %s: %s", rel, e)
    reinserted = 0
    for rel, pairs in captured_edges.items():
        src_t, src_k, dst_t, dst_k = _SPINE_EDGE_REINSERT[rel]
        for fk_v, tk_v in pairs:
            try:
                conn.execute(
                    f"MATCH (a:{src_t} {{{src_k}: $av}}), "
                    f"(b:{dst_t} {{{dst_k}: $bv}}) CREATE (a)-[:{rel}]->(b)",
                    {"av": fk_v, "bv": tk_v},
                )
                reinserted += 1
            except Exception as e:
                logger.warning("[engram_migration] edge reinsert %s failed: %s", rel, e)

    out.update({"migrated": True, "reason": "ok", "nodes": migrated,
                "edges": reinserted})
    logger.info("[engram_migration] Concept→Engram migrated: %d nodes, %d/%d edges, "
                "snapshot=%s", migrated, reinserted, total_edges, out["snapshot"])
    return out


__all__ = ("bootstrap_spine_schema", "migrate_concept_to_engram")
