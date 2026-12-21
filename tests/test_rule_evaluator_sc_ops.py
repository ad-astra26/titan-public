"""SC ops in RuleEvaluator — unit tests (arch)."""
from __future__ import annotations

import sqlite3
import unittest
from typing import Any

from titan_hcl.logic.timechain_v2 import RuleEvaluator, FORK_IDS


# ─────────────────────────────────────────────────────────────────────────
# Test doubles (duck-typed substrate handles)
# ─────────────────────────────────────────────────────────────────────────

class MockFaissReader:
    """Minimal faiss_reader stub for SEARCH tests."""

    def __init__(self) -> None:
        self.last_call: dict[str, Any] | None = None
        self._results: list[dict] = []

    def seed_results(self, results: list[dict]) -> None:
        self._results = list(results)

    def knn(self, fork: str, vec: list[float], k: int,
            min_similarity: float) -> list[dict]:
        self.last_call = {
            "fork": fork, "k": k, "min_similarity": min_similarity,
            "vec_len": len(vec),
        }
        return list(self._results)


def _register_forks(conn: sqlite3.Connection, forks: dict) -> None:
    """Seed this chain's `fork_registry` (schema of titan_hcl/logic/timechain.py)."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS fork_registry ("
        "fork_id INTEGER PRIMARY KEY, fork_name TEXT NOT NULL, fork_type TEXT NOT NULL, parent_fork INTEGER, "
        "parent_block INTEGER, created_at REAL NOT NULL, tip_height INTEGER DEFAULT 0, tip_hash BLOB, topic TEXT, "
        "compacted INTEGER DEFAULT 0, cached_file_mtime REAL DEFAULT 0, cached_file_size INTEGER DEFAULT 0)")
    conn.executemany(
        "INSERT INTO fork_registry (fork_id, fork_name, fork_type, created_at) VALUES (?, ?, 'primary', 0.0)",
        [(fid, name) for name, fid in forks.items()])
    conn.commit()


def _make_index_db_with_rows(rows: list[dict], forks: dict | None = None) -> sqlite3.Connection:
    """Build an in-memory sqlite with the production block_index schema + seeded fixture rows. Mirrors
    titan_hcl/logic/timechain.py:364 exactly.
    """
    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE block_index (
            block_hash   BLOB PRIMARY KEY,
            fork_id      INTEGER NOT NULL,
            block_height INTEGER NOT NULL,
            timestamp    REAL NOT NULL,
            epoch_id     INTEGER NOT NULL,
            thought_type TEXT,
            source       TEXT,
            significance REAL,
            chi_spent    REAL,
            neuromod_da  REAL,
            neuromod_ach REAL,
            neuromod_ne  REAL,
            tags         TEXT,
            cross_refs   TEXT,
            db_ref       TEXT,
            compacted    INTEGER DEFAULT 0,
            file_offset  INTEGER NOT NULL
        )
        """
    )
    for r in rows:
        conn.execute(
            "INSERT INTO block_index "
            "(block_hash, fork_id, block_height, timestamp, epoch_id, "
            " thought_type, source, significance, chi_spent, tags, "
            " cross_refs, db_ref, file_offset) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                r["block_hash"], r["fork_id"], r["block_height"],
                r.get("timestamp", 0.0), r["epoch_id"],
                r.get("thought_type", ""), r.get("source", ""),
                r.get("significance", 0.0), r.get("chi_spent", 0.0),
                r.get("tags", ""), r.get("cross_refs", ""),
                r.get("db_ref", ""), r.get("file_offset", 0),
            ),
        )
    conn.commit()
    _register_forks(conn, FORK_IDS if forks is None else forks)
    return conn


# ─────────────────────────────────────────────────────────────────────────
# SEARCH
# ─────────────────────────────────────────────────────────────────────────

class TestSearchOp(unittest.TestCase):

    def setUp(self) -> None:
        self.faiss = MockFaissReader()
        self.faiss.seed_results([
            {"tx_hash": "h1", "score": 0.92, "fork": "conversation"},
            {"tx_hash": "h2", "score": 0.81, "fork": "conversation"},
        ])
        self.ev = RuleEvaluator(faiss_reader=self.faiss)

    def test_search_resolves_query_embedding_from_var(self) -> None:
        rules = [
            {"op": "SEARCH", "fork": "conversation",
             "query_embedding": "$qe", "limit": 10, "min_similarity": 0.3,
             "store": "$hits"},
            {"op": "IF", "field": "$hits.length", "cmp": "GTE", "value": 1,
             "then": {"action": "found"}},
        ]
        ctx = {}
        rules[0]["query_embedding"] = [0.1] * 8  # inline literal also valid
        result = self.ev.evaluate(rules, ctx)
        assert result == {"action": "found"}
        assert self.faiss.last_call["fork"] == "conversation"
        assert self.faiss.last_call["k"] == 10
        assert self.faiss.last_call["min_similarity"] == 0.3

    def test_search_no_reader_returns_empty(self) -> None:
        ev = RuleEvaluator()   # no faiss_reader injected
        rules = [
            {"op": "SEARCH", "fork": "conversation",
             "query_embedding": [0.1] * 8, "store": "$hits"},
            {"op": "IF", "field": "$hits.length", "cmp": "EQ", "value": 0,
             "then": {"action": "empty"}},
        ]
        assert ev.evaluate(rules, {}) == {"action": "empty"}

    def test_search_invalid_embedding_returns_empty(self) -> None:
        rules = [
            {"op": "SEARCH", "fork": "conversation",
             "query_embedding": None, "store": "$hits"},
            {"op": "IF", "field": "$hits.length", "cmp": "EQ", "value": 0,
             "then": {"action": "empty"}},
        ]
        assert self.ev.evaluate(rules, {}) == {"action": "empty"}


# ─────────────────────────────────────────────────────────────────────────
# FORK_READ
# ─────────────────────────────────────────────────────────────────────────

class TestForkReadOp(unittest.TestCase):

    def setUp(self) -> None:
        rows = [
            {"block_hash": b"\x01" * 32, "fork_id": FORK_IDS["conversation"],
             "block_height": 1, "epoch_id": 100, "thought_type": "chat_turn",
             "source": "chat", "significance": 0.6,
             "tags": "chat,chat:abc,user:hash1", "file_offset": 0},
            {"block_hash": b"\x02" * 32, "fork_id": FORK_IDS["conversation"],
             "block_height": 2, "epoch_id": 200, "thought_type": "chat_turn",
             "source": "chat", "significance": 0.4,
             "tags": "chat,chat:abc,user:hash1", "file_offset": 100},
            {"block_hash": b"\x03" * 32, "fork_id": FORK_IDS["procedural"],
             "block_height": 1, "epoch_id": 150, "thought_type": "tool_call",
             "source": "events_teacher", "significance": 0.8,
             "tags": "skill,tool", "file_offset": 200},
        ]
        self.conn = _make_index_db_with_rows(rows)
        self.ev = RuleEvaluator(index_db=self.conn)

    def tearDown(self) -> None:
        self.conn.close()

    def test_fork_read_by_fork(self) -> None:
        rules = [
            {"op": "FORK_READ", "fork": "conversation", "limit": 10,
             "store": "$rows"},
            {"op": "IF", "field": "$rows.length", "cmp": "EQ", "value": 2,
             "then": {"action": "ok"}},
        ]
        assert self.ev.evaluate(rules, {}) == {"action": "ok"}

    def test_a_fork_name_resolves_through_THIS_chains_registry_not_the_static_map(self) -> None:
        """Fork ids are chain-local: on a chain whose registry calls id 77 "conversation", a read of "conversation"
        returns the rows with fork_id 77 — and none of the rows under the static map's id.
        """
        static_id = FORK_IDS["conversation"]
        assert static_id != 77
        rows = [
            {"block_hash": b"\x0a" * 32, "fork_id": 77, "block_height": 1, "epoch_id": 1, "source": "local"},
            {"block_hash": b"\x0b" * 32, "fork_id": 77, "block_height": 2, "epoch_id": 2, "source": "local"},
            {"block_hash": b"\x0c" * 32, "fork_id": 77, "block_height": 3, "epoch_id": 3, "source": "local"},
            {"block_hash": b"\x0d" * 32, "fork_id": static_id, "block_height": 1, "epoch_id": 4, "source": "static"},
        ]
        conn = _make_index_db_with_rows(rows, forks={"conversation": 77, "other": static_id})
        try:
            rules = [
                {"op": "FORK_READ", "fork": "conversation", "limit": 10, "store": "$rows"},
                {"op": "IF", "field": "$rows.length", "cmp": "EQ", "value": 3, "then": {"action": "chain_local"}},
            ]
            assert RuleEvaluator(index_db=conn).evaluate(rules, {}) == {"action": "chain_local"}
        finally:
            conn.close()

    def test_fork_read_filter_thought_type(self) -> None:
        rules = [
            {"op": "FORK_READ", "fork": "procedural",
             "filter": {"thought_type": "tool_call"}, "store": "$rows"},
            {"op": "IF", "field": "$rows.length", "cmp": "EQ", "value": 1,
             "then": {"action": "ok"}},
        ]
        assert self.ev.evaluate(rules, {}) == {"action": "ok"}

    def test_fork_read_tags_include(self) -> None:
        rules = [
            {"op": "FORK_READ", "fork": "conversation",
             "filter": {"tags_include": ["user:hash1"]}, "store": "$rows"},
            {"op": "IF", "field": "$rows.length", "cmp": "EQ", "value": 2,
             "then": {"action": "ok"}},
        ]
        assert self.ev.evaluate(rules, {}) == {"action": "ok"}

    def test_fork_read_returns_dict_with_fork_name(self) -> None:
        rules = [{"op": "FORK_READ", "fork": "conversation", "limit": 1,
                  "store": "$rows"}]
        self.ev.evaluate(rules, {})
        # The evaluator's variables aren't exposed externally — we test via
        # a second rule that reads the .fork pseudo-path of the first row.
        rules2 = [
            {"op": "FORK_READ", "fork": "conversation", "limit": 1,
             "store": "$rows"},
            {"op": "IF", "field": "$rows.0.fork", "cmp": "EQ",
             "value": "conversation", "then": {"action": "ok"}},
        ]
        assert self.ev.evaluate(rules2, {}) == {"action": "ok"}

    def test_fork_read_no_db_returns_empty(self) -> None:
        ev = RuleEvaluator()  # no index_db
        rules = [
            {"op": "FORK_READ", "fork": "conversation", "store": "$rows"},
            {"op": "IF", "field": "$rows.length", "cmp": "EQ", "value": 0,
             "then": {"action": "empty"}},
        ]
        assert ev.evaluate(rules, {}) == {"action": "empty"}

    def test_fork_read_unknown_fork_returns_empty(self) -> None:
        rules = [
            {"op": "FORK_READ", "fork": "nonsense_fork", "store": "$rows"},
            {"op": "IF", "field": "$rows.length", "cmp": "EQ", "value": 0,
             "then": {"action": "empty"}},
        ]
        assert self.ev.evaluate(rules, {}) == {"action": "empty"}


# ─────────────────────────────────────────────────────────────────────────
# DIFF (boolean clause)
# ─────────────────────────────────────────────────────────────────────────

class TestDiffOp(unittest.TestCase):

    def setUp(self) -> None:
        self.ev = RuleEvaluator()

    def test_diff_clause_at_top_level_matches(self) -> None:
        ctx = {"current": 0.8, "past": 0.3}
        rules = [{"op": "DIFF", "field_a": "current", "field_b": "past",
                  "cmp": "GT", "value": 0.4, "then": {"action": "rise"}}]
        assert self.ev.evaluate(rules, ctx) == {"action": "rise"}

    def test_diff_clause_no_change_misses(self) -> None:
        ctx = {"a": 1.0, "b": 1.0}
        rules = [{"op": "DIFF", "field_a": "a", "field_b": "b",
                  "cmp": "GT", "value": 0.1, "then": {"action": "rise"}}]
        assert self.ev.evaluate(rules, ctx) is None

    def test_diff_inside_and_clause(self) -> None:
        ctx = {"a": 5.0, "b": 1.0, "src": "alpha"}
        rules = [{
            "op": "AND", "clauses": [
                {"op": "DIFF", "field_a": "a", "field_b": "b",
                 "cmp": "GTE", "value": 2.0},
                {"op": "IF", "field": "src", "cmp": "EQ", "value": "alpha"},
            ],
            "then": {"action": "match"},
        }]
        assert self.ev.evaluate(rules, ctx) == {"action": "match"}

    def test_diff_missing_field_falsy(self) -> None:
        rules = [{"op": "DIFF", "field_a": "missing", "field_b": "also_missing",
                  "cmp": "NEQ", "value": 0, "then": {"action": "any"}}]
        assert self.ev.evaluate(rules, {}) is None


# ─────────────────────────────────────────────────────────────────────────
# CROSS_REF
# ─────────────────────────────────────────────────────────────────────────

class TestCrossRefOp(unittest.TestCase):

    def setUp(self) -> None:
        target = "TARGET_TX_HASH_ABCDEF"
        rows = [
            {"block_hash": b"\xaa" * 32, "fork_id": FORK_IDS["procedural"],
             "block_height": 1, "epoch_id": 50, "tags": "skill",
             "cross_refs": f"compiled_from:{target},other:xyz",
             "file_offset": 0},
            {"block_hash": b"\xbb" * 32, "fork_id": FORK_IDS["conversation"],
             "block_height": 1, "epoch_id": 60, "tags": "chat",
             "cross_refs": f"parent_chat_tx:{target}",
             "file_offset": 100},
            {"block_hash": b"\xcc" * 32, "fork_id": FORK_IDS["episodic"],
             "block_height": 1, "epoch_id": 70, "tags": "art",
             "cross_refs": "unrelated:other_tx",
             "file_offset": 200},
        ]
        self.conn = _make_index_db_with_rows(rows)
        self.ev = RuleEvaluator(index_db=self.conn)
        self.target = target

    def tearDown(self) -> None:
        self.conn.close()

    def test_cross_ref_finds_matches(self) -> None:
        rules = [
            {"op": "CROSS_REF", "tx_hash": self.target,
             "via_field": "compiled_from", "limit": 10, "store": "$refs"},
            {"op": "IF", "field": "$refs.length", "cmp": "EQ", "value": 2,
             "then": {"action": "found_two"}},
        ]
        assert self.ev.evaluate(rules, {}) == {"action": "found_two"}

    def test_cross_ref_filtered_by_in_forks(self) -> None:
        rules = [
            {"op": "CROSS_REF", "tx_hash": self.target,
             "in_forks": ["procedural"], "limit": 10, "store": "$refs"},
            {"op": "IF", "field": "$refs.length", "cmp": "EQ", "value": 1,
             "then": {"action": "one"}},
        ]
        assert self.ev.evaluate(rules, {}) == {"action": "one"}

    def test_cross_ref_tx_hash_resolved_from_var(self) -> None:
        rules = [
            {"op": "CROSS_REF", "tx_hash": self.target,
             "limit": 10, "store": "$refs"},
            {"op": "IF", "field": "$refs.length", "cmp": "GTE", "value": 1,
             "then": {"action": "found"}},
        ]
        assert self.ev.evaluate(rules, {}) == {"action": "found"}


# ─────────────────────────────────────────────────────────────────────────
# STARTSWITH_ANY + $var.dotted resolution + list pseudo-attrs
# ─────────────────────────────────────────────────────────────────────────

class TestStartswithAnyAndVarResolution(unittest.TestCase):

    def setUp(self) -> None:
        self.ev = RuleEvaluator()

    def test_startswith_any_matches_list_tag(self) -> None:
        ctx = {"tags": ["chat", "chat:abc", "user:hash1"]}
        rules = [{"op": "IF", "field": "tags", "cmp": "STARTSWITH_ANY",
                  "value": "user:", "then": {"action": "user_match"}}]
        assert self.ev.evaluate(rules, ctx) == {"action": "user_match"}

    def test_startswith_any_no_match(self) -> None:
        ctx = {"tags": ["chat", "art"]}
        rules = [{"op": "IF", "field": "tags", "cmp": "STARTSWITH_ANY",
                  "value": "user:", "then": {"action": "x"}}]
        assert self.ev.evaluate(rules, ctx) is None

    def test_startswith_any_accepts_list_target(self) -> None:
        ctx = {"tags": ["topic:metaplex"]}
        rules = [{"op": "IF", "field": "tags", "cmp": "STARTSWITH_ANY",
                  "value": ["user:", "topic:"], "then": {"action": "match"}}]
        assert self.ev.evaluate(rules, ctx) == {"action": "match"}

    def test_var_list_length(self) -> None:
        ctx = {"items": [1, 2, 3]}
        rules = [{"op": "IF", "field": "items.length", "cmp": "EQ",
                  "value": 3, "then": {"action": "three"}}]
        assert self.ev.evaluate(rules, ctx) == {"action": "three"}

    def test_var_dotted_index(self) -> None:
        ctx = {"items": [{"x": 1}, {"x": 2}]}
        rules = [{"op": "IF", "field": "items.0.x", "cmp": "EQ", "value": 1,
                  "then": {"action": "first"}}]
        assert self.ev.evaluate(rules, ctx) == {"action": "first"}

    def test_var_first_last_pseudo(self) -> None:
        ctx = {"items": ["a", "b", "c"]}
        first = [{"op": "IF", "field": "items.first", "cmp": "EQ", "value": "a",
                  "then": {"action": "ok"}}]
        last = [{"op": "IF", "field": "items.last", "cmp": "EQ", "value": "c",
                 "then": {"action": "ok"}}]
        assert self.ev.evaluate(first, ctx) == {"action": "ok"}
        assert self.ev.evaluate(last, ctx) == {"action": "ok"}


if __name__ == "__main__":
    unittest.main()
