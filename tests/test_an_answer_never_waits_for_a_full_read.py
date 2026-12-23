"""What he looks up before every answer is found by an index, never by reading a whole table."""
import ast
import inspect
import sqlite3

import pytest

from titan_hcl.logic.chain_archive import ChainArchive
from titan_hcl.logic.episodic_memory import EpisodicMemory


def _what_the_chat_asks(table):
    from titan_hcl.modules import agno_hooks
    strings = (n.value for n in ast.walk(ast.parse(inspect.getsource(agno_hooks)))
               if isinstance(n, ast.Constant) and isinstance(n.value, str))
    return [s for s in strings if s.startswith("SELECT") and f"FROM {table} " in s]


@pytest.mark.parametrize("table, owner", [("episodic_memory", EpisodicMemory), ("chain_archive", ChainArchive)])
def test_the_last_hour_is_found_by_the_index(table, owner, tmp_path):
    path = str(tmp_path / "his.db")
    owner(db_path=path)
    asked = _what_the_chat_asks(table)
    assert asked, f"the chat no longer asks {table}: this test guards nothing"
    with sqlite3.connect(path) as db:
        for query in asked:
            plan = " | ".join(row[3] for row in db.execute("EXPLAIN QUERY PLAN " + query, (0.0,)))
            assert "created_at>?" in plan, f"{query}\n→ {plan}"
